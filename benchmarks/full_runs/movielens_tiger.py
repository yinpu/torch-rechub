"""TIGER training and catalog-constrained decoding on the shared MovieLens split."""

import time

import torch
from transformers import T5Config
from transformers.modeling_outputs import BaseModelOutput

from benchmarks.full_runs.movielens import _ranking_metrics
from benchmarks.full_runs.movielens_sequence import BATCH_SIZE, DROPOUT, EMBED_DIM, HEADS, HISTORY, LAYERS, LEARNING_RATE, WEIGHT_DECAY
from torch_rechub.models.generative.tiger import TIGERModel

PREFIXES_PER_USER = 4
BEAM_WIDTH = 20


class TigerTrial:

    def __init__(self, dataset, semantic_ids, output):
        self.dataset = dataset
        self.device = dataset.item.device
        codes = [semantic_ids[str(item)] for item in range(1, dataset.n_items + 1)]
        if any(not isinstance(code, list) or not code or not all(isinstance(token, str) for token in code) for code in codes):
            raise ValueError("TIGER semantic IDs must be nonempty lists of token strings.")
        if len({len(code) for code in codes}) != 1 or len({tuple(code) for code in codes}) != len(codes):
            raise ValueError("TIGER requires distinct, nonempty semantic IDs of the same length.")
        self.depth = len(codes[0]) + 1  # EOS is scored at the same depth for every movie.
        self.tokenizer = TIGERModel.build_tokenizer({token for code in codes for token in code}, HISTORY * len(codes[0]) + 1)
        token_ids = [self.tokenizer.convert_tokens_to_ids(code) for code in codes]
        self.pad = self.tokenizer.pad_token_id
        self.eos = self.tokenizer.eos_token_id
        self.item_codes = torch.tensor([[self.pad] * len(codes[0])] + token_ids, device=self.device)
        self._build_trie(token_ids)
        self.tokenizer.save_pretrained(output)
        self.protocol = {
            "prefixes_per_user_per_epoch": PREFIXES_PER_USER,
            "train_targets_per_epoch": dataset.n_users * PREFIXES_PER_USER,
            "sampling": "uniform valid positions per user, with replacement",
            "loss": "semantic token cross entropy",
            "beam_width": BEAM_WIDTH,
            "evaluation": "beam search over unseen items plus the held-out target",
        }

    def _build_trie(self, codes):
        transitions = [{}]
        paths = []
        terminals = []
        for code in codes:
            node = 0
            path = []
            for token in code + [self.eos]:
                if token not in transitions[node]:
                    transitions[node][token] = len(transitions)
                    transitions.append({})
                node = transitions[node][token]
                path.append(node)
            paths.append(path)
            terminals.append(node)
        width = max(map(len, transitions))
        tokens = torch.full((len(transitions), width), self.pad, dtype=torch.long)
        children = torch.full_like(tokens, -1)
        for index, branch in enumerate(transitions):
            if branch:
                tokens[index, :len(branch)] = torch.tensor(list(branch))
                children[index, :len(branch)] = torch.tensor(list(branch.values()))
        self.child_tokens = tokens.to(self.device)
        self.child_nodes = children.to(self.device)
        self.paths = torch.tensor(paths, device=self.device)
        self.terminal_items = torch.zeros(len(transitions), dtype=torch.long, device=self.device)
        self.terminal_items[terminals] = torch.arange(1, len(codes) + 1, device=self.device)

    def _tokenize_history(self, history):
        tokens = self.item_codes[history].flatten(1)
        tokens = torch.cat((tokens, tokens.new_full((len(tokens), 1), self.eos)), dim=1)
        return tokens, tokens.ne(self.pad)

    def _train_epoch(self, model, histories, targets, optimizer, generator, mixed_precision):
        model.train()
        lengths = histories.ne(0).sum(dim=1).cpu()
        offsets = (torch.rand((len(histories), PREFIXES_PER_USER), generator=generator) * lengths[:, None]).long()
        positions = (HISTORY - lengths[:, None] + offsets).flatten().to(self.device)
        users = torch.randperm(positions.numel(), generator=generator).to(self.device)
        window = torch.arange(HISTORY, device=self.device)
        loss_sum = torch.zeros((), device=self.device)
        for rows in users.split(BATCH_SIZE):
            user = rows // PREFIXES_PER_USER
            end = positions[rows]
            # Right-align each chosen prefix before appending EOS, so it matches evaluation.
            gather = window[None] + end[:, None] - (HISTORY - 1)
            history = histories[user].gather(1, gather.clamp_min(0)).masked_fill(gather.lt(0), 0)
            tokens, mask = self._tokenize_history(history)
            target_codes = self.item_codes[targets[user, end]]
            labels = torch.cat((target_codes, target_codes.new_full((len(rows), 1), self.eos)), dim=1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = model(input_ids=tokens, attention_mask=mask, labels=labels, use_cache=False).loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(rows)
        return loss_sum.item() / len(users)

    def _beam(self, model, history, eligible):
        batch = len(history)
        tokens, mask = self._tokenize_history(history)
        encoder = model.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
        expanded_encoder = BaseModelOutput(last_hidden_state=encoder.repeat_interleave(BEAM_WIDTH, dim=0))
        expanded_mask = mask.repeat_interleave(BEAM_WIDTH, dim=0)
        # A prefix is legal for a user if at least one eligible movie extends it.
        paths = self.paths.flatten().expand(batch, -1)
        allowed = self.terminal_items.new_zeros((batch, len(self.terminal_items)), dtype=torch.int32)
        allowed.scatter_reduce_(1, paths, eligible.repeat_interleave(self.depth, dim=1).int(), reduce="amax")
        allowed = allowed.ne(0)
        sequences = tokens.new_full((batch, 1, 1), self.pad)
        nodes = tokens.new_zeros((batch, 1))
        cumulative = encoder.new_zeros((batch, 1), dtype=torch.float32)
        width = self.child_nodes.size(1)
        for depth in range(self.depth):
            source = BaseModelOutput(last_hidden_state=encoder) if depth == 0 else expanded_encoder
            source_mask = mask if depth == 0 else expanded_mask
            logits = model(encoder_outputs=source, attention_mask=source_mask, decoder_input_ids=sequences.flatten(0, 1), use_cache=False).logits[:, -1]
            log_probs = logits.float().log_softmax(dim=-1).reshape(batch, -1, logits.size(-1))
            children = self.child_nodes[nodes]
            next_tokens = self.child_tokens[nodes]
            legal = children.ge(0) & allowed.gather(1, children.clamp_min(0).flatten(1)).reshape_as(children)
            scores = cumulative.unsqueeze(-1) + log_probs.gather(2, next_tokens)
            scores = scores.masked_fill(~legal, -torch.inf).flatten(1)
            # Pad tiny test catalogs so the first decoder step also produces a fixed beam width.
            cumulative, best = torch.nn.functional.pad(scores, (0, max(0, BEAM_WIDTH - scores.size(1))), value=-torch.inf).topk(BEAM_WIDTH)
            best = best.clamp_max(scores.size(1) - 1)
            parents = best // width
            previous = sequences.gather(1, parents.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))
            sequences = torch.cat((previous, next_tokens.flatten(1).gather(1, best).unsqueeze(-1)), dim=-1)
            nodes = children.flatten(1).gather(1, best).clamp_min(0)
        return self.terminal_items[nodes].masked_fill(~cumulative.isfinite(), 0)

    @torch.no_grad()
    def _evaluate(self, model, rows, seen, mixed_precision):
        model.eval()
        ranks = []
        for begin in range(0, len(rows), BATCH_SIZE):
            end = begin + BATCH_SIZE
            features = self.dataset.features(torch.as_tensor(rows[begin:end], device=self.device))
            target = features["movie_id"]
            eligible = ~torch.as_tensor(seen[begin:end].toarray(), device=self.device)
            eligible.scatter_(1, target[:, None] - 1, True)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                prediction = self._beam(model, features["hist_movie_id"], eligible)
            hit = prediction.eq(target[:, None])
            ranks.append((hit.long().argmax(dim=1) + 1).masked_fill(~hit.any(dim=1), BEAM_WIDTH + 1))
        return _ranking_metrics(ranks)

    def run(self, training, directory, epochs, seed, mixed_precision):
        torch.manual_seed(seed)
        config = T5Config(
            vocab_size=len(self.tokenizer),
            d_model=EMBED_DIM,
            d_kv=EMBED_DIM // HEADS,
            d_ff=4 * EMBED_DIM,
            num_layers=LAYERS,
            num_decoder_layers=LAYERS,
            num_heads=HEADS,
            dropout_rate=DROPOUT,
            pad_token_id=self.pad,
            eos_token_id=self.eos,
            decoder_start_token_id=self.pad,
        )
        model = TIGERModel(config).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        generator = torch.Generator().manual_seed(seed)
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "model.pth"
        config.save_pretrained(directory)
        history = []
        best_score, best_epoch = -float("inf"), 0
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            loss = self._train_epoch(model, *training, optimizer, generator, mixed_precision)
            score = self._evaluate(model, self.dataset.valid, self.dataset.valid_seen, mixed_precision)["NDCG@10"]
            seconds = time.perf_counter() - start
            history.append({"epoch": epoch, "train_loss": loss, "validation_ndcg_at_10": score, "seconds": seconds})
            print(f"TIGER seed={seed} epoch {epoch}/{epochs}: loss={loss:.6f}, validation NDCG@10={score:.6f}, {seconds:.1f}s", flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        metrics = self._evaluate(model, self.dataset.test, self.dataset.test_seen, mixed_precision)
        print(f"TIGER seed={seed} test: {metrics}", flush=True)
        return {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "history": history, "test": metrics}
