"""TIGER training and catalog-constrained decoding on the shared sequence split."""

import hashlib
import time

import torch
from transformers import T5Config, get_cosine_schedule_with_warmup
from transformers.modeling_outputs import BaseModelOutput

from benchmarks.full_runs._sequence.evaluation import ranking_metrics
from torch_rechub.models.generative.tiger import TIGERModel

# T5 dimensions follow TIGER. The initialization and AdamW settings below
# are the combination used in the reported sequence benchmark.
TIGER_D_MODEL = 128
TIGER_D_KV = 64
TIGER_D_FF = 1024
TIGER_NUM_LAYERS = 4
TIGER_NUM_HEADS = 6
TIGER_DROPOUT = 0.1
TIGER_INITIALIZER_FACTOR = 0.1
TIGER_MAX_HISTORY = 20
TIGER_USER_BUCKET_SIZE = 2000
TIGER_BATCH_SIZE = 256
TIGER_EVAL_BATCH_SIZE = 64
TIGER_LEARNING_RATE = 3e-3
TIGER_WEIGHT_DECAY = 0.01
TIGER_WARMUP_RATIO = 0.05
TIGER_MAX_GRAD_NORM = 1.0
BEAM_WIDTH = 20


class TigerTrial:
    """Train and evaluate TIGER on the shared sequence split."""

    def __init__(
        self,
        dataset,
        semantic_ids,
        output,
        *,
        max_history=TIGER_MAX_HISTORY,
        user_bucket_size=TIGER_USER_BUCKET_SIZE,
        batch_size=TIGER_BATCH_SIZE,
        eval_batch_size=TIGER_EVAL_BATCH_SIZE,
        eval_interval=1,
        learning_rate=TIGER_LEARNING_RATE,
        weight_decay=TIGER_WEIGHT_DECAY,
        beam_width=BEAM_WIDTH,
    ):
        if beam_width < 10:
            raise ValueError("beam_width must be at least 10 to evaluate Hit@10 and NDCG@10.")
        if eval_interval < 1:
            raise ValueError("eval_interval must be at least 1.")
        self.dataset = dataset
        self.device = dataset.item.device
        self.max_history = max_history
        self.user_bucket_size = user_bucket_size
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.eval_interval = eval_interval
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beam_width = beam_width
        self.item_feature = dataset.item_feature
        self.history_feature = dataset.history_feature

        codes = [semantic_ids[str(item)] for item in range(1, dataset.n_items + 1)]
        if any(not isinstance(code, list) or not code or not all(isinstance(token, str) for token in code) for code in codes):
            raise ValueError("TIGER semantic IDs must be nonempty lists of token strings.")
        if len({len(code) for code in codes}) != 1 or len({tuple(code) for code in codes}) != len(codes):
            raise ValueError("TIGER requires distinct, nonempty semantic IDs of the same length.")

        self.code_len = len(codes[0])
        self.depth = self.code_len + 1  # EOS is scored at the same depth for every item.
        vocab_tokens = {token for code in codes for token in code}
        if self.user_bucket_size > 0:
            vocab_tokens.update(f"<user_{bucket}>" for bucket in range(self.user_bucket_size))
        max_token_len = max_history * self.code_len + (2 if self.user_bucket_size > 0 else 1)
        self.tokenizer = TIGERModel.build_tokenizer(vocab_tokens, max_token_len)
        token_ids = [self.tokenizer.convert_tokens_to_ids(code) for code in codes]
        self.pad = self.tokenizer.pad_token_id
        self.eos = self.tokenizer.eos_token_id
        self.item_codes = torch.tensor([[self.pad] * self.code_len] + token_ids, device=self.device)

        if self.user_bucket_size > 0:
            user_ids = getattr(dataset, "user_ids", range(1, dataset.n_users + 1))
            buckets = [int.from_bytes(hashlib.sha256(str(uid).encode("utf-8")).digest()[:8], "big") % self.user_bucket_size for uid in user_ids]
            self.user_tokens = torch.tensor(
                self.tokenizer.convert_tokens_to_ids([f"<user_{bucket}>" for bucket in buckets]),
                dtype=torch.long,
                device=self.device,
            )
        else:
            self.user_tokens = None

        self._build_trie(token_ids)
        self.tokenizer.save_pretrained(output)
        self.protocol = {
            "d_model": TIGER_D_MODEL,
            "d_kv": TIGER_D_KV,
            "d_ff": TIGER_D_FF,
            "num_layers": TIGER_NUM_LAYERS,
            "num_decoder_layers": TIGER_NUM_LAYERS,
            "num_heads": TIGER_NUM_HEADS,
            "dropout": TIGER_DROPOUT,
            "initializer_factor": TIGER_INITIALIZER_FACTOR,
            "max_history": self.max_history,
            "user_bucket_size": self.user_bucket_size,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "lr_schedule": f"cosine with {TIGER_WARMUP_RATIO:.0%} linear warmup",
            "train_targets_per_epoch": len(dataset.train),
            "sampling": "all valid next-item positions in the shared training window",
            "loss": "semantic token cross entropy",
            "beam_width": self.beam_width,
            "eval_interval": self.eval_interval,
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

    def _tokenize_history(self, history, user_indices=None):
        """Right-pad semantic-ID histories, optionally prepending hashed user tokens."""
        history = history[:, -self.max_history:]
        batch_size, width = history.shape
        lengths = history.ne(0).sum(dim=1)
        max_items = max(int(lengths.max().item()), 1)
        # Convert left-padded item histories into compact right-padded token rows.
        offsets = torch.arange(max_items, device=history.device)[None] + (width - lengths)[:, None]
        valid_slots = offsets < width
        compact = history.gather(1, offsets.clamp_max(width - 1)).masked_fill(~valid_slots, 0)
        item_tokens = self.item_codes[compact].flatten(1)

        if self.user_tokens is not None and user_indices is not None:
            prefix = self.user_tokens[user_indices][:, None]
            tokens = torch.cat((prefix, item_tokens, item_tokens.new_full((batch_size, 1), self.pad)), dim=1)
            eos_positions = 1 + lengths * self.code_len
        else:
            tokens = torch.cat((item_tokens, item_tokens.new_full((batch_size, 1), self.pad)), dim=1)
            eos_positions = lengths * self.code_len

        tokens.scatter_(1, eos_positions[:, None], self.eos)
        return tokens, tokens.ne(self.pad)

    def _train_epoch(self, model, histories, targets, valid_users, valid_positions, optimizer, scheduler, scaler, amp_dtype, generator):
        model.train()
        total_targets = valid_users.numel()
        order = torch.randperm(total_targets, generator=generator).to(self.device)
        window = torch.arange(self.max_history, device=self.device)
        loss_sum = torch.zeros((), device=self.device)
        use_amp = amp_dtype is not None
        for rows in order.split(self.batch_size):
            user = valid_users[rows]
            end = valid_positions[rows]
            # Gather up to max_history items ending at `end` (left-padded before tokenization).
            gather = window[None] + end[:, None] - (self.max_history - 1)
            history = histories[user].gather(1, gather.clamp_min(0)).masked_fill(gather.lt(0), 0)
            tokens, mask = self._tokenize_history(history, user_indices=user)
            target_codes = self.item_codes[targets[user, end]]
            labels = torch.cat((target_codes, target_codes.new_full((len(rows), 1), self.eos)), dim=1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(input_ids=tokens, attention_mask=mask, labels=labels, use_cache=False).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TIGER_MAX_GRAD_NORM)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            loss_sum += loss.detach() * len(rows)
        return loss_sum.item() / total_targets

    def _beam(self, model, history, eligible, user_indices=None):
        batch = len(history)
        beam_width = self.beam_width
        tokens, mask = self._tokenize_history(history, user_indices=user_indices)
        encoder = model.encoder(input_ids=tokens, attention_mask=mask).last_hidden_state
        expanded_encoder = BaseModelOutput(last_hidden_state=encoder.repeat_interleave(beam_width, dim=0))
        expanded_mask = mask.repeat_interleave(beam_width, dim=0)
        # A prefix is legal for a user if at least one eligible item extends it.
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
            cumulative, best = torch.nn.functional.pad(scores, (0, max(0, beam_width - scores.size(1))), value=-torch.inf).topk(beam_width)
            best = best.clamp_max(scores.size(1) - 1)
            parents = best // width
            previous = sequences.gather(1, parents.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))
            sequences = torch.cat((previous, next_tokens.flatten(1).gather(1, best).unsqueeze(-1)), dim=-1)
            nodes = children.flatten(1).gather(1, best).clamp_min(0)
        return self.terminal_items[nodes].masked_fill(~cumulative.isfinite(), 0)

    @torch.no_grad()
    def _evaluate(self, model, rows, seen, amp_dtype):
        model.eval()
        ranks = []
        use_amp = amp_dtype is not None
        for begin in range(0, len(rows), self.eval_batch_size):
            end = begin + self.eval_batch_size
            row_tensor = torch.as_tensor(rows[begin:end], device=self.device)
            features = self.dataset.features(row_tensor)
            target = features[self.item_feature]
            user_indices = self.dataset.user[row_tensor]
            eligible = ~torch.as_tensor(seen[begin:end].toarray(), device=self.device)
            eligible.scatter_(1, target[:, None] - 1, True)
            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                prediction = self._beam(model, features[self.history_feature], eligible, user_indices=user_indices)
            hit = prediction.eq(target[:, None])
            ranks.append((hit.long().argmax(dim=1) + 1).masked_fill(~hit.any(dim=1), self.beam_width + 1))
        return ranking_metrics(ranks)

    def run(self, training, directory, epochs, seed, mixed_precision):
        torch.manual_seed(seed)
        config = T5Config(
            vocab_size=len(self.tokenizer),
            d_model=TIGER_D_MODEL,
            d_kv=TIGER_D_KV,
            d_ff=TIGER_D_FF,
            num_layers=TIGER_NUM_LAYERS,
            num_decoder_layers=TIGER_NUM_LAYERS,
            num_heads=TIGER_NUM_HEADS,
            dropout_rate=TIGER_DROPOUT,
            initializer_factor=TIGER_INITIALIZER_FACTOR,
            pad_token_id=self.pad,
            eos_token_id=self.eos,
            decoder_start_token_id=self.pad,
        )
        model = TIGERModel(config).to(self.device)
        histories, targets = training
        valid_users, valid_positions = targets.ne(0).nonzero(as_tuple=True)
        steps_per_epoch = (valid_users.numel() + self.batch_size - 1) // self.batch_size
        total_steps = steps_per_epoch * epochs
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * TIGER_WARMUP_RATIO), total_steps)
        amp_dtype = torch.bfloat16 if mixed_precision else (torch.float16 if self.device.type == "cuda" else None)
        self.protocol["precision"] = {torch.bfloat16: "bf16 autocast", torch.float16: "fp16 autocast", None: "float32"}[amp_dtype]
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        generator = torch.Generator().manual_seed(seed)
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "model.pth"
        config.save_pretrained(directory)
        history = []
        best_score, best_epoch = -float("inf"), 0
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            loss = self._train_epoch(model, histories, targets, valid_users, valid_positions, optimizer, scheduler, scaler, amp_dtype, generator)
            should_eval = epoch % self.eval_interval == 0 or epoch == epochs
            if should_eval:
                score = self._evaluate(model, self.dataset.valid, self.dataset.valid_seen, amp_dtype)["NDCG@10"]
                seconds = time.perf_counter() - start
                history.append({"epoch": epoch, "train_loss": loss, "validation_ndcg_at_10": score, "seconds": seconds})
                print(f"TIGER seed={seed} epoch {epoch}/{epochs}: loss={loss:.6f}, validation NDCG@10={score:.6f}, {seconds:.1f}s", flush=True)
                if score > best_score:
                    best_score, best_epoch = score, epoch
                    torch.save(model.state_dict(), checkpoint)
            else:
                seconds = time.perf_counter() - start
                history.append({"epoch": epoch, "train_loss": loss, "seconds": seconds})
                print(f"TIGER seed={seed} epoch {epoch}/{epochs}: loss={loss:.6f}, {seconds:.1f}s", flush=True)
        model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        metrics = self._evaluate(model, self.dataset.test, self.dataset.test_seen, amp_dtype)
        print(f"TIGER seed={seed} test: {metrics}", flush=True)
        return {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "history": history, "test": metrics}
