"""Common training and CLI protocol for chronological next-item benchmarks."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
import yaml

from benchmarks.full_runs._distributed import is_primary, supports_bf16, world_size
from benchmarks.full_runs._sequence.artifacts import read_item_artifacts, sha256
from benchmarks.full_runs._sequence.data import Interactions, training_sequences
from benchmarks.full_runs._sequence.evaluation import rank_catalog, ranking_metrics
from torch_rechub.basic.features import SequenceFeature
from torch_rechub.models.generative import HLLMModel, HSTUModel
from torch_rechub.models.matching import SASRec


@dataclass(frozen=True)
class SequenceBenchmarkConfig:
    """Dataset-specific input adapters and budgets for a shared sequence run."""

    name: str
    load_events: Callable
    item_feature: str
    text_loader: Callable
    metadata_flag: str
    metadata_file: str
    history: int
    batch_size: int
    embed_dim: int
    dropout: float
    epochs: int
    tiger_eval_batch_size: int
    seeds: tuple[int, ...] = (2022, 2023, 2024)
    layers: int = 2
    heads: int = 2
    temperature: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5

    def dataset(self, path, device, split_path=None):
        return Interactions(self.load_events(path), device, item_feature=self.item_feature, history=self.history, split_path=split_path if path != split_path else None)

    def add_cli_arguments(self, parser):
        parser.add_argument("--item-artifacts", type=Path, help="Catalog embeddings, semantic IDs and their ID map.")
        parser.add_argument(f"--{self.metadata_flag}", type=Path, help=f"{self.metadata_file} for end-to-end HLLM.")
        parser.add_argument("--checkpoint", type=Path, help="Local Llama checkpoint for end-to-end HLLM.")
        parser.add_argument("--offload-optimizer", action="store_true", help="Use FP32 CPU AdamW for end-to-end HLLM.")

    def resolve_cli_options(self, models, config, args, epochs):
        options = {} if args.item_artifacts is None else {"item_artifacts": args.item_artifacts.resolve()}
        metadata = getattr(args, self.metadata_flag)
        if "HLLM" not in models:
            if metadata is not None or args.checkpoint is not None or args.offload_optimizer:
                raise ValueError(f"--{self.metadata_flag}, --checkpoint and --offload-optimizer require --models HLLM.")
            return options, epochs, self.name, True, False

        if metadata is None:
            raise ValueError(f"HLLM requires --{self.metadata_flag} pointing to {self.metadata_file}.")
        try:
            from benchmarks.full_runs._sequence.hllm import HLLMConfig
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            raise ValueError("HLLM requires the generative dependencies. Install with uv sync --extra benchmark --extra generative.") from exc
        hllm_epochs = args.epochs if args.epochs is not None else config.get("hllm_epochs", HLLMConfig.epochs)
        options["hllm"] = HLLMConfig(metadata.resolve(), checkpoint=args.checkpoint, epochs=hllm_epochs, offload_optimizer=args.offload_optimizer)
        report_epochs = hllm_epochs if len(models) == 1 or hllm_epochs == epochs else None
        return options, report_epochs, self.name + "_hllm", False, len(models) == 1

    def run(self, data, output, models, device, epochs=None, item_artifacts=None, hllm=None):
        return run_comparison(self, data, output, models, device, epochs, item_artifacts, hllm)


def _model(cfg, name, vocab_size, item_embeddings=None):
    if name == "SASRec":
        history = SequenceFeature("hist_" + cfg.item_feature, vocab_size, cfg.embed_dim, pooling="concat", padding_idx=0)
        return SASRec([history], max_len=cfg.history, dropout_rate=cfg.dropout, num_blocks=cfg.layers, num_heads=cfg.heads)
    if name == "HSTU":
        return HSTUModel(
            vocab_size=vocab_size,
            d_model=cfg.embed_dim,
            n_heads=cfg.heads,
            n_layers=cfg.layers,
            dqk=cfg.embed_dim // cfg.heads,
            dv=cfg.embed_dim // cfg.heads,
            max_seq_len=cfg.history,
            dropout=cfg.dropout,
            use_time_embedding=False,
            use_output_bias=False,
            scale_input_embedding=True,
        )
    if name == "HLLM-Cached":
        return HLLMModel(
            item_embeddings=item_embeddings,
            vocab_size=vocab_size,
            d_model=cfg.embed_dim,
            n_heads=cfg.heads,
            n_layers=cfg.layers,
            max_seq_len=cfg.history,
            dropout=cfg.dropout,
            use_time_embedding=False,
            temperature=cfg.temperature,
            project_items=True,
            freeze_item_embeddings=False,
        )
    raise ValueError(f"Unsupported sequence model: {name}")


def _embedding_weights(model):
    if isinstance(model, SASRec):
        return model.item_emb.embed_dict[model.features[0].name].weight, model.position_emb.weight
    return model.token_embedding.weight, model.position_embedding.weight


@torch.no_grad()
def _initialize_embeddings(model, seed):
    items, positions = _embedding_weights(model)
    generator = torch.Generator().manual_seed(seed)
    torch.nn.init.xavier_uniform_(items, generator=generator)
    torch.nn.init.xavier_uniform_(positions, generator=generator)
    items[0].zero_()


def _encode(model, history):
    if isinstance(model, SASRec):
        features = {model.features[0].name: history}
        sequence_embeddings = model.item_emb(features, model.features)[:, 0]
        return model.seq_forward(features, sequence_embeddings)
    return model.encode(history)


def _scores(cfg, model, states):
    if isinstance(model, HLLMModel):
        return model.score_items(states)[..., 1:]
    items, _ = _embedding_weights(model)
    return F.linear(F.normalize(states.float()), F.normalize(items[1:].float())) / cfg.temperature


@torch.no_grad()
def _evaluate(cfg, model, data, rows, seen):
    model.eval()
    device = data.item.device
    item_ids = torch.arange(1, data.n_items + 1, device=device)
    ranks, aucs = [], []
    for begin in range(0, len(rows), cfg.batch_size):
        end = begin + cfg.batch_size
        features = data.features(torch.as_tensor(rows[begin:end], device=device))
        states = _encode(model, features[data.history_feature])[:, -1]
        scores = _scores(cfg, model, states)
        rank, auc = rank_catalog(scores, features[cfg.item_feature], item_ids, seen[begin:end])
        ranks.append(rank)
        aucs.append(auc)
    return ranking_metrics(ranks, aucs)


def _train_epoch(cfg, model, histories, targets, num_targets, optimizer, generator, mixed_precision):
    model.train()
    device = histories.device
    order = torch.randperm(len(histories), generator=generator).to(device)
    loss_sum = torch.zeros((), device=device)
    for rows in order.split(cfg.batch_size):
        optimizer.zero_grad(set_to_none=True)
        labels = targets[rows]
        valid = labels.ne(0)
        labels = labels[valid] - 1
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            states = _encode(model, histories[rows])
            scores = _scores(cfg, model, states[valid])
        loss = F.cross_entropy(scores.float(), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * labels.numel()
    return loss_sum.item() / num_targets


def _run_trial(cfg, name, dataset, training, directory, epochs, seed, mixed_precision, item_embeddings=None):
    torch.manual_seed(seed)
    model = _model(cfg, name, dataset.n_items + 1, item_embeddings)
    if name != "HLLM-Cached":
        _initialize_embeddings(model, seed)
    device = dataset.item.device
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "model.pth"
    best_score, best_epoch = -float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        loss = _train_epoch(cfg, model, *training, len(dataset.train), optimizer, generator, mixed_precision)
        score = _evaluate(cfg, model, dataset, dataset.valid, dataset.valid_seen)["NDCG@10"]
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": loss, "validation_ndcg_at_10": score, "seconds": seconds})
        print(f"{name} seed={seed} epoch {epoch}/{epochs}: loss={loss:.6f}, validation NDCG@10={score:.6f}, {seconds:.1f}s", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = _evaluate(cfg, model, dataset, dataset.test, dataset.test_seen)
    print(f"{name} seed={seed} test: {metrics}", flush=True)
    return {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "history": history, "test": metrics}


def run_comparison(cfg, data, output, models, device, epochs, item_artifacts, hllm):
    if "HLLM" in models and hllm is None:
        raise ValueError("HLLM needs item metadata and training settings.")
    if world_size() > 1 and list(models) != ["HLLM"]:
        raise ValueError("Distributed sequence runs require HLLM as the only model.")
    device = torch.device(device)
    epochs = cfg.epochs if epochs is None else epochs
    primary = is_primary()
    split_path = output / "interactions.csv" if primary else None
    dataset = cfg.dataset(data, device, split_path)
    training = training_sequences(dataset)
    item_embeddings = semantic_ids = None
    if {"HLLM-Cached", "TIGER"}.intersection(models):
        item_embeddings, semantic_ids, fingerprints = read_item_artifacts(item_artifacts, dataset, models)
    hardware = "CPU"
    native_bf16 = False
    mixed_precision = supports_bf16(device)
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
        with torch.cuda.device(device):
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    protocol = {
        "source_sha256": sha256(data) if primary else None,
        "split_sha256": sha256(split_path) if primary else None,
        "interactions": dataset.item.numel(),
        "users": dataset.n_users,
        "items": dataset.n_items,
        "training_sampling": "user_sequence",
        "train_sequences": training[0].size(0),
        "train_targets": len(dataset.train),
        "validation_targets": len(dataset.valid),
        "test_targets": len(dataset.test),
        "history": cfg.history,
        "hardware": hardware,
        "precision_by_model": {},
        "native_bf16": native_bf16,
        "selection_metric": "NDCG@10",
        "models": {},
    }
    if any(name != "HLLM" for name in models):
        protocol.update({
            "seeds": list(cfg.seeds),
            "epochs_per_seed": epochs,
            "optimizer": "AdamW",
        })
    if {"SASRec", "HSTU", "HLLM-Cached"}.intersection(models):
        protocol.update(
            {
                "batch_size": cfg.batch_size,
                "embedding_dim": cfg.embed_dim,
                "layers": cfg.layers,
                "heads": cfg.heads,
                "dropout": cfg.dropout,
                "learning_rate": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
                "temperature": cfg.temperature,
                "loss": "full-catalog cross entropy",
            }
        )
    if "HLLM-Cached" in models:
        protocol["hllm_cached_item_embeddings"] = "trainable (semantic-initialized)"
    if hllm is not None:
        protocol["hllm"] = {"seeds": [hllm.seed], "epochs_per_seed": hllm.epochs, "world_size": world_size()}
    if item_embeddings is not None or semantic_ids is not None:
        protocol["item_artifacts"] = fingerprints
    if semantic_ids is not None:
        from benchmarks.full_runs._sequence.tiger import TigerTrial

        tiger = TigerTrial(dataset, semantic_ids, output / "TIGER", eval_batch_size=cfg.tiger_eval_batch_size)
        protocol["tiger"] = tiger.protocol
    if primary:
        print(f"{cfg.name} users={dataset.n_users:,}, items={dataset.n_items:,}, history={cfg.history}, training sequences={training[0].size(0):,}, training targets={len(dataset.train):,}", flush=True)
    results = {}
    for name in models:
        trials = []
        protocol["models"][name] = trials
        seeds = (hllm.seed,) if name == "HLLM" else cfg.seeds
        for seed in seeds:
            directory = output / name / str(seed)
            if name == "TIGER":
                trial = tiger.run(training, directory, epochs, seed, mixed_precision)
            elif name == "HLLM":
                from benchmarks.full_runs._sequence.hllm import run_trial

                trial = run_trial(dataset, training, directory, hllm, protocol["split_sha256"], mixed_precision, cfg.text_loader)
            else:
                trial = _run_trial(cfg, name, dataset, training, directory, epochs, seed, mixed_precision, item_embeddings)
            if trial is None:
                return {}
            precision = tiger.protocol["precision"] if name == "TIGER" else ("bf16 autocast" if mixed_precision else "float32")
            protocol["precision_by_model"][name] = precision
            trials.append(trial)
            (output / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
        results[name] = {metric: mean(trial["test"][metric] for trial in trials) for metric in trials[0]["test"]}
    return results
