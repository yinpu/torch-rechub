"""Compare sequential and generative recommenders on the same MovieLens split."""

import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
import yaml

from benchmarks.full_runs._distributed import is_primary, supports_bf16, world_size
from benchmarks.full_runs.movielens import SEED, _Interactions, _rank_catalog, _ranking_metrics
from torch_rechub.basic.features import SequenceFeature
from torch_rechub.models.generative import HLLMModel, HSTUModel
from torch_rechub.models.matching import SASRec

HISTORY = 200
BATCH_SIZE = 64
SEEDS = (SEED, SEED + 1, SEED + 2)
EMBED_DIM = 32
LAYERS = 2
HEADS = 2
DROPOUT = 0.2
TEMPERATURE = 0.1
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
HISTORY_FEATURE = "hist_movie_id"


def _model(name, vocab_size, item_embeddings=None):
    if name == "SASRec":
        history = SequenceFeature(HISTORY_FEATURE, vocab_size, EMBED_DIM, pooling="concat", padding_idx=0)
        return SASRec([history], max_len=HISTORY, dropout_rate=DROPOUT, num_blocks=LAYERS, num_heads=HEADS)
    if name == "HSTU":
        return HSTUModel(
            vocab_size=vocab_size,
            d_model=EMBED_DIM,
            n_heads=HEADS,
            n_layers=LAYERS,
            dqk=EMBED_DIM // HEADS,
            dv=EMBED_DIM // HEADS,
            max_seq_len=HISTORY,
            dropout=DROPOUT,
            use_time_embedding=False,
            use_output_bias=False,
            scale_input_embedding=True,
        )
    if name == "HLLM":
        return HLLMModel(
            item_embeddings=item_embeddings,
            vocab_size=vocab_size,
            d_model=EMBED_DIM,
            n_heads=HEADS,
            n_layers=LAYERS,
            max_seq_len=HISTORY,
            dropout=DROPOUT,
            use_time_embedding=False,
            temperature=TEMPERATURE,
            project_items=True,
            freeze_item_embeddings=False,
        )
    raise ValueError(f"Unsupported sequence model: {name}")


def _embedding_weights(model):
    if isinstance(model, SASRec):
        return model.item_emb.embed_dict[HISTORY_FEATURE].weight, model.position_emb.weight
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
        features = {HISTORY_FEATURE: history}
        sequence_embeddings = model.item_emb(features, model.features)[:, 0]
        return model.seq_forward(features, sequence_embeddings)
    return model.encode(history)


def _scores(model, states):
    if isinstance(model, HLLMModel):
        return model.score_items(states)[..., 1:]
    items, _ = _embedding_weights(model)
    return F.linear(F.normalize(states.float()), F.normalize(items[1:].float())) / TEMPERATURE


def _training_sequences(dataset):
    rows = torch.as_tensor(dataset.valid - 1, device=dataset.item.device)
    features = dataset.features(rows)
    histories = features[HISTORY_FEATURE]
    targets = torch.cat((histories[:, 1:], features["movie_id"][:, None]), dim=1)
    return histories, targets.masked_fill(histories.eq(0), 0)


@torch.no_grad()
def _evaluate(model, data, rows, seen):
    model.eval()
    device = data.item.device
    movie_ids = torch.arange(1, data.n_items + 1, device=device)
    ranks, aucs = [], []
    for begin in range(0, len(rows), BATCH_SIZE):
        end = begin + BATCH_SIZE
        features = data.features(torch.as_tensor(rows[begin:end], device=device))
        states = _encode(model, features[HISTORY_FEATURE])[:, -1]
        scores = _scores(model, states)
        rank, auc = _rank_catalog(scores, features["movie_id"], movie_ids, seen[begin:end])
        ranks.append(rank)
        aucs.append(auc)
    return _ranking_metrics(ranks, aucs)


def _train_epoch(model, histories, targets, num_targets, optimizer, generator, mixed_precision):
    model.train()
    device = histories.device
    order = torch.randperm(len(histories), generator=generator).to(device)
    loss_sum = torch.zeros((), device=device)
    for rows in order.split(BATCH_SIZE):
        optimizer.zero_grad(set_to_none=True)
        labels = targets[rows]
        valid = labels.ne(0)
        labels = labels[valid] - 1
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            states = _encode(model, histories[rows])
            scores = _scores(model, states[valid])
        loss = F.cross_entropy(scores.float(), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * labels.numel()
    return loss_sum.item() / num_targets


def _run_trial(name, dataset, training, directory, epochs, seed, mixed_precision, item_embeddings=None):
    torch.manual_seed(seed)
    model = _model(name, dataset.n_items + 1, item_embeddings)
    if name != "HLLM":
        _initialize_embeddings(model, seed)
    device = dataset.item.device
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "model.pth"
    best_score, best_epoch = -float("inf"), 0
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        loss = _train_epoch(model, *training, len(dataset.train), optimizer, generator, mixed_precision)
        score = _evaluate(model, dataset, dataset.valid, dataset.valid_seen)["NDCG@10"]
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": loss, "validation_ndcg_at_10": score, "seconds": seconds})
        print(f"{name} seed={seed} epoch {epoch}/{epochs}: loss={loss:.6f}, validation NDCG@10={score:.6f}, {seconds:.1f}s", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = _evaluate(model, dataset, dataset.test, dataset.test_seen)
    print(f"{name} seed={seed} test: {metrics}", flush=True)
    return {"seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "history": history, "test": metrics}


def _read_item_artifacts(directory, dataset, models):
    if directory is None:
        raise ValueError("HLLM and TIGER require --item-artifacts with the MovieLens movie ID map and model inputs.")
    paths = {"movie_map": directory / "movie_id_map.json"}
    expected_map = {str(movie): index for index, movie in enumerate(dataset.movie_ids, start=1)}
    if json.loads(paths["movie_map"].read_text(encoding="utf-8")) != expected_map:
        raise ValueError("Item artifacts must use the benchmark's ascending MovieLens movie IDs, with row 0 reserved for padding.")
    item_embeddings = semantic_ids = None
    if "HLLM" in models:
        paths["embeddings"] = directory / "item_embeddings.pt"
        item_embeddings = torch.load(paths["embeddings"], map_location="cpu", weights_only=True)
        if not torch.is_tensor(item_embeddings) or item_embeddings.ndim != 2 or item_embeddings.shape[0] != dataset.n_items + 1:
            raise ValueError("Expected one finite embedding row per movie and a reserved padding row.")
        if not torch.isfinite(item_embeddings).all() or item_embeddings[0].ne(0).any() or not item_embeddings[1:].ne(0).any(dim=1).all():
            raise ValueError("Item embeddings must be finite, with a zero padding row and a nonzero vector for every movie.")
    if "TIGER" in models:
        paths["semantic_ids"] = directory / "semantic_ids.json"
        semantic_ids = json.loads(paths["semantic_ids"].read_text(encoding="utf-8"))
        if set(semantic_ids) != {str(index) for index in expected_map.values()}:
            raise ValueError("Semantic IDs must cover every benchmark item token.")
    fingerprints = {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in paths.items()}
    return item_embeddings, semantic_ids, fingerprints


def add_cli_arguments(parser):
    """Register MovieLens sequence-specific CLI options on `benchmarks.full`."""
    parser.add_argument("--item-artifacts", type=Path, help="MovieLens sequence item vectors, semantic IDs, and their movie ID map.")
    parser.add_argument("--movies", type=Path, help="MovieLens-1M movies.dat for HLLM-1B.")
    parser.add_argument("--checkpoint", type=Path, help="Local TinyLlama checkpoint for HLLM-1B.")
    parser.add_argument("--offload-optimizer", action="store_true", help="Use FP32 CPU AdamW for HLLM-1B.")


def resolve_cli_options(models, config, args, epochs):
    """Validate and assemble `movielens_sequence` CLI options for `benchmarks.full`."""
    options = {} if args.item_artifacts is None else {"item_artifacts": args.item_artifacts.resolve()}
    report_epochs = epochs
    output_name = "movielens_sequence"
    exist_ok = True
    distributed_allowed = False
    if "HLLM-1B" in models:
        if args.movies is None:
            raise ValueError("HLLM-1B requires --movies pointing to movies.dat.")
        try:
            from benchmarks.full_runs.movielens_sequence.hllm_1b import HLLM1BConfig
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            raise ValueError("HLLM-1B requires the generative dependencies. Install with uv sync --extra benchmark --extra generative.") from exc
        hllm_epochs = args.epochs if args.epochs is not None else config.get("hllm_1b_epochs", HLLM1BConfig.epochs)
        options["hllm_1b"] = HLLM1BConfig(args.movies.resolve(), checkpoint=args.checkpoint, epochs=hllm_epochs, offload_optimizer=args.offload_optimizer)
        report_epochs = hllm_epochs if len(models) == 1 or hllm_epochs == epochs else None
        output_name = "movielens_sequence_hllm_1b"
        exist_ok = False
        distributed_allowed = list(models) == ["HLLM-1B"]
    elif args.movies is not None or args.checkpoint is not None or args.offload_optimizer:
        raise ValueError("--movies, --checkpoint and --offload-optimizer require --models HLLM-1B.")
    return options, report_epochs, output_name, exist_ok, distributed_allowed


def run(data, output, models, device, epochs=None, item_artifacts=None, hllm_1b=None):
    if "HLLM-1B" in models and hllm_1b is None:
        raise ValueError("HLLM-1B needs its movie metadata and training settings.")
    if world_size() > 1 and list(models) != ["HLLM-1B"]:
        raise ValueError("Distributed MovieLens runs require HLLM-1B as the only model.")
    device = torch.device(device)
    epochs = 10 if epochs is None else epochs
    primary = is_primary()
    split_path = output / "interactions.csv" if primary else None
    dataset = _Interactions(data, device, split_path=split_path, history=HISTORY, user_sequence=True)
    training = _training_sequences(dataset)
    item_embeddings = semantic_ids = None
    if {"HLLM", "TIGER"}.intersection(models):
        item_embeddings, semantic_ids, fingerprints = _read_item_artifacts(item_artifacts, dataset, models)
    hardware = "CPU"
    mixed_precision = supports_bf16(device)
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    protocol = {
        "source_sha256": hashlib.sha256(data.read_bytes()).hexdigest() if primary else None,
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest() if primary else None,
        "interactions": dataset.item.numel(),
        "users": dataset.n_users,
        "items": dataset.n_items,
        "training_sampling": "user_sequence",
        "train_sequences": training[0].size(0),
        "train_targets": len(dataset.train),
        "validation_targets": len(dataset.valid),
        "test_targets": len(dataset.test),
        "history": HISTORY,
        "hardware": hardware,
        "precision": "bf16 autocast" if mixed_precision else "float32",
        "selection_metric": "NDCG@10",
        "models": {},
    }
    if any(name != "HLLM-1B" for name in models):
        protocol.update({
            "seeds": list(SEEDS),
            "epochs_per_seed": epochs,
            "optimizer": "AdamW",
        })
    if {"SASRec", "HSTU", "HLLM"}.intersection(models):
        protocol.update(
            {
                "batch_size": BATCH_SIZE,
                "embedding_dim": EMBED_DIM,
                "layers": LAYERS,
                "heads": HEADS,
                "dropout": DROPOUT,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "temperature": TEMPERATURE,
                "loss": "full-catalog cross entropy",
            }
        )
    if "HLLM" in models:
        protocol["hllm_item_embeddings"] = "trainable (semantic-initialized)"
    if hllm_1b is not None:
        protocol["hllm_1b"] = {"seeds": [hllm_1b.seed], "epochs_per_seed": hllm_1b.epochs, "world_size": world_size()}
    if item_embeddings is not None or semantic_ids is not None:
        protocol["item_artifacts"] = fingerprints
    if semantic_ids is not None:
        from benchmarks.full_runs.movielens_sequence.tiger import TigerTrial

        tiger = TigerTrial(dataset, semantic_ids, output / "TIGER")
        protocol["tiger"] = tiger.protocol
    if primary:
        print(f"MovieLens users={dataset.n_users:,}, movies={dataset.n_items:,}, history={HISTORY}, training sequences={training[0].size(0):,}, training targets={len(dataset.train):,}", flush=True)
    results = {}
    for name in models:
        trials = []
        protocol["models"][name] = trials
        seeds = (hllm_1b.seed,) if name == "HLLM-1B" else SEEDS
        for seed in seeds:
            directory = output / name / str(seed)
            if name == "TIGER":
                trial = tiger.run(training, directory, epochs, seed, mixed_precision)
            elif name == "HLLM-1B":
                from benchmarks.full_runs.movielens_sequence.hllm_1b import run_trial

                trial = run_trial(dataset, training, directory, hllm_1b, protocol["split_sha256"], mixed_precision)
            else:
                trial = _run_trial(name, dataset, training, directory, epochs, seed, mixed_precision, item_embeddings)
            if trial is None:
                return {}
            trials.append(trial)
            (output / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
        results[name] = {metric: mean(trial["test"][metric] for trial in trials) for metric in trials[0]["test"]}
    return results
