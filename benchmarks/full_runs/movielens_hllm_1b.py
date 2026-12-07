"""Train both TinyLlama towers on the MovieLens-1M sequence benchmark."""

import argparse
import hashlib
import math
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer, LlamaModel, get_cosine_schedule_with_warmup

from benchmarks.full_runs._distributed import benchmark_device, create_output_directory, is_primary, supports_bf16, world_size
from benchmarks.full_runs.movielens import SEED, _rank_catalog, _ranking_metrics
from benchmarks.full_runs.movielens_sequence import HISTORY_FEATURE
from torch_rechub.models.generative import HLLMModel
from torch_rechub.trainers import HLLMTrainer

MODEL_NAME = "HLLM-1B"
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
BASE_REVISION = "59f6f375b26bde864a6ca194a9a3044570490064"
ITEM_PROMPT = "Compress the following sentence into embedding: "
TEXT_LENGTH = 256
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP = 0.10


@dataclass(frozen=True)
class HLLM1BConfig:
    """Training and input settings for one HLLM-1B trial."""

    movies: Path
    checkpoint: Path | None = None
    seed: int = SEED
    epochs: int = 5
    batch_size: int = 128
    micro_batch_size: int = 8
    item_batch_size: int = 64
    eval_batch_size: int = 32
    negatives: int = 512
    offload_optimizer: bool = False
    gradient_checkpointing: bool = True

    def __post_init__(self):
        for name in ("epochs", "batch_size", "micro_batch_size", "item_batch_size", "eval_batch_size", "negatives"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.movies.is_file():
            raise ValueError(f"Movie metadata file not found: {self.movies}")


def _movie_tokens(path, movie_ids, tokenizer):
    metadata = {}
    with path.open(encoding="latin-1") as source:
        for line in source:
            movie, title, genres = line.rstrip("\r\n").split("::")
            metadata[int(movie)] = f"{ITEM_PROMPT}title: {title}genres: {genres}"
    missing = set(movie_ids).difference(metadata)
    if missing:
        raise ValueError(f"Movie metadata is missing {len(missing)} IDs, including {min(missing)}.")
    tokens = tokenizer([metadata[movie] for movie in movie_ids], truncation=True, max_length=TEXT_LENGTH)["input_ids"]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    width = max(map(len, tokens))
    input_ids = torch.full((len(tokens) + 1, width), pad, dtype=torch.long)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for movie, token_ids in enumerate(tokens, start=1):
        input_ids[movie, -len(token_ids):] = torch.as_tensor(token_ids)
        mask[movie, -len(token_ids):] = True
    return input_ids, mask


def _load_model(checkpoint, revision, device, offload, gradient_checkpointing):
    options = {"revision": revision, "device_map": {"": device}, "dtype": torch.bfloat16 if offload else torch.float32, "attn_implementation": "sdpa"}
    item = LlamaModel.from_pretrained(checkpoint, **options)
    user = LlamaModel.from_pretrained(checkpoint, **options)
    if gradient_checkpointing:
        for decoder in (item, user):
            decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if item.config.attention_dropout or user.config.attention_dropout:
        raise ValueError("This runner requires dropout-free TinyLlama decoders for exact item re-encoding.")
    return HLLMModel.from_backbones(item, user, max_text_length=TEXT_LENGTH)


@torch.no_grad()
def _evaluate(trainer, data, rows, seen, batch_size):
    model, device = trainer.model, trainer.device
    model.eval()
    movie_ids = torch.arange(1, data.n_items + 1, device=device)
    vectors = trainer.item_vectors(movie_ids)
    catalog = F.normalize(vectors[1:], dim=-1)
    ranks, aucs = [], []
    for start in range(0, len(rows), batch_size):
        end = start + batch_size
        features = data.features(torch.as_tensor(rows[start:end], device=device))
        history = features[HISTORY_FEATURE]
        history = history[:, -history.count_nonzero(dim=1).max().item():]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=trainer.mixed_precision):
            states = model.encode_users(vectors[history], history.ne(0))[:, -1]
        scores = F.normalize(states.float(), dim=-1) @ catalog.T
        rank, auc = _rank_catalog(scores, features["movie_id"], movie_ids, seen[start:end])
        ranks.append(rank)
        aucs.append(auc)
    return _ranking_metrics(ranks, aucs)


def _train(config, trainer, data, training, protocol, directory):
    model, device = trainer.model, trainer.device
    histories, labels = training
    total_steps = math.ceil(data.n_users / config.batch_size) * config.epochs
    scheduler = get_cosine_schedule_with_warmup(trainer.optimizer, int(total_steps * WARMUP), total_steps)
    sampler = torch.Generator().manual_seed(config.seed)
    best_metric, step = -math.inf, 0
    checkpoint = directory / "model.pth"
    primary = is_primary()

    def record():
        path = directory / "protocol.yaml"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
        temporary.replace(path)

    if primary:
        print(f"{MODEL_NAME}: {data.n_users:,} users, {data.n_items:,} movies, {len(data.train):,} training targets, {total_steps} optimizer steps", flush=True)
        record()
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum, target_count = 0.0, 0
        for rows in torch.randperm(data.n_users, generator=sampler).split(config.batch_size):
            start = time.perf_counter()
            rows = rows.to(device)
            negatives = torch.randint(1, data.n_items + 1, (config.negatives,), generator=sampler).to(device)
            loss, count = trainer.backward(histories[rows], labels[rows], negatives)
            if not math.isfinite(loss) or not model.logit_scale.grad.isfinite():
                raise FloatingPointError(f"Non-finite loss or temperature gradient at step {step + 1}.")
            if step == 0 and primary:
                protocol["first_gradient_norms"] = {
                    "item": model.item_llm.layers[0].self_attn.q_proj.weight.grad.float().norm().item(),
                    "user": model.user_llm.layers[0].self_attn.q_proj.weight.grad.float().norm().item(),
                }
            trainer.step()
            scheduler.step()
            step += 1
            loss_sum += loss
            target_count += count
            if primary:
                seconds = time.perf_counter() - start
                print(f"epoch {epoch}/{config.epochs} step {step}/{total_steps}: loss={loss / count:.5f}, {seconds:.1f}s", flush=True)
                protocol["last_step"] = {"step": step, "loss": loss / count, "seconds": seconds}
                if device.type == "cuda":
                    protocol["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                record()
        if primary:
            print(f"epoch {epoch}/{config.epochs}: evaluating validation catalog", flush=True)
            validation = _evaluate(trainer, data, data.valid, data.valid_seen, config.eval_batch_size)
            score = validation["NDCG@10"]
            protocol["epochs"].append({"epoch": epoch, "train_loss": loss_sum / target_count, "validation_ndcg_at_10": score, "validation": validation})
            if score > best_metric:
                best_metric = score
                protocol["best_epoch"] = epoch
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)
            record()
            print(f"epoch {epoch}/{config.epochs} validation: {validation}", flush=True)
        if trainer.world_size > 1:
            dist.barrier()
    if not primary:
        return None
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
    metrics = _evaluate(trainer, data, data.test, data.test_seen, config.eval_batch_size)
    protocol["test"] = metrics
    record()
    return metrics


def run_trial(data, training, directory, config, split_sha256, mixed_precision):
    """Run one seed on the shared MovieLens split and return the benchmark trial."""
    if config.offload_optimizer and not mixed_precision:
        raise ValueError("--offload-optimizer requires a CUDA device that supports BF16.")
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    checkpoint = config.checkpoint or BASE_MODEL
    revision = None if config.checkpoint else BASE_REVISION
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    item_input_ids, item_attention_mask = _movie_tokens(config.movies, data.movie_ids, tokenizer)
    model = _load_model(checkpoint, revision, data.item.device, config.offload_optimizer, config.gradient_checkpointing)
    protocol = {
        "model": MODEL_NAME,
        "checkpoint": str(checkpoint),
        "revision": revision,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "hidden_size": model.item_llm.config.hidden_size,
        "layers_per_tower": model.item_llm.config.num_hidden_layers,
        "split_sha256": split_sha256,
        "movies_sha256": hashlib.sha256(config.movies.read_bytes()).hexdigest(),
        "training_sampling": "user_sequence",
        "train_targets": len(data.train),
        "validation_targets": len(data.valid),
        "test_targets": len(data.test),
        "history": data.history,
        "max_text_length": TEXT_LENGTH,
        "seed": config.seed,
        "world_size": world_size(),
        "epochs_requested": config.epochs,
        "batch_size": config.batch_size,
        "micro_batch_size": config.micro_batch_size,
        "item_batch_size": config.item_batch_size,
        "eval_batch_size": config.eval_batch_size,
        "negatives": config.negatives,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_fraction": WARMUP,
        "optimizer": "FP32 AdamW with CPU offload" if config.offload_optimizer else "FP32 AdamW",
        "parameter_dtype": str(model.item_token.dtype),
        "gradient_checkpointing": config.gradient_checkpointing,
        "selection_metric": "NDCG@10",
        "epochs": [],
    }
    optimizer_workspace = tempfile.TemporaryDirectory(prefix="optimizer-", dir=directory) if config.offload_optimizer else nullcontext()
    with optimizer_workspace as scratch:
        trainer = HLLMTrainer(
            model,
            item_input_ids,
            item_attention_mask,
            item_batch_size=config.item_batch_size,
            micro_batch_size=config.micro_batch_size,
            mixed_precision=mixed_precision,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            offload_directory=Path(scratch) if scratch is not None else None
        )
        metrics = _train(config, trainer, data, training, protocol, directory)
        del trainer  # Release mapped optimizer state before removing its workspace.
    if metrics is None:
        return None
    return {"seed": config.seed, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": protocol["best_epoch"], "history": protocol["epochs"], "test": metrics}


def main():
    """Run HLLM-1B with the standalone command and its detailed controls."""
    from benchmarks.full import _write_report
    from benchmarks.full_runs.movielens import _Interactions
    from benchmarks.full_runs.movielens_sequence import HISTORY, _training_sequences
    from benchmarks.runner import collect_run_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Existing benchmark interactions.csv or original ratings.dat.")
    parser.add_argument("--movies", type=Path, required=True, help="MovieLens-1M movies.dat.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--checkpoint", type=Path, help="Local TinyLlama checkpoint. Defaults to the pinned TinyLlama 3T checkpoint.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=HLLM1BConfig.seed)
    parser.add_argument("--epochs", type=int, default=HLLM1BConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=HLLM1BConfig.batch_size)
    parser.add_argument("--micro-batch-size", type=int, default=HLLM1BConfig.micro_batch_size)
    parser.add_argument("--item-batch-size", type=int, default=HLLM1BConfig.item_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=HLLM1BConfig.eval_batch_size)
    parser.add_argument("--negatives", type=int, default=HLLM1BConfig.negatives)
    parser.add_argument("--offload-optimizer", action="store_true", help="Use BF16 CUDA parameters and FP32 CPU AdamW with a file-backed second moment.")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=HLLM1BConfig.gradient_checkpointing)
    options = vars(parser.parse_args())
    data_path = options.pop("data")
    output = options.pop("output")
    device_name = options.pop("device")
    try:
        config = HLLM1BConfig(**options)
    except ValueError as exc:
        parser.error(str(exc))
    with benchmark_device(device_name) as device:
        try:
            create_output_directory(output, exist_ok=False)
        except FileExistsError as exc:
            parser.error(str(exc))
        primary = is_primary()
        metadata = collect_run_metadata() if primary else None
        split = output / "interactions.csv" if primary else None
        data = _Interactions(data_path, device, split_path=split, history=HISTORY, user_sequence=True)
        split_hash = hashlib.sha256(split.read_bytes()).hexdigest() if split is not None else None
        trial = run_trial(data, _training_sequences(data), output, config, split_hash, supports_bf16(device))
        if primary:
            metadata["epochs"] = config.epochs
            metadata["world_size"] = world_size()
            _write_report(output, {"dataset": "movielens_sequence", "path": str(data_path), "device": str(device), "run": metadata, "metrics": {MODEL_NAME: trial["test"]}})


if __name__ == "__main__":
    main()
