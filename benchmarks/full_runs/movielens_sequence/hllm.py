"""Run MovieLens-1M HLLM with explicit micro-batch and optimizer settings."""

import argparse
from pathlib import Path

from benchmarks.full_runs._distributed import benchmark_device, create_output_directory, is_primary, supports_bf16, world_size
from benchmarks.full_runs._sequence.artifacts import sha256
from benchmarks.full_runs._sequence.data import training_sequences
from benchmarks.full_runs._sequence.hllm import MODEL_NAME, HLLMConfig, run_trial
from benchmarks.full_runs.movielens_sequence import BENCHMARK


def main():
    """Run end-to-end HLLM with the standalone command and its detailed controls."""
    from benchmarks.full import _write_report
    from benchmarks.runner import collect_run_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Existing benchmark interactions.csv or original ratings.dat.")
    parser.add_argument("--movies", dest="metadata", type=Path, required=True, help="MovieLens-1M movies.dat.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--checkpoint", type=Path, help="Local causal LLM checkpoint. Defaults to the pinned TinyLlama-1.1B 3T checkpoint.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=HLLMConfig.seed)
    parser.add_argument("--epochs", type=int, default=HLLMConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=HLLMConfig.batch_size)
    parser.add_argument("--micro-batch-size", type=int, default=HLLMConfig.micro_batch_size)
    parser.add_argument("--item-batch-size", type=int, default=HLLMConfig.item_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=HLLMConfig.eval_batch_size)
    parser.add_argument("--negatives", type=int, default=HLLMConfig.negatives)
    parser.add_argument("--offload-optimizer", action="store_true", help="Use BF16 CUDA parameters and FP32 CPU AdamW with a file-backed second moment.")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=HLLMConfig.gradient_checkpointing)
    options = vars(parser.parse_args())
    data_path = options.pop("data")
    output = options.pop("output")
    device_name = options.pop("device")
    try:
        config = HLLMConfig(**options)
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
        data = BENCHMARK.dataset(data_path, device, split)
        split_hash = sha256(split) if split is not None else None
        trial = run_trial(data, training_sequences(data), output, config, split_hash, supports_bf16(device), BENCHMARK.text_loader)
        if primary:
            metadata["epochs"] = config.epochs
            metadata["world_size"] = world_size()
            _write_report(output, {"dataset": "movielens_sequence", "path": str(data_path), "device": str(device), "run": metadata, "metrics": {MODEL_NAME: trial["test"]}})


if __name__ == "__main__":
    main()
