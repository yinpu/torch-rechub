"""Compare recommendation models on a full dataset described in benchmarks/configs/full.yaml."""

import argparse
import importlib
import math
from pathlib import Path

import yaml

CONFIG = Path(__file__).parent / "configs" / "full.yaml"
# yapf: disable
SUPPORTED_MODELS = {
    "movielens": ("YoutubeDNN", "MIND", "ComirecDR", "ComirecSA", "DSSM", "GRU4Rec", "NARM", "STAMP", "SASRec", "SINE"),
    "movielens_sequence": ("SASRec", "HSTU", "HLLM", "TIGER", "HLLM-1B"),
    "criteo": ("WideDeep", "DeepFM", "DCN"),
    "avazu": ("WideDeep", "DeepFM", "DCN"),
    "amazon": ("DIN",),
    "census": ("SharedBottom", "ESMM", "MMOE", "PLE", "PLE-2", "AITM"),
    "ali_ccp": ("DeepFM", "MMOE"),
    "aliexpress": ("SharedBottom", "AITM"),
}
# yapf: enable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SUPPORTED_MODELS)
    parser.add_argument("--config", type=Path, default=CONFIG, help="YAML file with data paths and model lists.")
    parser.add_argument("--data", type=Path, help="Override the selected dataset's path.")
    parser.add_argument("--models", nargs="+", help="Run only the named models, in this order.")
    parser.add_argument("--epochs", type=int, help="Train for this many epochs and restore the best validation checkpoint.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="Directory for this comparison and its checkpoints.")
    parser.add_argument("--item-artifacts", type=Path, help="MovieLens sequence item vectors, semantic IDs, and their movie ID map.")
    parser.add_argument("--movies", type=Path, help="MovieLens-1M movies.dat for HLLM-1B.")
    parser.add_argument("--checkpoint", type=Path, help="Local TinyLlama checkpoint for HLLM-1B.")
    parser.add_argument("--offload-optimizer", action="store_true", help="Use FP32 CPU AdamW for HLLM-1B.")
    args = parser.parse_args()
    if args.item_artifacts is not None and args.dataset != "movielens_sequence":
        parser.error("--item-artifacts is only supported by movielens_sequence.")

    with args.config.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)[args.dataset]
    data = (args.data or Path(config["path"])).resolve()
    if not data.exists():
        parser.error(f"Data not found: {data}. Set the path in {args.config} or pass --data.")
    models = args.models if args.models is not None else config["models"]
    if not isinstance(models, list) or not models:
        parser.error("Select at least one model in the models list.")
    supported = SUPPORTED_MODELS[args.dataset]
    for name in models:
        if name not in supported:
            parser.error(f"Unknown {args.dataset} model {name!r}. Choose from {', '.join(supported)}.")
    if len(set(models)) != len(models):
        parser.error("Each model should appear once in a comparison.")

    epochs = args.epochs if args.epochs is not None else config.get("epochs")
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        parser.error("epochs must be a positive integer")

    options = {} if args.item_artifacts is None else {"item_artifacts": args.item_artifacts.resolve()}
    report_epochs = epochs
    output_name = args.dataset
    if "HLLM-1B" in models:
        if args.movies is None:
            parser.error("HLLM-1B requires --movies pointing to movies.dat.")
        try:
            from benchmarks.full_runs.movielens_hllm_1b import HLLM1BConfig
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            parser.error("HLLM-1B requires the generative dependencies. Install with uv sync --extra benchmark --extra generative.")
        try:
            hllm_epochs = args.epochs if args.epochs is not None else config.get("hllm_1b_epochs", HLLM1BConfig.epochs)
            options["hllm_1b"] = HLLM1BConfig(args.movies.resolve(), checkpoint=args.checkpoint, epochs=hllm_epochs, offload_optimizer=args.offload_optimizer)
        except ValueError as exc:
            parser.error(str(exc))
        report_epochs = hllm_epochs if len(models) == 1 or hllm_epochs == epochs else None
        output_name = "movielens_sequence_hllm_1b"
    elif args.movies is not None or args.checkpoint is not None or args.offload_optimizer:
        parser.error("--movies, --checkpoint and --offload-optimizer require --models HLLM-1B.")

    from benchmarks.full_runs._distributed import benchmark_device, create_output_directory, distributed_requested, is_primary, world_size
    from benchmarks.runner import collect_run_metadata

    if distributed_requested() and models != ["HLLM-1B"]:
        parser.error("torchrun requires a run with only --models HLLM-1B.")
    output = args.output or Path("benchmark_results") / "full" / output_name
    try:
        experiment = importlib.import_module(f"benchmarks.full_runs.{args.dataset}")
    except ModuleNotFoundError as exc:
        if exc.name == "pyarrow":
            parser.error(f"{args.dataset} requires PyArrow. Install it with uv sync --extra benchmark --extra bigdata.")
        raise
    with benchmark_device(args.device) as device:
        try:
            create_output_directory(output, exist_ok="HLLM-1B" not in models)
        except FileExistsError:
            if "HLLM-1B" not in models:
                raise
            parser.error(f"HLLM-1B requires a new output directory: {output}")
        primary = is_primary()
        metadata = collect_run_metadata() if primary else None
        metrics = experiment.run(data, output.resolve(), models, str(device), epochs=epochs, **options)
        if primary:
            if report_epochs is not None:
                metadata["epochs"] = report_epochs
            if world_size() > 1:
                metadata["world_size"] = world_size()
            result = {"dataset": args.dataset, "path": str(data), "device": str(device), "run": metadata, "metrics": metrics}
            _write_report(output, result)


def _write_report(output, result):
    """Save raw test scores and a Markdown table with one row per model."""
    run = result["run"]
    scores = result["metrics"]
    columns = list(dict.fromkeys(metric for row in scores.values() for metric in row))
    lines = [
        f"# {result['dataset']} benchmark",
        "",
        f"- Data: `{result['path']}`",
        f"- Device: `{result['device']}`",
    ]
    if "epochs" in run:
        lines.append(f"- Epochs: {run['epochs']}")
    if run.get("world_size", 1) > 1:
        lines.append(f"- Training processes: {run['world_size']}")
    lines.extend([
        f"- Git: `{run['git_commit']}`",
        f"- Started (UTC): {run['timestamp']}",
        "",
        "| Model | " + " | ".join(columns) + " |",
        "| --- | " + " | ".join("---:" for _ in columns) + " |",
    ])
    for name, row in scores.items():
        values = []
        for metric in columns:
            value = row.get(metric, math.nan)
            values.append(f"{value:.6f}" if math.isfinite(value) else "—")
        lines.append("| " + " | ".join([name, *values]) + " |")

    (output / "suite.yaml").write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = output / "suite.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Test results: {report.resolve()}")


if __name__ == "__main__":
    main()
