"""Compare recommendation models on a full dataset described in benchmarks/configs/full.yaml."""

import argparse
import importlib
import math
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).parent / "configs" / "full.yaml"
# yapf: disable
SUPPORTED_MODELS = {
    "movielens": ("YoutubeDNN", "MIND", "ComirecDR", "ComirecSA", "DSSM", "GRU4Rec", "NARM", "STAMP", "SASRec", "SINE"),
    "movielens_sequence": ("SASRec", "HSTU", "HLLM-Cached", "TIGER", "HLLM"),
    "amazon_beauty_sequence": ("SASRec", "HSTU", "HLLM-Cached", "TIGER", "HLLM"),
    "criteo": ("WideDeep", "DeepFM", "DCN"),
    "avazu": ("WideDeep", "DeepFM", "DCN"),
    "amazon": ("DIN",),
    "census": ("SharedBottom", "ESMM", "MMOE", "PLE", "PLE-2", "AITM"),
    "ali_ccp": ("DeepFM", "MMOE"),
    "aliexpress": ("SharedBottom", "AITM"),
}
# yapf: enable


def _peek_dataset(argv):
    """Find the positional dataset name before parsing dataset-specific options."""
    value_flags = {"--config", "--data", "--epochs", "--device", "--output"}
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token in value_flags:
            skip_next = True
            continue
        if token.startswith("-"):
            continue
        if token in SUPPORTED_MODELS:
            return token
    return None


def _load_experiment(dataset, parser):
    try:
        return importlib.import_module(f"benchmarks.full_runs.{dataset}")
    except ModuleNotFoundError as exc:
        if exc.name == "pyarrow":
            parser.error(f"{dataset} requires PyArrow. Install it with uv sync --extra benchmark --extra bigdata.")
        raise


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SUPPORTED_MODELS)
    parser.add_argument("--config", type=Path, default=CONFIG, help="YAML file with data paths and model lists.")
    parser.add_argument("--data", type=Path, help="Override the selected dataset's path.")
    parser.add_argument("--models", nargs="+", help="Run only the named models, in this order.")
    parser.add_argument("--epochs", type=int, help="Train for this many epochs and restore the best validation checkpoint.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="Directory for this comparison and its checkpoints.")
    dataset_hint = _peek_dataset(argv)
    experiment = None
    if dataset_hint is not None:
        try:
            experiment = _load_experiment(dataset_hint, parser)
        except SystemExit:
            if "-h" not in argv and "--help" not in argv:
                raise
        if experiment is not None and hasattr(experiment, "add_cli_arguments"):
            experiment.add_cli_arguments(parser)
    args = parser.parse_args(argv)
    if experiment is None:
        experiment = _load_experiment(args.dataset, parser)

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

    options, report_epochs, output_name, exist_ok, distributed_allowed = {}, epochs, args.dataset, True, False
    if hasattr(experiment, "resolve_cli_options"):
        try:
            options, report_epochs, output_name, exist_ok, distributed_allowed = experiment.resolve_cli_options(models, config, args, epochs)
        except ValueError as exc:
            parser.error(str(exc))

    from benchmarks.full_runs._distributed import benchmark_device, create_output_directory, distributed_requested, is_primary, world_size
    from benchmarks.runner import collect_run_metadata

    if distributed_requested() and not distributed_allowed:
        parser.error("torchrun requires a distributed-capable single-model run (e.g. movielens_sequence --models HLLM).")
    output = args.output or Path("benchmark_results") / "full" / output_name
    with benchmark_device(args.device) as device:
        try:
            create_output_directory(output, exist_ok=exist_ok)
        except FileExistsError:
            if exist_ok:
                raise
            parser.error(f"This run requires a new output directory: {output}")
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
