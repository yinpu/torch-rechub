"""Command-line settings shared by the chronological sequence suites."""

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunOptions:
    kwargs: dict
    report_epochs: int | None
    output_name: str
    require_new_output: bool = False
    distributed: bool = False


def add_arguments(parser, dataset):
    parser.add_argument("--item-artifacts", type=Path, help="Item map with embeddings for HLLM or semantic IDs for TIGER.")
    group = parser.add_argument_group("HierarchicalHLLM training", argument_default=argparse.SUPPRESS)
    flag = "--movies" if dataset == "movielens_sequence" else "--meta"
    group.add_argument(flag, dest="metadata", type=Path, help="Item text metadata for the selected dataset.")
    group.add_argument("--checkpoint", type=Path, help="Local Llama checkpoint. Defaults to the pinned TinyLlama-1.1B checkpoint.")
    group.add_argument("--offload-optimizer", action="store_true", help="Use BF16 CUDA weights and FP32 CPU AdamW.")
    group.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, help="Recompute decoder activations (enabled by default).")
    for name in ("seed", "batch-size", "micro-batch-size", "item-batch-size", "eval-batch-size", "negatives"):
        group.add_argument("--" + name, type=int)


def resolve_options(benchmark, models, config, args, epochs):
    if {"HLLM", "TIGER"}.intersection(models) and args.item_artifacts is None:
        raise ValueError("HLLM and TIGER require --item-artifacts.")
    options = {"item_artifacts": args.item_artifacts}
    budgets = dict.fromkeys(models, benchmark.epochs if epochs is None else epochs)
    if "TIGER" in models:
        budget = args.epochs or config.get("tiger_epochs", benchmark.tiger_epochs or budgets["TIGER"])
        if type(budget) is not int or budget < 1:
            raise ValueError("tiger_epochs must be a positive integer")
        options["tiger_epochs"] = budgets["TIGER"] = budget

    keys = ("metadata", "checkpoint", "offload_optimizer", "gradient_checkpointing", "seed", "batch_size", "micro_batch_size", "item_batch_size", "eval_batch_size", "negatives")
    settings = {key: vars(args)[key] for key in keys if key in vars(args)}
    hierarchical = "HierarchicalHLLM" in models
    if settings and not hierarchical:
        raise ValueError("End-to-end training options require --models HierarchicalHLLM.")
    if hierarchical:
        if "metadata" not in settings:
            flag = "--movies movies.dat" if benchmark.name == "movielens_sequence" else "--meta meta_Beauty.json.gz"
            raise ValueError(f"HierarchicalHLLM requires {flag}.")
        try:
            from benchmarks.full_runs._sequence.hierarchical_hllm import HierarchicalHLLMConfig
        except ModuleNotFoundError as exc:
            if exc.name != "transformers":
                raise
            raise ValueError("HierarchicalHLLM requires the generative extra.") from exc
        budgets["HierarchicalHLLM"] = args.epochs or config.get("hierarchical_hllm_epochs", HierarchicalHLLMConfig.epochs)
        options["hierarchical_hllm"] = HierarchicalHLLMConfig(epochs=budgets["HierarchicalHLLM"], **settings)
    common = next(iter(budgets.values())) if len(set(budgets.values())) == 1 else None
    return RunOptions(options, common, benchmark.name + ("_hierarchical_hllm" if hierarchical else ""), require_new_output=hierarchical, distributed=models == ["HierarchicalHLLM"])
