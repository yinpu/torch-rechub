"""Build the MiniLM and RQ-VAE catalog for Amazon-Beauty."""

from benchmarks.full_runs._sequence.artifacts import build_artifacts, parse_args
from benchmarks.full_runs.amazon_beauty_sequence.data import beauty_texts, load_beauty_interactions_df


def main():
    args = parse_args(__doc__, "--meta", seed=2022)
    build_artifacts(args, load_beauty_interactions_df(args.data), "item_id", beauty_texts)


if __name__ == "__main__":
    main()
