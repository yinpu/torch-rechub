"""Build the MiniLM and RQ-VAE catalog for MovieLens-1M."""

from benchmarks.full_runs._sequence.artifacts import build_artifacts, parse_args
from benchmarks.full_runs.movielens_sequence.data import load_movies, movie_texts


def main():
    args = parse_args(__doc__, "--movies", seed=42)
    build_artifacts(
        args,
        load_movies(args.data),
        "movie_id",
        movie_texts,
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        batch_size=64,
        sk_epsilons=(0.003,
                     0.003,
                     0.003),
        eval_step=10,
        include_padding=True,
        scale_to_unit_rms=True,
        dedicated_generator=False,
    )


if __name__ == "__main__":
    main()
