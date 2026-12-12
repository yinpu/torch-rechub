"""Build the Sentence-T5 and RQ-VAE catalog for Amazon-Beauty."""

from benchmarks.full_runs._sequence.artifacts import build_artifacts, parse_args
from benchmarks.full_runs.amazon_beauty_sequence.data import beauty_texts, load_beauty_interactions_df

BEAUTY_EMBEDDING_MODEL = "sentence-transformers/sentence-t5-base"
BEAUTY_EMBEDDING_REVISION = "fc5d4628481afbbaaacd7af6bb07cf9d3865f781"
BEAUTY_RQVAE_EPOCHS = 1000


def main():
    args = parse_args(
        __doc__,
        "--meta",
        seed=2022,
        embedding_model=BEAUTY_EMBEDDING_MODEL,
        rqvae_epochs=BEAUTY_RQVAE_EPOCHS,
    )
    build_artifacts(
        args,
        load_beauty_interactions_df(args.data),
        "item_id",
        beauty_texts,
        default_embedding_model=BEAUTY_EMBEDDING_MODEL,
        revision=BEAUTY_EMBEDDING_REVISION,
        eval_step=50,
        standardize=True,
    )


if __name__ == "__main__":
    main()
