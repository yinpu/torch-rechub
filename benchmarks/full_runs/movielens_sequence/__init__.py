"""Compare sequential and generative recommenders on MovieLens-1M."""

from benchmarks.full_runs._sequence.runner import SequenceBenchmarkConfig
from benchmarks.full_runs.movielens_sequence.data import hllm_texts, load_movies

BENCHMARK = SequenceBenchmarkConfig(
    name="movielens_sequence",
    load_events=load_movies,
    item_feature="movie_id",
    text_loader=hllm_texts,
    history=200,
    batch_size=64,
    embed_dim=32,
    dropout=0.2,
    epochs=10,
    tiger_eval_batch_size=64,
)

run = BENCHMARK.run
