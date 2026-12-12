"""Compare sequential and generative recommenders on Amazon-Beauty."""

from benchmarks.full_runs._sequence.runner import SequenceBenchmarkConfig
from benchmarks.full_runs.amazon_beauty_sequence.data import beauty_texts, load_beauty_interactions_df

BENCHMARK = SequenceBenchmarkConfig(
    name="amazon_beauty_sequence",
    load_events=load_beauty_interactions_df,
    item_feature="item_id",
    text_loader=beauty_texts,
    history=50,
    batch_size=128,
    embed_dim=64,
    dropout=0.5,
    epochs=50,
    tiger_eval_batch_size=256,
    tiger_epochs=100,
    tiger_eval_interval=10,
)

run = BENCHMARK.run
