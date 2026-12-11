"""Regression checks for MovieLens splits and full-catalog ranking."""

import pandas as pd
import pytest
import torch

from benchmarks.full_runs.movielens import _Interactions, _rank_catalog
from benchmarks.full_runs.movielens_sequence import _training_sequences


def test_saved_split_reconstructs_the_same_histories_and_targets(tmp_path):
    source = tmp_path / "ratings.dat"
    source.write_text("1::40::3::40\n1::30::1::30\n1::20::5::20\n1::10::4::10\n1::20::5::40\n2::50::5::3\n", encoding="utf-8")
    split = tmp_path / "interactions.csv"
    data = _Interactions(source, "cpu", split_path=split)
    restored = _Interactions(split, "cpu")

    assert pd.read_csv(split)["split"].tolist() == ["context", "train", "train", "validation", "test"]
    assert data.train.tolist() == [1, 2]
    assert data.valid.tolist() == [3]
    assert data.test.tolist() == [4]
    assert data.features(data.train)["hist_movie_id"][:, -2:].tolist() == [[0, 1], [1, 2]]
    assert data.features(torch.as_tensor(data.valid))["hist_movie_id"][0, -4:].tolist() == [0, 1, 2, 3]
    assert data.features(torch.as_tensor(data.test))["hist_movie_id"][0, -4:].tolist() == [1, 2, 3, 4]
    assert restored.item.tolist() == data.item.tolist()
    assert (restored.test_seen != data.test_seen).nnz == 0


def test_catalog_ranking_filters_all_seen_but_keeps_a_repeated_target(tmp_path):
    source = tmp_path / "ratings.dat"
    history = [10, 20] + [30] * 20 + [20]
    ratings = [f"1::{movie}::4::{index}\n" for index, movie in enumerate(history)]
    ratings.extend(["2::10::4::10\n", "2::20::4::20\n", "2::30::4::30\n", "2::40::4::40\n"])
    source.write_text("".join(ratings), encoding="utf-8")
    data = _Interactions(source, "cpu")
    features = data.features(torch.as_tensor(data.test[:1]))
    target = features["movie_id"]
    scores = torch.tensor([[0.9, 0.4, 0.8, 0.3]])

    ranks, aucs = _rank_catalog(scores, target, torch.arange(1, 5), data.test_seen[:1])

    assert 1 not in features["hist_movie_id"]
    assert ranks.tolist() == [1]
    assert aucs.tolist() == [1.0]


def test_user_sequence_supervises_only_the_truncated_training_window(tmp_path):
    source = tmp_path / "ratings.dat"
    ratings = [f"{user}::{movie}::4::{movie}\n" for user, length in [(1, 8), (2, 4)] for movie in range(1, length + 1)]
    source.write_text("".join(ratings), encoding="utf-8")
    split = tmp_path / "interactions.csv"
    data = _Interactions(source, "cpu", split_path=split, history=3, user_sequence=True)

    histories, labels = _training_sequences(data)

    assert histories.tolist() == [[3, 4, 5], [0, 0, 1]]
    assert labels.tolist() == [[4, 5, 6], [0, 0, 2]]
    assert labels[labels.ne(0)].tolist() == data.item[data.train].tolist()
    assert pd.read_csv(split).groupby("user_id")["split"].apply(list).tolist() == [
        ["context",
         "context",
         "context",
         "train",
         "train",
         "train",
         "validation",
         "test"],
        ["context",
         "train",
         "validation",
         "test"],
    ]


def test_tiger_beam_ranks_only_eligible_catalog_items(tmp_path):
    pytest.importorskip("transformers")
    from transformers import T5Config

    from benchmarks.full_runs.movielens_sequence.tiger import TigerTrial
    from torch_rechub.models.generative.tiger import TIGERModel

    source = tmp_path / "ratings.dat"
    source.write_text("1::1::4::1\n1::2::4::2\n1::3::4::3\n1::4::4::4\n", encoding="utf-8")
    dataset = _Interactions(source, "cpu")
    trial = TigerTrial(dataset, {"1": ["<a_0>", "<b_0>"], "2": ["<a_0>", "<b_1>"], "3": ["<a_1>", "<b_0>"], "4": ["<a_2>", "<b_0>"]}, tmp_path / "tokens")
    config = T5Config(vocab_size=len(trial.tokenizer), d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2, decoder_start_token_id=trial.pad)
    model = TIGERModel(config).eval()
    history = torch.tensor([[0, 1, 2], [0, 2, 3]])
    eligible = torch.tensor([[True, False, False, True], [False, True, True, False]])

    with torch.no_grad():
        predictions = trial._beam(model, history, eligible, user_indices=torch.tensor([0, 0]))
        for user, allowed in enumerate(eligible):
            candidates = torch.where(allowed)[0] + 1
            codes = trial.item_codes[candidates]
            labels = torch.cat((codes, codes.new_full((len(codes), 1), trial.eos)), dim=1)
            input_ids, mask = trial._tokenize_history(history[user:user + 1].expand(len(codes), -1), user_indices=torch.zeros(len(codes), dtype=torch.long))
            logits = model(input_ids=input_ids, attention_mask=mask, labels=labels, use_cache=False).logits
            scores = logits.log_softmax(dim=-1).gather(2, labels[:, :, None]).sum(dim=1).squeeze(1)
            assert predictions[user, :len(candidates)].tolist() == candidates[scores.argsort(descending=True)].tolist()
            assert not predictions[user, len(candidates):].any()


def test_tiger_tokenize_history_right_pads_and_prepends_user_token(tmp_path):
    pytest.importorskip("transformers")
    from benchmarks.full_runs.movielens_sequence.tiger import TigerTrial

    source = tmp_path / "ratings.dat"
    source.write_text("10::1::4::1\n10::2::4::2\n10::3::4::3\n10::4::4::4\n", encoding="utf-8")
    dataset = _Interactions(source, "cpu")
    sids = {"1": ["<a_0>", "<b_0>"], "2": ["<a_0>", "<b_1>"], "3": ["<a_1>", "<b_0>"], "4": ["<a_2>", "<b_0>"]}
    trial = TigerTrial(dataset, sids, tmp_path / "tokens", max_history=2, user_bucket_size=16)

    history = torch.tensor([[0, 0, 1], [1, 2, 3]])
    tokens, mask = trial._tokenize_history(history, user_indices=torch.tensor([0, 0]))
    user_tok = trial.user_tokens[0].item()
    # Row 0 has 1 item -> [user, a0, b0, eos, pad, pad]; row 1 truncated to last 2 items [2, 3] -> [user, code(2), code(3), eos]
    assert tokens.shape == (2, 1 + 2 * 2 + 1)
    assert tokens[0].tolist() == [user_tok, *trial.item_codes[1].tolist(), trial.eos, trial.pad, trial.pad]
    assert mask[0].tolist() == [True, True, True, True, False, False]
    assert tokens[1].tolist() == [user_tok, *trial.item_codes[2].tolist(), *trial.item_codes[3].tolist(), trial.eos]
    assert mask[1].tolist() == [True, True, True, True, True, True]


def test_movielens_sequence_resolve_cli_options(tmp_path):
    from types import SimpleNamespace

    from benchmarks.full_runs.movielens_sequence import resolve_cli_options

    movies = tmp_path / "movies.dat"
    movies.write_text("1::Toy Story (1995)::Animation\n", encoding="utf-8")
    base_args = SimpleNamespace(item_artifacts=None, movies=None, checkpoint=None, offload_optimizer=False, epochs=None)

    options, report_epochs, output_name, exist_ok, distributed_allowed = resolve_cli_options(["SASRec", "HSTU"], {"epochs": 10}, base_args, 10)
    assert options == {}
    assert report_epochs == 10
    assert output_name == "movielens_sequence"
    assert exist_ok is True
    assert distributed_allowed is False

    with pytest.raises(ValueError, match="require --models HLLM-1B"):
        resolve_cli_options(["SASRec"], {}, SimpleNamespace(item_artifacts=None, movies=movies, checkpoint=None, offload_optimizer=False, epochs=None), 10)

    with pytest.raises(ValueError, match="requires --movies"):
        resolve_cli_options(["HLLM-1B"], {}, base_args, 10)

    pytest.importorskip("transformers")
    hllm_args = SimpleNamespace(item_artifacts=None, movies=movies, checkpoint=None, offload_optimizer=True, epochs=None)
    options, report_epochs, output_name, exist_ok, distributed_allowed = resolve_cli_options(["HLLM-1B"], {"hllm_1b_epochs": 5}, hllm_args, 10)
    assert options["hllm_1b"].epochs == 5
    assert options["hllm_1b"].offload_optimizer is True
    assert report_epochs == 5
    assert output_name == "movielens_sequence_hllm_1b"
    assert exist_ok is False
    assert distributed_allowed is True


def test_full_cli_registers_dataset_specific_options_only_for_movielens_sequence():
    import argparse

    from benchmarks.full import _peek_dataset
    from benchmarks.full_runs.movielens_sequence import add_cli_arguments

    assert _peek_dataset(["movielens_sequence", "--models", "HLLM-1B", "--movies", "m.dat"]) == "movielens_sequence"
    assert _peek_dataset(["--device", "cpu", "criteo"]) == "criteo"
    assert _peek_dataset(["--help"]) is None

    parser = argparse.ArgumentParser()
    add_cli_arguments(parser)
    parsed = parser.parse_args(["--movies", "movies.dat", "--offload-optimizer"])
    assert parsed.movies.name == "movies.dat"
    assert parsed.offload_optimizer is True
