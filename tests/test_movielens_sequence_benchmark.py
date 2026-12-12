"""Regression checks for MovieLens splits and full-catalog ranking."""

import pandas as pd
import pytest
import torch

from benchmarks.full_runs._sequence.data import training_sequences
from benchmarks.full_runs._sequence.evaluation import rank_catalog
from benchmarks.full_runs.movielens import _Interactions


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

    ranks, aucs = rank_catalog(scores, target, torch.arange(1, 5), data.test_seen[:1])

    assert 1 not in features["hist_movie_id"]
    assert ranks.tolist() == [1]
    assert aucs.tolist() == [1.0]


def test_user_sequence_supervises_only_the_truncated_training_window(tmp_path):
    source = tmp_path / "ratings.dat"
    ratings = [f"{user}::{movie}::4::{movie}\n" for user, length in [(1, 8), (2, 4)] for movie in range(1, length + 1)]
    source.write_text("".join(ratings), encoding="utf-8")
    split = tmp_path / "interactions.csv"
    data = _Interactions(source, "cpu", split_path=split, history=3, user_sequence=True)

    histories, labels = training_sequences(data)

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

    from benchmarks.full_runs._sequence.tiger import TigerTrial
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
    from benchmarks.full_runs._sequence.tiger import TigerTrial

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

    with pytest.raises(ValueError, match="require --models HLLM"):
        resolve_cli_options(["SASRec"], {}, SimpleNamespace(item_artifacts=None, movies=movies, checkpoint=None, offload_optimizer=False, epochs=None), 10)

    with pytest.raises(ValueError, match="requires --movies"):
        resolve_cli_options(["HLLM"], {}, base_args, 10)

    pytest.importorskip("transformers")
    hllm_args = SimpleNamespace(item_artifacts=None, movies=movies, checkpoint=None, offload_optimizer=True, epochs=None)
    options, report_epochs, output_name, exist_ok, distributed_allowed = resolve_cli_options(["HLLM"], {"hllm_epochs": 5}, hllm_args, 10)
    assert options["hllm"].epochs == 5
    assert options["hllm"].offload_optimizer is True
    assert report_epochs == 5
    assert output_name == "movielens_sequence_hllm"
    assert exist_ok is False
    assert distributed_allowed is True


def test_full_cli_registers_dataset_specific_options_only_for_movielens_sequence():
    import argparse

    from benchmarks.full import _peek_dataset
    from benchmarks.full_runs.movielens_sequence import add_cli_arguments

    assert _peek_dataset(["movielens_sequence", "--models", "HLLM", "--movies", "m.dat"]) == "movielens_sequence"
    assert _peek_dataset(["--device", "cpu", "criteo"]) == "criteo"
    assert _peek_dataset(["--help"]) is None

    parser = argparse.ArgumentParser()
    add_cli_arguments(parser)
    parsed = parser.parse_args(["--movies", "movies.dat", "--offload-optimizer"])
    assert parsed.movies.name == "movies.dat"
    assert parsed.offload_optimizer is True


def test_movie_artifacts_follow_sorted_catalog_and_reference_recipe(tmp_path, monkeypatch):
    import json
    import sys

    import yaml

    from benchmarks.full_runs._sequence import artifacts
    from benchmarks.full_runs.movielens_sequence import BENCHMARK
    from benchmarks.full_runs.movielens_sequence.artifacts import main

    ratings = tmp_path / "ratings.dat"
    movies = tmp_path / "movies.dat"
    ratings.write_text("1::30::5::1\n1::10::4::2\n1::20::5::3\n1::40::4::4\n2::50::1::1\n")
    movies.write_text("20::Two::B\n10::Un été::A\n40::Four::D\n30::Three::C\n", encoding="latin-1")
    vectors = torch.cat((torch.zeros(1, 4), torch.eye(4)))

    def encode(texts, device, model_name, batch_size, revision):
        assert texts == ["title: Un étégenres: A", "title: Twogenres: B", "title: Threegenres: C", "title: Fourgenres: D"]
        assert batch_size == 64 and revision == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        return vectors

    def quantize(embeddings, output, device, **kwargs):
        assert kwargs["seed"] == 42 and kwargs["eval_step"] == 10
        assert kwargs["include_padding"] and kwargs["input_scale"] == 2
        assert kwargs["sk_epsilons"] == (0.003,) * 3
        return {str(i): [f"<a_{i}>"] for i in range(1, 5)}, {}

    monkeypatch.setattr(artifacts, "encode_texts", encode)
    monkeypatch.setattr(artifacts, "build_semantic_ids", quantize)
    monkeypatch.setattr(sys, "argv", ["artifacts", "--data", str(ratings), "--movies", str(movies), "--output", str(tmp_path), "--device", "cpu"])
    main()
    dataset = BENCHMARK.dataset(ratings, "cpu")
    loaded, codes, files = artifacts.read_item_artifacts(tmp_path, dataset, ["HLLM-Cached", "TIGER"])
    torch.testing.assert_close(loaded, vectors)
    assert json.loads((tmp_path / "movie_id_map.json").read_text()) == {"10": 1, "20": 2, "30": 3, "40": 4}
    assert set(codes) == {"1", "2", "3", "4"}
    protocol = yaml.safe_load((tmp_path / "artifacts_protocol.yaml").read_text())
    assert protocol["files"]["semantic_ids.json"] == files["semantic_ids"]["sha256"]
    movies.write_text("10::Only::A\n")
    with pytest.raises(ValueError, match="missing 3 IDs"):
        main()


@pytest.mark.parametrize("dataset", ["movielens_sequence", "amazon_beauty_sequence"])
def test_hierarchical_sequence_cli_with_local_llama(tmp_path, dataset):
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    import yaml
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaModel, PreTrainedTokenizerFast

    from benchmarks.full import main

    checkpoint = tmp_path / "llama"
    model = LlamaModel(LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2))
    model.save_pretrained(checkpoint)
    backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, **{str(i): i + 1 for i in range(1, 7)}}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>").save_pretrained(checkpoint)
    events = [(user, (user + step) % 6 + 1, step) for user in (1, 2) for step in range(5)]
    metadata = tmp_path / "metadata"
    if dataset == "movielens_sequence":
        data = tmp_path / "ratings.dat"
        data.write_text("".join(f"{user}::{item}::5::{step}\n" for user, item, step in events))
        metadata.write_text("".join(f"{i}::Film {i}::Drama\n" for i in range(1, 7)))
        flag = "--movies"
    else:
        data = tmp_path / "interactions.csv"
        data.write_text("user_id,item_id,timestamp\n" + "".join(f"U{user},B{item},{step}\n" for user, item, step in events))
        metadata.write_text("".join(f'{{"asin":"B{i}","title":"Item {i}"}}\n' for i in range(1, 7)))
        flag = "--meta"
    output = tmp_path / "results"
    main([dataset, "--models", "HLLM", "--data", str(data), flag, str(metadata), "--checkpoint", str(checkpoint), "--epochs", "1", "--output", str(output), "--device", "cpu"])
    protocol = yaml.safe_load((output / "protocol.yaml").read_text())
    assert protocol["precision_by_model"] == {"HLLM": "float32"}
    assert protocol["models"]["HLLM"][0]["best_epoch"] == 1
    trial = yaml.safe_load((output / "HLLM/2022/protocol.yaml").read_text())
    assert trial["missing_metadata_items"] == 0
    assert trial["train_targets"] == 4
    assert trial["test"] == yaml.safe_load((output / "suite.yaml").read_text())["metrics"]["HLLM"]
