"""Regression checks for MovieLens splits and full-catalog ranking."""

import json
from dataclasses import replace

import pandas as pd
import pytest
import torch

yaml = pytest.importorskip("yaml")

from benchmarks.full_runs._sequence.data import training_sequences
from benchmarks.full_runs._sequence.evaluation import rank_catalog
from benchmarks.full_runs.movielens import _Interactions
from benchmarks.full_runs.movielens_sequence import BENCHMARK


def test_saved_split_reconstructs_the_same_histories_and_targets(tmp_path):
    source = tmp_path / "ratings.dat"
    source.write_text("1::40::3::40\n1::30::1::30\n1::20::5::20\n1::10::4::10\n1::20::5::40\n2::50::5::3\n", encoding="utf-8")
    split = tmp_path / "interactions.csv"
    data = BENCHMARK.dataset(source, "cpu", split)
    restored = BENCHMARK.dataset(split, "cpu")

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
    data = replace(BENCHMARK, history=3).dataset(source, "cpu", split)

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
    with pytest.raises(ValueError, match="beam_width"):
        TigerTrial(dataset, {}, tmp_path / "tokens", beam_width=3)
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


def test_full_cli_scopes_sequence_options():
    from benchmarks.full import _parse_args
    _, args = _parse_args(["--device", "cpu", "movielens_sequence", "--item-artifacts", "films"])
    assert args.device == "cpu"
    assert args.item_artifacts.name == "films"
    with pytest.raises(SystemExit):
        _parse_args(["movielens", "--item-artifacts", "films"])


def test_movie_artifacts_follow_sorted_catalog_and_reference_recipe(tmp_path, monkeypatch):
    import sys

    from benchmarks.full_runs._sequence import artifacts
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
    args = ["artifacts", "--data", str(ratings), "--movies", str(movies), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(tmp_path)])
    main()
    dataset = BENCHMARK.dataset(ratings, "cpu")
    loaded, codes, files = artifacts.read_item_artifacts(tmp_path, dataset, ["HLLM", "TIGER"])
    torch.testing.assert_close(loaded, vectors)
    assert json.loads((tmp_path / "movie_id_map.json").read_text()) == {"10": 1, "20": 2, "30": 3, "40": 4}
    assert set(codes) == {"1", "2", "3", "4"}
    protocol = yaml.safe_load((tmp_path / "artifacts_protocol.yaml").read_text())
    assert protocol["files"]["semantic_ids.json"] == files["semantic_ids"]["sha256"]
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--embeddings-only"])
    with pytest.raises(ValueError, match="separate output directory"):
        main()
    vectors_dir = tmp_path / "vectors"
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(vectors_dir), "--embeddings-only"])
    monkeypatch.setattr(artifacts, "build_semantic_ids", lambda *args, **kwargs: pytest.fail("HLLM needs no quantization"))
    main()
    loaded, codes, files = artifacts.read_item_artifacts(vectors_dir, dataset, ["HLLM"])
    torch.testing.assert_close(loaded, vectors)
    assert codes is None and not (vectors_dir / "semantic_ids.json").exists()
    assert "rqvae" not in yaml.safe_load((vectors_dir / "artifacts_protocol.yaml").read_text())
    movies.write_text("10::Only::A\n")
    with pytest.raises(ValueError, match="missing 3 IDs"):
        main()


@pytest.mark.parametrize("dataset,with_embeddings", [("movielens_sequence", False), ("amazon_beauty_sequence", False), ("movielens_sequence", True)])
def test_hierarchical_sequence_cli_with_local_llama(tmp_path, dataset, with_embeddings):
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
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
    models = ["HierarchicalHLLM"]
    args = [dataset, "--data", str(data), flag, str(metadata), "--checkpoint", str(checkpoint), "--output", str(output), "--device", "cpu"]
    args.extend(["--micro-batch-size", "1", "--item-batch-size", "2", "--negatives", "4", "--epochs", "1"])
    if with_embeddings:
        models.append("HLLM")
        (tmp_path / "movie_id_map.json").write_text(json.dumps({str(i): i for i in range(1, 7)}))
        torch.save(torch.cat([torch.zeros(1, 8), torch.randn(6, 8)]), tmp_path / "item_embeddings.pt")
        args.extend(["--item-artifacts", str(tmp_path)])
    main([*args, "--models", *models])
    protocol = yaml.safe_load((output / "protocol.yaml").read_text())
    assert protocol["precision_by_model"] == dict.fromkeys(models, "float32")
    assert protocol["epochs_by_model"] == dict.fromkeys(models, 1)
    if with_embeddings:
        assert [trial["seed"] for trial in protocol["models"]["HLLM"]] == [2022, 2023, 2024]
        assert len(protocol["models"]["HierarchicalHLLM"]) == 1
    assert protocol["models"]["HierarchicalHLLM"][0]["best_epoch"] == 1
    trial = yaml.safe_load((output / "HierarchicalHLLM/2022/protocol.yaml").read_text())
    assert trial["model"] == "HierarchicalHLLM"
    assert trial["micro_batch_size"] == 1 and trial["item_batch_size"] == 2 and trial["negatives"] == 4
    assert trial["missing_metadata_items"] == 0
    assert trial["train_targets"] == 4
    assert trial["test"] == yaml.safe_load((output / "suite.yaml").read_text())["metrics"]["HierarchicalHLLM"]


@pytest.mark.parametrize("dataset,flag", [("movielens_sequence", "--movies"), ("amazon_beauty_sequence", "--meta")])
def test_hllm_options_are_scoped_to_model_and_dataset(tmp_path, dataset, flag, capsys):
    from benchmarks.full import main

    args = [dataset, "--data", str(tmp_path), "--device", "cpu"]
    with pytest.raises(SystemExit):
        main(args + ["--models", "HierarchicalHLLM"])
    assert flag in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--models", "HLLM"])
    assert "--item-artifacts" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--models", "HLLM", "--item-artifacts", str(tmp_path), flag, "metadata"])
    assert "--models HierarchicalHLLM" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--models", "HSTU", flag, "metadata"])
    with pytest.raises(SystemExit):
        main(args + ["--models", "HSTU", "--micro-batch-size", "2"])
