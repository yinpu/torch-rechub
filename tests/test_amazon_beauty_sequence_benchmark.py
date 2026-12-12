"""Regression checks for Amazon-Beauty splits, metadata parsing, artifacts, and CLI."""

import gzip
import json
from dataclasses import replace

import pandas as pd
import pytest
import torch

yaml = pytest.importorskip("yaml")

from benchmarks.full import main
from benchmarks.full_runs._sequence.artifacts import build_semantic_ids, read_item_artifacts
from benchmarks.full_runs._sequence.data import training_sequences
from benchmarks.full_runs.amazon_beauty_sequence import BENCHMARK
from benchmarks.full_runs.amazon_beauty_sequence.data import beauty_texts, format_beauty_text, load_beauty_metadata


def _write_reviews_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for reviewer, asin, ts in rows:
            handle.write(json.dumps({"reviewerID": reviewer, "asin": asin, "unixReviewTime": ts, "overall": 5.0}) + "\n")


def test_beauty_interactions_loads_gz_and_roundtrips_saved_split(tmp_path):
    source = tmp_path / "reviews_Beauty_5.json.gz"
    _write_reviews_gz(
        source,
        [
            ("U1", "B04", 40),
            ("U1", "B03", 30),
            ("U1", "B02", 20),
            ("U1", "B01", 10),
            ("U1", "B02", 40),
            ("U2", "B05", 3),  # Fewer than 4 events -> dropped
        ],
    )
    split = tmp_path / "interactions.csv"
    cfg = replace(BENCHMARK, history=3)
    data = cfg.dataset(source, "cpu", split)
    restored = cfg.dataset(split, "cpu")

    assert data.user_ids.tolist() == ["U1"]
    assert data.item_ids.tolist() == ["B01", "B02", "B03", "B04"]
    assert pd.read_csv(split)["split"].tolist() == ["context", "train", "train", "validation", "test"]
    assert data.train.tolist() == [1, 2]
    assert data.valid.tolist() == [3]
    assert data.test.tolist() == [4]
    histories, labels = training_sequences(data)
    assert histories.tolist() == [[0, 1, 2]]
    assert labels.tolist() == [[0, 2, 3]]
    assert restored.item.tolist() == data.item.tolist()
    assert (restored.test_seen != data.test_seen).nnz == 0


def test_beauty_metadata_parses_python_literals_and_json_with_fallback(tmp_path):
    meta = tmp_path / "meta_Beauty.json.gz"
    with gzip.open(meta, "wt", encoding="utf-8") as handle:
        # SNAP 2014 style Python dict literal (single quotes)
        handle.write("{'asin': 'B01', 'title': 'Glow Serum', 'brand': 'Acme', 'categories': [['Beauty', 'Skin Care']], 'price': 19.5, 'description': 'Hydrating\\nserum.'}\n")
        # Strict JSON with missing optional fields
        handle.write(json.dumps({"asin": "B02", "title": "Lip Balm"}) + "\n")
        # Empty metadata item
        handle.write("{'asin': 'B03'}\n")

    records = load_beauty_metadata(meta, target_asins=["B01", "B02", "B03", "B04"])
    assert set(records) == {"B01", "B02", "B03"}

    text_1 = format_beauty_text("B01", records["B01"])
    assert "title: Glow Serum" in text_1
    assert "brand: Acme" in text_1
    assert "categories: Beauty > Skin Care" in text_1
    assert "price: $19.50" in text_1
    assert "description: Hydrating serum." in text_1

    assert format_beauty_text("B02", records["B02"]).endswith("title: Lip Balm")
    assert format_beauty_text("B03", records["B03"]).endswith("item_id: B03")
    assert format_beauty_text("B04", records.get("B04")).endswith("item_id: B04")


def test_beauty_read_item_artifacts_validates_alignment(tmp_path):
    source = tmp_path / "reviews_Beauty_5.json.gz"
    _write_reviews_gz(source, [("U1", f"B0{i}", i) for i in range(1, 5)])
    dataset = BENCHMARK.dataset(source, "cpu")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "item_id_map.json").write_text(json.dumps({f"B0{i}": i for i in range(1, 5)}), encoding="utf-8")
    embeddings = torch.cat((torch.zeros(1, 8), torch.ones(4, 8)), dim=0)
    torch.save(embeddings, artifacts / "item_embeddings.pt")
    semantic_ids = {str(i): [f"<a_{i}>", "<b_0>", "<c_0>", "<d_0>"] for i in range(1, 5)}
    (artifacts / "semantic_ids.json").write_text(json.dumps(semantic_ids), encoding="utf-8")

    loaded_emb, loaded_sids, fingerprints = read_item_artifacts(artifacts, dataset, ["HLLM", "TIGER"])
    assert loaded_emb.shape == (5, 8)
    assert set(loaded_sids) == {"1", "2", "3", "4"}
    assert set(fingerprints) == {"item_map", "embeddings", "semantic_ids"}

    with pytest.raises(ValueError, match="require --item-artifacts"):
        read_item_artifacts(None, dataset, ["TIGER"])

    (artifacts / "item_id_map.json").write_text(json.dumps({"WRONG": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="ascending item_id"):
        read_item_artifacts(artifacts, dataset, ["TIGER"])


def test_amazon_beauty_sequence_smoke_run_with_tiger(tmp_path):
    pytest.importorskip("transformers")

    source = tmp_path / "reviews_Beauty_5.json.gz"
    rows = []
    for u in range(1, 9):
        for step in range(1, 7):
            rows.append((f"U{u:02d}", f"B{(u + step) % 8 + 1:02d}", step * 10))
    _write_reviews_gz(source, rows)

    dataset = BENCHMARK.dataset(source, "cpu")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "item_id_map.json").write_text(json.dumps({str(asin): idx for idx, asin in enumerate(dataset.item_ids, start=1)}), encoding="utf-8")
    torch.manual_seed(0)
    emb = torch.cat((torch.zeros(1, 16), torch.nn.functional.normalize(torch.randn(dataset.n_items, 16), dim=-1)), dim=0)
    torch.save(emb, artifacts / "item_embeddings.pt")
    sids, _ = build_semantic_ids(emb, artifacts, "cpu", seed=0, epochs=2, batch_size=4, num_emb_list=(4, 4), e_dim=4, layers=(8, 4), sk_epsilons=(0.0, 0.0))
    (artifacts / "semantic_ids.json").write_text(json.dumps(sids), encoding="utf-8")

    cfg = replace(BENCHMARK, seeds=(2022,), embed_dim=8, layers=1, batch_size=4)
    out = tmp_path / "out"
    out.mkdir()
    results = cfg.run(source, out, ["SASRec", "HSTU", "HLLM", "TIGER"], "cpu", epochs=1, item_artifacts=artifacts)

    assert set(results) == {"SASRec", "HSTU", "HLLM", "TIGER"}
    for name in ("SASRec", "HSTU", "HLLM"):
        assert 0.0 <= results[name]["GAUC"] <= 1.0
        assert 0.0 <= results[name]["NDCG@10"] <= 1.0
    assert "GAUC" not in results["TIGER"]
    assert 0.0 <= results["TIGER"]["NDCG@10"] <= 1.0
    assert (out / "interactions.csv").is_file()
    assert (out / "protocol.yaml").is_file()
    protocol = yaml.safe_load((out / "protocol.yaml").read_text())
    assert protocol["precision_by_model"] == {name: "float32" for name in results}
    assert protocol["hllm_item_embeddings"] == "frozen"
    state = torch.load(out / "HLLM/2022/model.pth", map_location="cpu", weights_only=True)
    torch.testing.assert_close(state["item_embeddings"], emb)


def test_amazon_beauty_tiger_epochs_and_eval_interval(tmp_path):
    pytest.importorskip("transformers")

    source = tmp_path / "reviews_Beauty_5.json.gz"
    rows = [(f"U{u:02d}", f"B{(u + step) % 8 + 1:02d}", step * 10) for u in range(1, 9) for step in range(1, 7)]
    _write_reviews_gz(source, rows)
    dataset = BENCHMARK.dataset(source, "cpu")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "item_id_map.json").write_text(json.dumps({str(asin): idx for idx, asin in enumerate(dataset.item_ids, start=1)}), encoding="utf-8")
    torch.manual_seed(0)
    emb = torch.cat((torch.zeros(1, 16), torch.nn.functional.normalize(torch.randn(dataset.n_items, 16), dim=-1)), dim=0)
    sids, _ = build_semantic_ids(emb, artifacts, "cpu", seed=0, epochs=2, batch_size=4, num_emb_list=(4, 4), e_dim=4, layers=(8, 4), sk_epsilons=(0.0, 0.0), standardize=True)
    (artifacts / "semantic_ids.json").write_text(json.dumps(sids), encoding="utf-8")

    cfg = replace(BENCHMARK, seeds=(2022,), tiger_eval_interval=2, tiger_eval_batch_size=4)
    out = tmp_path / "out_tiger"
    out.mkdir()
    cfg.run(source, out, ["TIGER"], "cpu", epochs=50, tiger_epochs=3, item_artifacts=artifacts)
    protocol = yaml.safe_load((out / "protocol.yaml").read_text())
    history = protocol["models"]["TIGER"][0]["history"]
    assert "validation_ndcg_at_10" not in history[0]
    assert "validation_ndcg_at_10" in history[1]
    assert "validation_ndcg_at_10" in history[2]
    assert protocol["epochs_by_model"] == {"TIGER": 3}
    assert protocol["epochs_per_seed"] == 3
    assert protocol["tiger"]["eval_interval"] == 2
    assert protocol["tiger"]["epochs_per_seed"] == 3


def test_load_dense_projection_from_local_directory(tmp_path):
    from benchmarks.full_runs._sequence.artifacts import _load_dense_projection

    dense_dir = tmp_path / "2_Dense"
    dense_dir.mkdir()
    weight = torch.eye(4) * 2.0
    torch.save({"linear.weight": weight}, dense_dir / "pytorch_model.bin")

    loaded_w, loaded_b = _load_dense_projection(str(tmp_path), None, torch.device("cpu"))
    assert torch.allclose(loaded_w, weight)
    assert loaded_b is None

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    assert _load_dense_projection(str(plain_dir), None, torch.device("cpu")) == (None, None)


@pytest.mark.parametrize("models, override, expected", [(["TIGER"], None, 100), (["HSTU", "TIGER"], None, None), (["HSTU", "TIGER"], 3, 3)])
def test_beauty_cli_budgets(tmp_path, monkeypatch, models, override, expected):
    from benchmarks.full_runs import amazon_beauty_sequence

    def run(data, output, selected, device, epochs, **options):
        assert selected == models
        assert epochs == (override or 50)
        assert options["tiger_epochs"] == (override or 100)
        return {}

    monkeypatch.setattr(amazon_beauty_sequence, "run", run)
    args = ["amazon_beauty_sequence", "--models", *models, "--data", str(tmp_path), "--item-artifacts", str(tmp_path), "--output", str(tmp_path)]
    if override:
        args.extend(["--epochs", str(override)])
    main(args)
    assert yaml.safe_load((tmp_path / "suite.yaml").read_text())["run"].get("epochs") == expected


def test_sentence_t5_requires_dense_projection(monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    from benchmarks.full_runs._sequence.artifacts import _load_dense_projection

    def missing(*args, **kwargs):
        raise LocalEntryNotFoundError("Projection not cached")

    monkeypatch.setattr(hub, "hf_hub_download", missing)
    with pytest.raises(FileNotFoundError, match="2_Dense"):
        _load_dense_projection("sentence-transformers/sentence-t5-base", None, "cpu")


def test_beauty_item_tokens_left_pads_and_preserves_zero_padding_row(tmp_path):
    meta = tmp_path / "meta_Beauty.json"
    meta.write_text("{'asin': 'B01', 'title': 'One Two Three'}\n{'asin': 'B02', 'title': 'Four'}\n", encoding="utf-8")

    class _DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, texts, truncation=True, max_length=256):
            return {"input_ids": [[idx + 2 for idx, _ in enumerate(text.split()[:max_length])] for text in texts]}

    pytest.importorskip("transformers")
    from benchmarks.full_runs._sequence.hierarchical_hllm import item_tokens

    texts, missing = beauty_texts(meta, ["B01", "B02"])
    assert missing == 0
    input_ids, mask = item_tokens(texts, _DummyTokenizer())
    assert input_ids.shape[0] == 3
    assert mask.shape == input_ids.shape
    assert not mask[0].any()
    assert mask[1].any() and mask[2].any()
    assert mask[1, -1].item() is True and mask[2, -1].item() is True
