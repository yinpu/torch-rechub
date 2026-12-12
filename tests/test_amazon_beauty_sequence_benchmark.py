"""Regression checks for Amazon-Beauty splits, metadata parsing, artifacts, and CLI."""

import argparse
import gzip
import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import yaml

from benchmarks.full import _peek_dataset
from benchmarks.full_runs._sequence.artifacts import build_semantic_ids, read_item_artifacts
from benchmarks.full_runs._sequence.data import training_sequences
from benchmarks.full_runs.amazon_beauty_sequence import BENCHMARK, add_cli_arguments, resolve_cli_options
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


def test_beauty_item_tokens_left_pads_and_preserves_zero_padding_row(tmp_path):
    meta = tmp_path / "meta_Beauty.json"
    meta.write_text("{'asin': 'B01', 'title': 'One Two Three'}\n{'asin': 'B02', 'title': 'Four'}\n", encoding="utf-8")

    class _DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, texts, truncation=True, max_length=256):
            return {"input_ids": [[idx + 2 for idx, _ in enumerate(text.split()[:max_length])] for text in texts]}

    pytest.importorskip("transformers")
    from benchmarks.full_runs._sequence.hllm import item_tokens

    texts, missing = beauty_texts(meta, ["B01", "B02"])
    assert missing == 0
    input_ids, mask = item_tokens(texts, _DummyTokenizer())
    assert input_ids.shape[0] == 3
    assert mask.shape == input_ids.shape
    assert not mask[0].any()
    assert mask[1].any() and mask[2].any()
    assert mask[1, -1].item() is True and mask[2, -1].item() is True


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

    loaded_emb, loaded_sids, fingerprints = read_item_artifacts(artifacts, dataset, ["HLLM-Cached", "TIGER"])
    assert loaded_emb.shape == (5, 8)
    assert set(loaded_sids) == {"1", "2", "3", "4"}
    assert set(fingerprints) == {"item_map", "embeddings", "semantic_ids"}

    with pytest.raises(ValueError, match="require --item-artifacts"):
        read_item_artifacts(None, dataset, ["TIGER"])

    (artifacts / "item_id_map.json").write_text(json.dumps({"WRONG": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="ascending item_id"):
        read_item_artifacts(artifacts, dataset, ["TIGER"])


def test_amazon_beauty_sequence_cli_and_options(tmp_path):
    meta = tmp_path / "meta_Beauty.json.gz"
    meta.write_text("{'asin': 'B01', 'title': 'Cream'}\n", encoding="utf-8")
    base_args = SimpleNamespace(item_artifacts=None, meta=None, checkpoint=None, offload_optimizer=False, epochs=None)

    assert _peek_dataset(["amazon_beauty_sequence", "--models", "HLLM", "--meta", "meta.json.gz"]) == "amazon_beauty_sequence"
    parser = argparse.ArgumentParser()
    add_cli_arguments(parser)
    parsed = parser.parse_args(["--meta", "meta_Beauty.json.gz", "--offload-optimizer"])
    assert parsed.meta.name == "meta_Beauty.json.gz"
    assert parsed.offload_optimizer is True

    options, report_epochs, output_name, exist_ok, distributed_allowed = resolve_cli_options(["SASRec", "HSTU"], {"epochs": 50}, base_args, 50)
    assert options == {}
    assert report_epochs == 50
    assert output_name == "amazon_beauty_sequence"
    assert exist_ok is True
    assert distributed_allowed is False

    with pytest.raises(ValueError, match="require --models HLLM"):
        resolve_cli_options(["SASRec"], {}, SimpleNamespace(item_artifacts=None, meta=meta, checkpoint=None, offload_optimizer=False, epochs=None), 50)

    with pytest.raises(ValueError, match="requires --meta"):
        resolve_cli_options(["HLLM"], {}, base_args, 50)

    pytest.importorskip("transformers")
    hllm_args = SimpleNamespace(item_artifacts=None, meta=meta, checkpoint=None, offload_optimizer=True, epochs=None)
    options, report_epochs, output_name, exist_ok, distributed_allowed = resolve_cli_options(["HLLM"], {"hllm_epochs": 5}, hllm_args, 50)
    assert options["hllm"].epochs == 5
    assert options["hllm"].offload_optimizer is True
    assert report_epochs == 5
    assert output_name == "amazon_beauty_sequence_hllm"
    assert exist_ok is False
    assert distributed_allowed is True


def test_amazon_beauty_sequence_smoke_run_all_non_llm_models(tmp_path):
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
    results = cfg.run(source, out, ["SASRec", "HSTU", "HLLM-Cached", "TIGER"], "cpu", epochs=1, item_artifacts=artifacts)

    assert set(results) == {"SASRec", "HSTU", "HLLM-Cached", "TIGER"}
    for name in ("SASRec", "HSTU", "HLLM-Cached"):
        assert 0.0 <= results[name]["GAUC"] <= 1.0
        assert 0.0 <= results[name]["NDCG@10"] <= 1.0
    assert "GAUC" not in results["TIGER"]
    assert 0.0 <= results["TIGER"]["NDCG@10"] <= 1.0
    assert (out / "interactions.csv").is_file()
    assert (out / "protocol.yaml").is_file()
    protocol = yaml.safe_load((out / "protocol.yaml").read_text())
    assert protocol["precision_by_model"] == {name: "float32" for name in results}
