"""Amazon Reviews 2014 interaction and product metadata readers."""

import ast
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.full_runs._sequence.data import chronological_events

ITEM_PROMPT = "Compress the following sentence into embedding: "


def _open_text(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def parse_record(line):
    """Parse one JSON line or SNAP Python-literal metadata line."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        record = ast.literal_eval(line)
    if not isinstance(record, dict):
        raise ValueError("Expected a mapping record per line.")
    return record


def load_beauty_interactions_df(path):
    """Load Amazon-Beauty interactions from SNAP JSON(.gz) or saved CSV."""
    path = Path(path)
    if path.suffix == ".csv":
        data = pd.read_csv(path, usecols=["user_id", "item_id", "timestamp"], dtype={"user_id": str, "item_id": str}, keep_default_na=False)
    else:
        rows = []
        with _open_text(path) as source:
            for line in source:
                text = line.strip()
                if not text:
                    continue
                record = parse_record(text)
                rows.append((str(record["reviewerID"]), str(record["asin"]), int(record["unixReviewTime"])))
        data = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"])
    return chronological_events(data, "item_id")


def load_beauty_metadata(path, target_asins=None):
    """Load item metadata records indexed by ASIN from SNAP meta_Beauty.json(.gz)."""
    wanted = None if target_asins is None else set(map(str, target_asins))
    metadata = {}
    with _open_text(path) as source:
        for line in source:
            text = line.strip()
            if not text:
                continue
            record = parse_record(text)
            asin = record.get("asin")
            if asin is None:
                continue
            asin = str(asin)
            if wanted is not None and asin not in wanted:
                continue
            metadata[asin] = record
    return metadata


def _clean_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        value = " ".join(_clean_text(part) for part in value)
    return re.sub(r"\s+", " ", str(value)).strip()


def _format_categories(categories):
    if not categories:
        return ""
    paths = []
    if isinstance(categories, list) and categories and all(isinstance(part, list) for part in categories):
        for path in categories:
            joined = " > ".join(_clean_text(part) for part in path if _clean_text(part))
            if joined and joined not in paths:
                paths.append(joined)
    elif isinstance(categories, list):
        joined = " > ".join(_clean_text(part) for part in categories if _clean_text(part))
        if joined:
            paths.append(joined)
    else:
        cleaned = _clean_text(categories)
        if cleaned:
            paths.append(cleaned)
    return ", ".join(paths)


def format_beauty_text(asin, record, prompt=ITEM_PROMPT):
    """Format an Amazon-Beauty item's metadata into a deterministic text prompt."""
    record = record or {}
    parts = []
    title = _clean_text(record.get("title"))
    if title:
        parts.append(f"title: {title}")
    brand = _clean_text(record.get("brand"))
    if brand:
        parts.append(f"brand: {brand}")
    categories = _format_categories(record.get("categories"))
    if categories:
        parts.append(f"categories: {categories}")
    price = record.get("price")
    if isinstance(price, (int, float)) and np.isfinite(price):
        parts.append(f"price: ${float(price):.2f}")
    elif isinstance(price, str) and price.strip():
        parts.append(f"price: {price.strip()}")
    description = _clean_text(record.get("description"))
    if description:
        parts.append(f"description: {description}")
    if not parts:
        parts.append(f"item_id: {asin}")
    return f"{prompt}" + "; ".join(parts)


def beauty_texts(path, item_ids):
    """Return texts in token order and the number of ASIN fallbacks."""
    metadata = load_beauty_metadata(path, target_asins=item_ids)
    texts = [format_beauty_text(str(asin), metadata.get(str(asin))) for asin in item_ids]
    return texts, len(item_ids) - len(metadata)
