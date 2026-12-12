"""MovieLens-1M text in catalog token order."""

from pathlib import Path

import pandas as pd

from benchmarks.full_runs._sequence.data import chronological_events


def load_movies(path):
    """Read ratings.dat or a saved MovieLens interactions.csv."""
    path = Path(path)
    columns = ["user_id", "movie_id", "timestamp"]
    if path.suffix == ".dat":
        data = pd.read_csv(path, sep="::", engine="python", names=["user_id", "movie_id", "rating", "timestamp"], usecols=columns)
    else:
        data = pd.read_csv(path, usecols=columns)
    return chronological_events(data, "movie_id")


def movie_texts(path, item_ids):
    """Match the title and genre formatting of the original MiniLM run."""
    metadata = {}
    with path.open(encoding="latin-1") as source:
        for line in source:
            movie, title, genres = line.rstrip("\r\n").split("::")
            metadata[int(movie)] = f"title: {title.strip()}genres: {genres.strip()}"
    missing = set(item_ids).difference(metadata)
    if missing:
        raise ValueError(f"Movie metadata is missing {len(missing)} IDs, including {min(missing)}.")
    return [metadata[movie] for movie in item_ids], 0
