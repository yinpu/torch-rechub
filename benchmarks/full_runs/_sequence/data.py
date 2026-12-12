"""Aligned next-item targets, seen-item masks and chronological holdouts."""

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix


def chronological_events(data, item_feature):
    """Keep users with at least one next-item target before both holdouts."""
    data = data[data.groupby("user_id")[item_feature].transform("size") >= 4]
    if data.empty:
        raise ValueError("Need users with at least four events for training, validation and testing.")
    return data.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)


class Interactions:
    """Index sorted events once and gather history windows on demand."""

    def __init__(self, data, device, *, item_feature, history, split_path=None, user_sequence=True):
        self.item_feature = item_feature
        self.history_feature = "hist_" + item_feature
        columns = ["user_id", item_feature, "timestamp"]
        user, users = pd.factorize(data.user_id, sort=True)
        item, items = pd.factorize(data[item_feature], sort=True)
        self.n_users, self.n_items = len(users), len(items)
        self.user_ids = users.to_numpy()
        self.item_ids = items.to_numpy()
        sizes = np.bincount(user)
        end = sizes.cumsum()
        start = end - sizes
        rows = np.arange(len(data))
        self.valid = end - 2
        self.test = end - 1
        first_target = start + 1
        if user_sequence:
            first_target = np.maximum(first_target, self.valid - history)
        train_rows = rows[(rows >= first_target[user]) & (rows < self.valid[user])]
        self.train = torch.as_tensor(train_rows, device=device)
        if split_path is not None:
            split = np.full(len(data), "context", dtype="U10")
            split[train_rows] = "train"
            split[self.valid] = "validation"
            split[self.test] = "test"
            data[columns].assign(split=split).to_csv(split_path, index=False)
        self.user = torch.as_tensor(user, device=device)
        self.item = torch.as_tensor(item + 1, device=device)
        self.start = torch.as_tensor(start, device=device)
        self.history = history
        self.offsets = torch.arange(-history, 0, device=device)

        # Evaluation excludes the entire observed prefix, including events outside the encoder window.
        def seen_before(holdout):
            prefix = rows < holdout[user]
            return csr_matrix((np.ones(prefix.sum(), dtype=bool), (user[prefix], item[prefix])), shape=(self.n_users, self.n_items))

        self.valid_seen = seen_before(self.valid)
        self.test_seen = seen_before(self.test)

    def features(self, rows, right_pad=False):
        users = self.user[rows]
        if right_pad:
            # Packed GRUs and STAMP index the last event as length - 1.
            first = torch.maximum(rows - self.history, self.start[users])
            positions = first[:, None] + (self.offsets + self.history)
            history = self.item[positions.minimum(rows[:, None])].masked_fill(positions >= rows[:, None], 0)
        else:
            positions = rows[:, None] + self.offsets
            history = self.item[positions.clamp_min(0)].masked_fill(positions < self.start[users, None], 0)
        return {"user_id": users + 1, self.history_feature: history, self.item_feature: self.item[rows]}


def training_sequences(dataset):
    rows = torch.as_tensor(dataset.valid - 1, device=dataset.item.device)
    features = dataset.features(rows)
    histories = features[dataset.history_feature]
    targets = torch.cat((histories[:, 1:], features[dataset.item_feature][:, None]), dim=1)
    return histories, targets.masked_fill(histories.eq(0), 0)
