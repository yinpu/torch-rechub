"""MovieLens next-item retrieval with chronological holdouts and exact catalog ranking."""

import torch

from benchmarks.full_runs._sequence.data import Interactions
from benchmarks.full_runs._sequence.evaluation import rank_catalog, ranking_metrics
from benchmarks.full_runs.movielens_sequence.data import load_movies
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.matching import DSSM, MIND, NARM, SINE, STAMP, ComirecDR, ComirecSA, GRU4Rec, SASRec, YoutubeDNN
from torch_rechub.trainers import MatchTrainer

SEED = 2022
HISTORY = 20
BATCH_SIZE = 512
EMBED_DIM = 16


class _Interactions(Interactions):
    """Use all training targets and the original short retrieval window by default."""

    def __init__(self, path, device, split_path=None, history=HISTORY, user_sequence=False):
        super().__init__(load_movies(path), device, item_feature="movie_id", history=history, split_path=split_path if path != split_path else None, user_sequence=user_sequence)

    def batches(self, generator, right_pad=False):
        order = torch.randperm(len(self.train), generator=generator).to(self.train.device)
        for rows in self.train[order].split(BATCH_SIZE):
            features = self.features(rows, right_pad)
            yield features, features["movie_id"]


def _model(name, dataset):
    users = [SparseFeature("user_id", dataset.n_users + 1, EMBED_DIM)]
    items = [SparseFeature("movie_id", dataset.n_items + 1, EMBED_DIM, padding_idx=0)]
    history = SequenceFeature("hist_movie_id", dataset.n_items + 1, EMBED_DIM, pooling="mean" if name in ("YoutubeDNN", "DSSM") else "concat", shared_with=None if name == "SASRec" else "movie_id", padding_idx=0)
    if name == "SASRec":
        return SASRec([history], max_len=HISTORY, item_feature=items[0])
    if name == "NARM":
        return NARM(history, hidden_dim=32, emb_dropout_p=0.25, session_rep_dropout_p=0.5, item_feature=items[0])
    if name == "STAMP":
        # STAMP multiplies two projected vectors; tiny initial weights suppress both gradients.
        return STAMP(history, weight_std=0.05, emb_std=0.1, item_feature=items[0])
    if name == "SINE":
        return SINE([history.name], [items[0].name], [], dataset.n_items + 1, EMBED_DIM, hidden_dim=64, num_concept=10, num_intention=2, seq_max_len=HISTORY, temperature=0.1)
    if name == "DSSM":
        return DSSM(users + [history], items, user_params={"dims": [128, 64, EMBED_DIM]}, item_params={"dims": [64, EMBED_DIM]}, temperature=0.1)
    if name == "GRU4Rec":
        return GRU4Rec(users, [history], items, [], user_params={"dims": [128, 64, EMBED_DIM]}, temperature=0.1)
    if name == "YoutubeDNN":
        return YoutubeDNN(users + [history], items, [], user_params={"dims": [128, 64, EMBED_DIM]}, temperature=0.1)
    kwargs = dict(user_features=users, history_features=[history], item_features=items, neg_item_feature=[], temperature=0.1, interest_num=4)
    if name == "ComirecSA":
        return ComirecSA(**kwargs)
    return {"MIND": MIND, "ComirecDR": ComirecDR}[name](max_length=HISTORY, **kwargs)


@torch.no_grad()
def _evaluate(model, data, rows, seen, right_pad=False):
    device = data.item.device
    model.eval()
    movie_ids = torch.arange(1, data.n_items + 1, device=device)
    ranks, aucs = [], []
    # Fix MIND's routing noise during evaluation without advancing the training RNG.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(SEED)
        try:
            model.mode = "item"
            items = model({"movie_id": movie_ids})
            model.mode = "user"
            for begin in range(0, len(rows), BATCH_SIZE):
                end = begin + BATCH_SIZE
                features = data.features(torch.as_tensor(rows[begin:end], device=device), right_pad)
                target_ids = features.pop("movie_id")
                users = model(features).reshape(len(target_ids), -1, EMBED_DIM)
                scores = (users @ items.T).amax(dim=1)
                rank, auc = rank_catalog(scores, target_ids, movie_ids, seen[begin:end])
                ranks.append(rank)
                aucs.append(auc)
        finally:
            model.mode = None
    return ranking_metrics(ranks, aucs)


def run(data, output, models, device, epochs=None):
    dataset = _Interactions(data, device)
    print(f"MovieLens users={dataset.n_users:,}, movies={dataset.n_items:,}, training targets={len(dataset.train):,}")
    results = {}
    for name in models:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        model = _model(name, dataset)
        right_pad = name in ("NARM", "STAMP")
        trainer = MatchTrainer(model, mode=2, in_batch_neg=True, device=device, optimizer_params={"lr": 0.001, "weight_decay": 1e-6})
        directory = output / name
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "model.pth"
        best = -float("inf")
        for epoch in range(epochs or 10):
            loss = trainer.train_one_epoch(dataset.batches(generator, right_pad), log_interval=100)
            score = _evaluate(model, dataset, dataset.valid, dataset.valid_seen, right_pad)["NDCG@10"]
            print(f"{name} epoch {epoch + 1}: loss={loss:.6f}, validation NDCG@10={score:.6f}", flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        results[name] = _evaluate(model, dataset, dataset.test, dataset.test_seen, right_pad)
        print(f"{name} test: {results[name]}", flush=True)
    return results
