"""Build and validate token-aligned catalog embeddings and semantic IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

TEXT_LENGTH = 256
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 2022
RQVAE_EPOCHS = 200
RQVAE_BATCH_SIZE = 512
RQVAE_LR = 1e-3
RQVAE_CODEBOOKS = (256, 256, 256)
RQVAE_E_DIM = 32
RQVAE_LAYERS = (512, 256, 128)
RQVAE_SK_EPSILONS = (0.0, 0.0, 0.003)


def sha256(path):
    """Hash inputs without copying a potentially large file into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_item_artifacts(directory, dataset, models):
    """Verify token order before looking up embeddings or semantic IDs."""
    if directory is None:
        raise ValueError("HLLM and TIGER require --item-artifacts with the item ID map and model inputs.")
    map_name = dataset.item_feature.removesuffix("_id") + "_map"
    paths = {map_name: directory / f"{dataset.item_feature}_map.json"}
    expected_map = {str(item): index for index, item in enumerate(dataset.item_ids, start=1)}
    if json.loads(paths[map_name].read_text(encoding="utf-8")) != expected_map:
        raise ValueError(f"Item artifacts must use ascending {dataset.item_feature} order, with row 0 reserved for padding.")
    item_embeddings = semantic_ids = None
    if "HLLM" in models:
        paths["embeddings"] = directory / "item_embeddings.pt"
        item_embeddings = torch.load(paths["embeddings"], map_location="cpu", weights_only=True)
        if not torch.is_tensor(item_embeddings) or item_embeddings.ndim != 2 or item_embeddings.shape[0] != dataset.n_items + 1:
            raise ValueError("Expected one finite embedding row per item and a reserved padding row.")
        if not torch.isfinite(item_embeddings).all() or item_embeddings[0].ne(0).any() or not item_embeddings[1:].ne(0).any(dim=1).all():
            raise ValueError("Item embeddings must be finite, with a zero padding row and a nonzero vector for every item.")
    if "TIGER" in models:
        paths["semantic_ids"] = directory / "semantic_ids.json"
        semantic_ids = json.loads(paths["semantic_ids"].read_text(encoding="utf-8"))
        if set(semantic_ids) != {str(index) for index in expected_map.values()}:
            raise ValueError("Semantic IDs must cover every benchmark item token.")
    fingerprints = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    return item_embeddings, semantic_ids, fingerprints


def _load_dense_projection(model_name, revision, device):
    """Load an optional SentenceTransformers 2_Dense linear layer if present."""
    local_dir = Path(model_name)
    state = None
    if local_dir.is_dir():
        for filename in ("2_Dense/model.safetensors", "2_Dense/pytorch_model.bin"):
            candidate = local_dir / filename
            if candidate.is_file():
                if candidate.suffix == ".safetensors":
                    from safetensors.torch import load_file

                    state = load_file(str(candidate))
                else:
                    state = torch.load(candidate, map_location="cpu", weights_only=True)
                break
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        for filename in ("2_Dense/model.safetensors", "2_Dense/pytorch_model.bin"):
            try:
                downloaded = hf_hub_download(model_name, filename, revision=revision)
            except (EntryNotFoundError, LocalEntryNotFoundError):
                continue
            if filename.endswith(".safetensors"):
                from safetensors.torch import load_file

                state = load_file(downloaded)
            else:
                state = torch.load(downloaded, map_location="cpu", weights_only=True)
            break
    if state is None:
        if model_name == "sentence-transformers/sentence-t5-base":
            raise FileNotFoundError("Sentence-T5 requires its 2_Dense projection. Download the complete checkpoint before building item artifacts.")
        return None, None
    weight = state["linear.weight"].to(device=device, dtype=torch.float32)
    bias = state["linear.bias"].to(device=device, dtype=torch.float32) if "linear.bias" in state else None
    return weight, bias


@torch.no_grad()
def encode_texts(texts, device, model_name=EMBEDDING_MODEL, batch_size=128, max_length=TEXT_LENGTH, revision=None):
    """Encode item texts with mean-pooled, L2-normalized transformer embeddings."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer, T5EncoderModel

    device = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    config = AutoConfig.from_pretrained(model_name, revision=revision)
    if getattr(config, "model_type", None) == "t5":
        encoder = T5EncoderModel.from_pretrained(model_name, revision=revision).to(device).eval()
    else:
        model = AutoModel.from_pretrained(model_name, revision=revision)
        encoder = (model.get_encoder() if getattr(config, "is_encoder_decoder", False) else model).to(device).eval()
    dense_weight, dense_bias = _load_dense_projection(model_name, revision, device)
    chunks = []
    for begin in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[begin:begin + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hidden = encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
        pooled = pooled.float()
        if dense_weight is not None:
            pooled = F.linear(pooled, dense_weight, dense_bias)
        chunks.append(F.normalize(pooled, dim=-1).cpu())
    catalog = torch.cat(chunks, dim=0)
    return torch.cat((torch.zeros((1, catalog.size(1)), dtype=catalog.dtype), catalog), dim=0)


def build_semantic_ids(
    item_embeddings,
    output_dir,
    device,
    *,
    seed=SEED,
    epochs=RQVAE_EPOCHS,
    batch_size=RQVAE_BATCH_SIZE,
    learning_rate=RQVAE_LR,
    num_emb_list=RQVAE_CODEBOOKS,
    e_dim=RQVAE_E_DIM,
    layers=RQVAE_LAYERS,
    sk_epsilons=RQVAE_SK_EPSILONS,
    eval_step=20,
    include_padding=False,
    input_scale=1.0,
    standardize=False,
    dedicated_generator=True,
):
    """Export unique IDs for rows 1..N, preserving the original training recipe."""
    from torch_rechub.models.generative.rqvae import RQVAEModel
    from torch_rechub.trainers.rqvae_trainer import Trainer

    torch.manual_seed(seed)
    np.random.seed(seed)
    # The MovieLens reference trained RQ-VAE on the full EmbDataset (including
    # the zero row) and removed PAD only after assigning collision suffixes.
    catalog = (item_embeddings if include_padding else item_embeddings[1:]).float()
    if standardize:
        catalog = (catalog - catalog.mean(dim=0, keepdim=True)) / catalog.std(dim=0, keepdim=True).clamp_min(1e-6)
    elif input_scale != 1.0:
        catalog = catalog * input_scale
    model = RQVAEModel(
        in_dim=item_embeddings.size(1),
        num_emb_list=list(num_emb_list),
        e_dim=e_dim,
        layers=list(layers),
        dropout_prob=0.0,
        bn=False,
        loss_type="mse",
        quant_loss_weight=1.0,
        beta=0.25,
        kmeans_init=True,
        kmeans_iters=100,
        sk_epsilons=list(sk_epsilons),
        sk_iters=50,
    )
    # Match the global DataLoader RNG stream used by run_rqvae_amazon_books.py
    # for the original MovieLens run. Beauty uses a dedicated generator.
    generator = torch.Generator().manual_seed(seed) if dedicated_generator else None
    train_loader = DataLoader(catalog, batch_size=batch_size, shuffle=True, generator=generator)
    rqvae_dir = Path(output_dir) / "rqvae"
    trainer = Trainer(
        model,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={
            "lr": learning_rate,
            "weight_decay": 0.0
        },
        n_epoch=epochs,
        device=str(device),
        model_path=str(rqvae_dir),
        eval_step=eval_step,
    )
    best_loss, best_collision_rate = trainer.fit(train_loader)
    if len(catalog) >= 16 and best_collision_rate >= 0.9:
        raise RuntimeError(f"RQ-VAE codebook collapsed (best_collision_rate={best_collision_rate:.4f}).")
    best_ckpt = rqvae_dir / "model_best_collision_rate.pth"
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.to(device).eval()
    eval_loader = DataLoader(catalog, batch_size=batch_size, shuffle=False)
    item_ids = [str(index) for index in range(0 if include_padding else 1, item_embeddings.size(0))]
    semantic_ids = model.generate_semantic_ids(catalog, eval_loader, device=str(device), item_ids=item_ids)
    semantic_ids.pop("0", None)
    return semantic_ids, {"best_loss": float(best_loss), "best_collision_rate": float(best_collision_rate)}


def build_artifacts(
    args,
    events,
    item_feature,
    text_loader,
    *,
    default_embedding_model=EMBEDDING_MODEL,
    revision=None,
    batch_size=128,
    sk_epsilons=RQVAE_SK_EPSILONS,
    eval_step=20,
    include_padding=False,
    scale_to_unit_rms=False,
    standardize=False,
    dedicated_generator=True,
):
    """Build aligned item vectors and optionally quantize them for TIGER."""
    if args.rqvae_epochs < 1:
        raise ValueError("--rqvae-epochs must be positive.")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    sid_path = output / "semantic_ids.json"
    if args.embeddings_only and sid_path.exists():
        raise ValueError("Use a separate output directory for --embeddings-only to avoid mixing vectors with existing semantic IDs.")
    _, items = pd.factorize(events[item_feature], sort=True)
    item_map = {str(item): index for index, item in enumerate(items, start=1)}
    texts, missing = text_loader(args.metadata, items)
    revision = revision if args.embedding_model == default_embedding_model else None
    embeddings = encode_texts(texts, args.device, args.embedding_model, batch_size=batch_size, revision=revision)
    if not args.embeddings_only:
        scale = 1.0 if standardize else (embeddings.size(1)**0.5 if scale_to_unit_rms else 1.0)
        semantic_ids, stats = build_semantic_ids(
            embeddings, output, args.device, seed=args.seed, epochs=args.rqvae_epochs,
            sk_epsilons=sk_epsilons, eval_step=eval_step, include_padding=include_padding, input_scale=scale, standardize=standardize, dedicated_generator=dedicated_generator,
        )
    map_path = output / f"{item_feature}_map.json"
    emb_path = output / "item_embeddings.pt"
    map_path.write_text(json.dumps(item_map, indent=2), encoding="utf-8")
    torch.save(embeddings, emb_path)
    protocol = {
        "data_sha256": sha256(args.data),
        "meta_sha256": sha256(args.metadata),
        "items": len(items),
        "missing_metadata_items": missing,
        "embedding_model": args.embedding_model,
        "embedding_revision": revision,
        "embedding_dim": embeddings.size(1),
        "embedding_tensor_sha256": hashlib.sha256(embeddings.contiguous().numpy().tobytes()).hexdigest(),
        "torch_threads": torch.get_num_threads(),
        "embedding_batch_size": batch_size,
        "files": {
            path.name: sha256(path) for path in (map_path, emb_path)
        },
    }
    if not args.embeddings_only:
        sid_path.write_text(json.dumps(semantic_ids), encoding="utf-8")
        protocol["files"][sid_path.name] = sha256(sid_path)
        protocol["rqvae"] = {
            "seed": args.seed,
            "epochs": args.rqvae_epochs,
            "batch_size": RQVAE_BATCH_SIZE,
            "learning_rate": RQVAE_LR,
            "eval_step": eval_step,
            "include_padding": include_padding,
            "dedicated_generator": dedicated_generator,
            "standardize": standardize,
            "input_scale": scale,
            "codebooks": list(RQVAE_CODEBOOKS),
            "e_dim": RQVAE_E_DIM,
            "layers": list(RQVAE_LAYERS),
            "sk_epsilons": list(sk_epsilons),
            **stats,
        }
    (output / "artifacts_protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    return protocol


def parse_args(description, metadata_flag, seed, *, embedding_model=EMBEDDING_MODEL, rqvae_epochs=RQVAE_EPOCHS):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="Raw interactions or saved interactions.csv.")
    parser.add_argument(metadata_flag, dest="metadata", type=Path, required=True, help="Item metadata file.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for --item-artifacts.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--embedding-model", default=embedding_model)
    parser.add_argument("--embeddings-only", action="store_true", help="Skip TIGER quantization when preparing item vectors for HLLM.")
    parser.add_argument("--rqvae-epochs", type=int, default=rqvae_epochs)
    parser.add_argument("--seed", type=int, default=seed)
    return parser.parse_args()
