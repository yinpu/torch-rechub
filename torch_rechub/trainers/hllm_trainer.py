"""Train an end-to-end hierarchical HLLM with shared negatives and bounded activation memory."""

from pathlib import Path

import torch
import torch.distributed as dist


def _make_adamw(parameters, learning_rate, weight_decay):
    """Build AdamW, preferring fused kernels when supported on the parameter device."""
    try:
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay, fused=True)
    except (RuntimeError, ValueError):
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)


class _CPUAdamW:
    """Run PyTorch AdamW on FP32 CPU master weights with a file-backed second moment."""

    def __init__(self, parameters, directory, learning_rate, weight_decay, rank=0):
        self.parameters = parameters
        self.masters = [parameter.detach().to("cpu", dtype=torch.float32, copy=True).requires_grad_() for parameter in parameters]
        self.optimizer = _make_adamw(self.masters, learning_rate, weight_decay)
        count = sum(parameter.numel() for parameter in self.masters)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.state_path = directory / f"exp_avg_sq.rank{rank}"
        self.state_path.touch(exist_ok=False)
        second_moment = torch.from_file(str(self.state_path), shared=True, size=count, dtype=torch.float32)
        offset = 0
        for master in self.masters:
            end = offset + master.numel()
            self.optimizer.state[master] = {
                "step": torch.zeros(()),
                "exp_avg": torch.zeros_like(master),
                "exp_avg_sq": second_moment[offset:end].view_as(master),
            }
            offset = end

    def close(self):
        """Release mapped optimizer state and remove the temporary backing file."""
        if self.optimizer is not None:
            self.optimizer.state.clear()
            self.optimizer = None
        if self.state_path is not None:
            self.state_path.unlink(missing_ok=True)
            self.state_path = None

    @torch.no_grad()
    def step(self):
        group = self.optimizer.param_groups[0]
        try:
            for parameter, master in zip(self.parameters, self.masters):
                if parameter.grad is None:
                    continue
                master.grad = parameter.grad.to("cpu", dtype=torch.float32)
                group["params"] = [master]
                self.optimizer.step()
                parameter.copy_(master)
                parameter.grad = None
                master.grad = None
        finally:
            group["params"] = self.masters


class HLLMTrainer:
    """Step-level training engine for end-to-end hierarchical `HLLMModel`.

    Unlike high-level epoch trainers (`SeqTrainer`, `CTRTrainer`, `MatchTrainer`,
    `MTLTrainer`), `HLLMTrainer` focuses on bounded-memory gradient accumulation
    and optimization for dual-LLM fine-tuning. It exposes `backward`, `step`,
    `train_step`, and `item_vectors` so callers can control custom learning-rate
    schedules, checkpointing, and full-catalog evaluation loops.

    Applies one optimizer update per global batch of next-item targets while
    bounding activation memory by micro-batching user sequences and re-encoding
    unique items in chunks during the backward pass. Re-encoding replays
    the PyTorch CPU and local CUDA random states to preserve dropout masks. Supports context
    manager usage (`with HLLMTrainer(...) as trainer:`) to release file-backed
    CPU offload state automatically.

    Parameters
    ----------
    model : HLLMModel
        End-to-end hierarchical `HLLMModel` initialized with `item_llm` and
        `user_llm`.
    item_input_ids : torch.Tensor
        Left-padded item token table of shape `(vocab_size, max_len)` with row
        `0` reserved for padding.
    item_attention_mask : torch.Tensor
        Boolean mask matching `item_input_ids`. Every real item (row `>= 1`)
        must contain at least one valid token.
    item_batch_size : int, default=64
        Number of unique items encoded per chunk.
    micro_batch_size : int, default=8
        Number of user sequences processed per user-tower micro-batch.
    mixed_precision : bool, default=False
        Enable BF16 autocast for Item LLM and User LLM forward passes.
    learning_rate : float, default=1e-4
        AdamW learning rate.
    weight_decay : float, default=0.01
        AdamW weight decay.
    max_grad_norm : float, optional
        If provided, clip global gradient norm before each optimizer step.
    offload_directory : str or Path, optional
        If provided, keep FP32 master weights and first moments on CPU and map
        AdamW second moments to a rank-scoped file inside this directory.
    """

    def __init__(
        self,
        model,
        item_input_ids,
        item_attention_mask,
        *,
        item_batch_size=64,
        micro_batch_size=8,
        mixed_precision=False,
        learning_rate=1e-4,
        weight_decay=0.01,
        max_grad_norm=None,
        offload_directory=None,
    ):
        if not getattr(model, "hierarchical", False):
            raise ValueError("HLLMTrainer requires an end-to-end hierarchical HLLMModel (initialized with item_llm and user_llm). Use SeqTrainer for cached-embedding HLLMModel.")
        if item_input_ids.ndim != 2 or item_input_ids.shape != item_attention_mask.shape or item_input_ids.size(0) < 2:
            raise ValueError("Provide matching item token and attention mask tables with a padding row.")
        if item_batch_size < 1 or micro_batch_size < 1:
            raise ValueError("Item and user batch sizes must be positive.")
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive when provided.")
        self.model = model
        self.device = model.item_token.device
        self.item_input_ids = item_input_ids.cpu()
        self.item_attention_mask = item_attention_mask.cpu()
        self.item_lengths = self.item_attention_mask.count_nonzero(dim=1)
        if not self.item_lengths[1:].all():
            raise ValueError("Every real item needs at least one text token.")
        self.item_batch_size = item_batch_size
        self.micro_batch_size = micro_batch_size
        self.mixed_precision = mixed_precision
        self.max_grad_norm = max_grad_norm
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        self.rank = dist.get_rank() if self.world_size > 1 else 0
        if self.world_size > 1:
            with torch.no_grad():
                for tensor in (*model.parameters(), *model.buffers()):
                    dist.broadcast(tensor, src=0)
        self._offload = None
        if offload_directory is None:
            self.optimizer = _make_adamw(self.parameters, learning_rate, weight_decay)
        else:
            self._offload = _CPUAdamW(self.parameters, offload_directory, learning_rate, weight_decay, rank=self.rank)
            self.optimizer = self._offload.optimizer

    def close(self):
        """Release any file-backed CPU offload state."""
        if self._offload is not None:
            self._offload.close()
            self._offload = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def _item_batches(self, item_ids):
        ids = item_ids.cpu()
        ids = ids[self.item_lengths[ids].argsort()]
        for group in ids.split(self.item_batch_size):
            width = self.item_lengths[group[-1]].item()
            yield group.to(self.device), self.item_input_ids[group, -width:].to(self.device), self.item_attention_mask[group, -width:].to(self.device)

    def _encode_items(self, tokens, mask):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            return self.model.encode_items(tokens, mask)

    @torch.no_grad()
    def _item_vectors(self, batches, rng_states=None):
        vectors = torch.zeros((len(self.item_lengths), self.model.item_token.size(-1)), device=self.device)
        for ids, tokens, mask in batches:
            if rng_states is not None:
                cuda_state = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
                rng_states.append((torch.get_rng_state(), cuda_state))
            vectors[ids] = self._encode_items(tokens, mask).float()
        return vectors

    def item_vectors(self, item_ids):
        """Encode selected real items into a table indexed by catalog IDs.

        Parameters
        ----------
        item_ids : torch.Tensor
            1D tensor of 1-based item catalog IDs to encode.

        Returns
        -------
        torch.Tensor
            Dense table of shape `(vocab_size, d_model)` containing encoded item
            vectors at `item_ids` and zeros elsewhere.
        """
        return self._item_vectors(self._item_batches(item_ids))

    def _backward(self, histories, labels, negatives, target_count):
        item_ids = torch.cat((histories.flatten(), labels.flatten(), negatives)).unique()
        batches = list(self._item_batches(item_ids[item_ids.ne(0)]))
        rng_states = []
        vectors = self._item_vectors(batches, rng_states).requires_grad_()
        total_loss = torch.zeros((), device=self.device)
        order = histories.count_nonzero(dim=1).argsort()
        for rows in order.split(self.micro_batch_size):
            history, targets = histories[rows], labels[rows]
            width = history[-1].count_nonzero().item()
            history, targets = history[:, -width:], targets[:, -width:]
            valid = targets.ne(0)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
                states = self.model.encode_users(vectors[history], history.ne(0))
            loss = self.model.sampled_loss(states[valid], vectors[targets[valid]], vectors[negatives])
            (loss / target_count).backward()
            total_loss += loss.detach()
        # Replay each chunk's forward masks without advancing the caller's RNG
        # or rewinding the intervening user-tower pass.
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            for (ids, tokens, mask), (cpu_state, cuda_state) in zip(batches, rng_states):
                torch.set_rng_state(cpu_state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state(cuda_state, self.device)
                features = self._encode_items(tokens, mask)
                features.backward(vectors.grad[ids].to(features.dtype))
        return total_loss

    def backward(self, histories, labels, negatives):
        """Populate gradients for one global step and return the summed loss and target count.

        Notes
        -----
        In distributed (`torchrun`) runs, every rank must pass the **identical
        global batch** (`histories`, `labels`, and `negatives`). This method
        shards `histories` and `labels` internally by `rank::world_size` and
        all-reduces gradients across ranks, so do not pre-shard batches with
        `DistributedSampler`.

        Parameters
        ----------
        histories : torch.Tensor
            Left-padded item ID histories of shape `(B, L)`.
        labels : torch.Tensor
            Shifted next-item target IDs of shape `(B, L)` with `0` for PAD.
        negatives : torch.Tensor
            Shared negative item IDs of shape `(M,)`.

        Returns
        -------
        tuple[float, int]
            `(summed_loss, target_count)` across the global batch.
        """
        target_count = labels.count_nonzero().item()
        if not target_count:
            raise ValueError("The global training batch has no next-item targets.")
        self.model.clamp_logit_scale()
        histories, labels = histories[self.rank::self.world_size], labels[self.rank::self.world_size]
        supervised = labels.ne(0).any(dim=1)
        if supervised.all() and labels.size(0):
            loss = self._backward(histories, labels, negatives, target_count)
        elif supervised.any():
            loss = self._backward(histories[supervised], labels[supervised], negatives, target_count)
        else:
            loss = torch.zeros((), device=self.device)
        if self.world_size > 1:
            dist.all_reduce(loss)
            for parameter in self.parameters:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                dist.all_reduce(parameter.grad)
        return loss.item(), target_count

    def step(self):
        """Apply one optimizer update, clamp `logit_scale`, and clear gradients."""
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
        if self._offload is not None:
            self._offload.step()
        else:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.model.clamp_logit_scale()

    def train_step(self, histories, labels, negatives):
        """Run one full global backward pass and optimizer step.

        See `backward` for the distributed global-batch contract.

        Parameters
        ----------
        histories : torch.Tensor
            Left-padded item ID histories of shape `(B, L)`.
        labels : torch.Tensor
            Shifted next-item target IDs of shape `(B, L)` with `0` for PAD.
        negatives : torch.Tensor
            Shared negative item IDs of shape `(M,)`.

        Returns
        -------
        tuple[float, int]
            `(summed_loss, target_count)` across the global batch.
        """
        loss, target_count = self.backward(histories, labels, negatives)
        self.step()
        return loss, target_count
