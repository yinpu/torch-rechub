"""End-to-end item and user language models for next-item recommendation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalHLLMModel(nn.Module):
    """Jointly train two causal decoders with a sampled cosine loss.

    The item decoder reads text followed by a learned token. The user decoder
    consumes the resulting item vectors in chronological order. Both backbones
    must accept inputs_embeds, attention_mask and position_ids, and return
    last_hidden_state. Use HLLMModel with SeqTrainer for cached item vectors.

    Parameters
    ----------
    item_llm : nn.Module
        Causal text decoder with get_input_embeddings() and config.hidden_size.
    user_llm : nn.Module
        Independent user decoder with the same hidden size. Its input embedding
        weights are frozen because the user tower receives vectors directly.
    max_text_length : int, default=256
        Maximum number of text tokens before appending the learned item token.
    negative_threshold : float, default=0.99
        Mask negatives whose cosine similarity to the positive exceeds this value.
    temperature : float, default=0.07
        Initial temperature for the learned cosine score multiplier.

    References
    ----------
    Chen et al., HLLM: Enhancing Sequential Recommendations via Hierarchical
    Large Language Models for Item and User Modeling (2024).
    """

    def __init__(self, item_llm, user_llm, *, max_text_length=256, negative_threshold=0.99, temperature=0.07):
        super().__init__()
        if item_llm is user_llm or item_llm.config.hidden_size != user_llm.config.hidden_size:
            raise ValueError("HLLM needs separate decoders with matching hidden sizes.")
        if max_text_length < 1 or not 0 < temperature < math.inf or not -1 <= negative_threshold <= 1:
            raise ValueError("Expected positive max_text_length and temperature, and negative_threshold in [-1, 1].")
        self.item_llm = item_llm
        self.user_llm = user_llm
        self.max_text_length = max_text_length
        self.negative_threshold = negative_threshold
        self.d_model = item_llm.config.hidden_size
        weights = item_llm.get_input_embeddings().weight
        self.item_token = nn.Parameter(weights.new_empty(1, 1, self.d_model))
        nn.init.normal_(self.item_token, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature), device=weights.device))
        self.clamp_logit_scale()
        self.user_llm.get_input_embeddings().requires_grad_(False)

    def encode_items(self, input_ids, attention_mask):
        """Encode tokenized item text by appending the learned `item_token`.

        Parameters
        ----------
        input_ids : torch.Tensor
            Left-padded item token IDs of shape `(B, T)`.
        attention_mask : torch.Tensor
            Boolean or binary mask of shape `(B, T)`.

        Returns
        -------
        torch.Tensor
            Item embeddings of shape `(B, d_model)`.
        """
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must be 2D tensors with matching shapes.")
        if input_ids.size(1) > self.max_text_length:
            raise ValueError(f"Item text length ({input_ids.size(1)}) exceeds max_text_length ({self.max_text_length}).")
        text = self.item_llm.get_input_embeddings()(input_ids)
        inputs = torch.cat((text, self.item_token.expand(text.size(0), -1, -1)), dim=1)
        mask = F.pad(attention_mask, (0, 1), value=True)
        positions = torch.arange(self.max_text_length + 1 - inputs.size(1), self.max_text_length + 1, device=inputs.device)
        return self.item_llm(inputs_embeds=inputs, attention_mask=mask, position_ids=positions.unsqueeze(0), use_cache=False).last_hidden_state[:, -1]

    def encode_users(self, item_vectors, attention_mask):
        """Encode sequences of item vectors with the causal User LLM.

        Parameters
        ----------
        item_vectors : torch.Tensor
            Sequence of item vectors of shape `(B, L, d_model)`.
        attention_mask : torch.Tensor
            Attention mask of shape `(B, L)`.

        Returns
        -------
        torch.Tensor
            Hidden user states of shape `(B, L, d_model)`.
        """
        decoder = self.user_llm
        if item_vectors.ndim != 3 or attention_mask.shape != item_vectors.shape[:2]:
            raise ValueError("item_vectors must have shape (B, L, D) matching attention_mask (B, L).")
        dtype = decoder.get_input_embeddings().weight.dtype
        # Left padding changes when the trainer trims each micro-batch.
        positions = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        return decoder(inputs_embeds=item_vectors.to(dtype), attention_mask=attention_mask, position_ids=positions, use_cache=False).last_hidden_state

    @torch.no_grad()
    def clamp_logit_scale(self):
        """Constrain the learned score multiplier to the reference range `[1, 100]`."""
        self.logit_scale.clamp_(0, math.log(100))

    def sampled_loss(self, states, positives, negatives):
        """Sum the cosine NCE loss over valid next-item targets with false-negative masking.

        Parameters
        ----------
        states : torch.Tensor
            User hidden states at valid target positions, shape `(N, d_model)`.
        positives : torch.Tensor
            Positive target item vectors, shape `(N, d_model)`.
        negatives : torch.Tensor
            Shared negative item vectors, shape `(M, d_model)`.

        Returns
        -------
        torch.Tensor
            Scalar summed cross-entropy loss.
        """
        states = F.normalize(states.float(), dim=-1, eps=1e-8)
        positives = F.normalize(positives.float(), dim=-1, eps=1e-8)
        negatives = F.normalize(negatives.float(), dim=-1, eps=1e-8)
        positive_logits = (states * positives).sum(dim=-1, keepdim=True)
        negative_logits = states @ negatives.T
        with torch.no_grad():
            false_negatives = positives @ negatives.T > self.negative_threshold
        scale = self.logit_scale.exp()
        logits = torch.cat((positive_logits * scale, (negative_logits * scale).masked_fill(false_negatives, -torch.inf)), dim=1)
        return F.cross_entropy(logits, states.new_zeros(states.size(0), dtype=torch.long), reduction="sum")

    def score_items(self, states, item_vectors, item_ids=None, paired=False):
        """Score all candidate vectors or one aligned candidate per user state."""
        items = item_vectors if item_ids is None else item_vectors[item_ids]
        items = F.normalize(items.float(), dim=-1, eps=1e-8)
        states = F.normalize(states.float(), dim=-1, eps=1e-8)
        logits = (states * items).sum(dim=-1) if paired else states @ items.T
        return logits * self.logit_scale.exp()

    @staticmethod
    def _validate_table(ids, mask):
        if ids.ndim != 2 or ids.shape != mask.shape or ids.size(0) < 2:
            raise ValueError("Provide matching item token and attention mask tables with a padding row.")
        if mask[0].any() or not mask[1:].any(dim=1).all():
            raise ValueError("Mask row 0 must be empty and every real item needs at least one text token.")
        if (mask[:, :-1].bool() & ~mask[:, 1:].bool()).any():
            raise ValueError("Item text must be left-padded.")

    @staticmethod
    def _validate_batch(histories, labels, negatives, vocab_size):
        if histories.ndim != 2 or labels.shape != histories.shape or negatives.ndim != 1 or not negatives.numel():
            raise ValueError("Expected matching history and label matrices and a nonempty negative vector.")
        if any(ids.dtype not in (torch.int32, torch.int64) for ids in (histories, labels, negatives)):
            raise ValueError("Item IDs must be int32 or int64.")
        invalid = ((histories < 0) | (histories >= vocab_size) | (labels < 0) | (labels >= vocab_size)).any()
        if invalid | ((negatives <= 0) | (negatives >= vocab_size)).any():
            raise ValueError("Expected valid 1-based catalog IDs. Only histories and labels may contain PAD.")
        if (histories[:, :-1].ne(0) & histories[:, 1:].eq(0)).any() | (labels.ne(0) & histories.eq(0)).any():
            raise ValueError("Histories must be left-padded with labels only at valid positions.")
        count = labels.count_nonzero().item()
        if not count:
            raise ValueError("The global training batch has no next-item targets.")
        return count

    def compute_loss(self, item_input_ids, item_attention_mask, histories, targets, negatives):
        """Encode item text and user histories end to end and return summed sampled NCE loss.

        Parameters
        ----------
        item_input_ids : torch.Tensor
            Left-padded catalog of shape `(N_items + 1, T)` including PAD row 0.
        item_attention_mask : torch.Tensor
            Mask matching `item_input_ids`, with row 0 entirely masked.
        histories : torch.Tensor
            Left-padded 1-based item ID histories of shape `(B, L)`.
        targets : torch.Tensor
            Shifted next-item target IDs of shape `(B, L)` with `0` for PAD.
        negatives : torch.Tensor
            Shared 1-based negative item IDs of shape `(M,)`.

        Returns
        -------
        torch.Tensor
            Scalar summed cosine NCE loss over all valid next-item targets.
        """
        self._validate_table(item_input_ids, item_attention_mask)
        self._validate_batch(histories, targets, negatives, item_input_ids.size(0))
        items = F.pad(self.encode_items(item_input_ids[1:], item_attention_mask[1:]), (0, 0, 1, 0))
        states = self.encode_users(items[histories], histories.ne(0))
        valid = targets.ne(0)
        return self.sampled_loss(states[valid], items[targets[valid]], items[negatives])

    def forward(self, item_input_ids, item_attention_mask, histories, targets, negatives):
        """Compute the summed sampled loss. Use HLLMTrainer for larger catalogs."""
        return self.compute_loss(item_input_ids, item_attention_mask, histories, targets, negatives)
