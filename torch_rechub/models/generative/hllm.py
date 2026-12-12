"""HLLM: Hierarchical Large Language Model for Recommendation."""

import math
from typing import TYPE_CHECKING, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_rechub.utils.hstu_utils import RelPosBias


class HLLMTransformerBlock(nn.Module):
    """Single HLLM Transformer block with self-attention and FFN.

    Parameters
    ----------
    d_model : int, default=512
        Hidden dimension.
    n_heads : int, default=8
        Number of attention heads.
    dropout : float, default=0.1
        Dropout rate.
    """

    def __init__(self, d_model=512, n_heads=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5

        # Multi-head self-attention
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        # Feed-forward network
        ffn_hidden = 4 * d_model
        self.ffn = nn.Sequential(
            nn.Linear(d_model,
                      ffn_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden,
                      d_model),
            nn.Dropout(dropout),
        )

        # Layer normalization and dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, rel_pos_bias=None, padding_mask=None):
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape `(B, L, D)`.
        rel_pos_bias : torch.Tensor, optional
            Relative position bias broadcastable to `(B, H, L, L)`.
        padding_mask : torch.Tensor, optional
            Boolean mask of shape `(B, L)` where `True` marks valid tokens.

        Returns
        -------
        torch.Tensor
            Encoded sequence of shape `(B, L, D)`.
        """
        batch_size, seq_len, _ = x.shape

        # Self-attention with residual
        residual = x
        x = self.norm1(x)

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        Q = Q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        if rel_pos_bias is not None:
            scores = scores + rel_pos_bias

        allowed = causal_mask.unsqueeze(0).unsqueeze(0)
        if padding_mask is not None:
            allowed = allowed & padding_mask[:, None, None, :]
        # An all-PAD query has no legal keys: zero its weights after softmax.
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = attn_weights.masked_fill(~allowed, 0)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.d_model)
        attn_output = self.W_O(attn_output)
        attn_output = self.dropout(attn_output)

        x = residual + attn_output

        # FFN with residual
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        if padding_mask is not None:
            x = x * padding_mask.unsqueeze(-1).to(x.dtype)

        return x


class HLLMModel(nn.Module):
    """HLLM: Hierarchical Large Language Model for Recommendation.

    Supports two training regimes:

    1. **End-to-end Hierarchical LLM mode** (dual causal decoders): Pass separate causal
       decoder backbones `item_llm` and `user_llm` (or use `from_backbones`).
       The Item LLM appends a learned `item_token` to tokenized item text to
       extract item embeddings, and the User LLM encodes sequences of those
       embeddings via `inputs_embeds` with joint fine-tuning under cosine NCE
       loss (`HLLMTrainer`).
    2. **Cached-embedding mode** (lightweight single-GPU baseline): Pass
       pre-computed `item_embeddings` and `vocab_size`. By default item vectors
       stay frozen (`freeze_item_embeddings=True`); setting
       `freeze_item_embeddings=False` lets semantic-initialized item vectors
       adapt jointly with the user sequence encoder via `SeqTrainer`.

    Reference
    ---------
    Chen et al., "HLLM: Enhancing Sequential Recommendations via Hierarchical
    Large Language Models for Item and User Modeling", 2024.
    https://github.com/bytedance/HLLM

    Parameters
    ----------
    item_embeddings : torch.Tensor or str, optional
        Pre-computed item embeddings of shape `(vocab_size, emb_dim)` or path
        to a `.pt` file (cached mode). Row `i` corresponds to token `i` and
        row `0` is PAD.
    vocab_size : int, optional
        Vocabulary size including PAD (cached mode).
    d_model : int, default=512
        Hidden dimension of the user encoder in cached mode. In hierarchical
        mode, inferred from `item_llm.config.hidden_size`.
    n_heads : int, default=8
        Number of attention heads for the scratch Transformer encoder.
    n_layers : int, default=4
        Number of scratch Transformer blocks.
    max_seq_len : int, default=256
        Maximum user history length in cached mode.
    dropout : float, default=0.1
        Dropout rate for the scratch Transformer encoder.
    use_rel_pos_bias : bool, default=True
        Whether to add relative position bias in scratch Transformer blocks.
    use_time_embedding : bool, default=True
        Whether to add time-difference bucket embeddings in cached mode.
    num_time_buckets : int, default=2048
        Number of time buckets in cached mode.
    time_bucket_fn : {'sqrt', 'log'}, default='sqrt'
        Time bucketization function in cached mode.
    temperature : float, default=0.07
        Initial temperature for cosine-similarity logits (matches official
        ByteDance HLLM `logit_scale = log(1 / 0.07)`).
    user_model : nn.Module, optional
        Supplied pretrained causal base model accepting `inputs_embeds` in
        cached-embedding mode.
    project_items : bool, default=False
        Allow a trainable linear projection from cached `item_embeddings`
        dimension to `d_model` when dimensions differ.
    learn_temperature : bool, default=False
        Learn a score multiplier `exp(logit_scale)` bounded to `[1, 100]` in cached mode.
        Always enabled in end-to-end hierarchical mode.
    freeze_item_embeddings : bool, default=True
        In cached mode, keep `item_embeddings` frozen as a buffer when `True`,
        or fine-tune them as a trainable `nn.Parameter` initialized from the
        pre-computed text embeddings when `False`.
    item_llm : nn.Module, optional
        Causal decoder backbone (e.g. `LlamaModel`) for end-to-end Item LLM
        encoding. Must be provided together with `user_llm`.
    user_llm : nn.Module, optional
        Separate causal decoder backbone for end-to-end User LLM modeling. Must
        be provided together with `item_llm`.
    max_text_length : int, default=256
        Maximum item text length (excluding the appended `item_token`) used to
        right-align `position_ids` in hierarchical mode.
    negative_threshold : float, default=0.99
        Cosine similarity threshold above which sampled negatives are masked
        as false negatives in `sampled_loss`.
    """

    def __init__(
        self,
        item_embeddings=None,
        vocab_size=None,
        d_model=512,
        n_heads=8,
        n_layers=4,
        max_seq_len=256,
        dropout=0.1,
        use_rel_pos_bias=True,
        use_time_embedding=True,
        num_time_buckets=2048,
        time_bucket_fn='sqrt',
        temperature=0.07,
        user_model=None,
        project_items=False,
        learn_temperature=False,
        freeze_item_embeddings=True,
        item_llm=None,
        user_llm=None,
        max_text_length=256,
        negative_threshold=0.99,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        self.temperature = temperature
        self.max_text_length = max_text_length
        self.negative_threshold = negative_threshold

        if item_llm is not None or user_llm is not None:
            if item_embeddings is not None or user_model is not None:
                raise ValueError("Specify either (item_llm, user_llm) for end-to-end HLLM or item_embeddings for cached mode, not both.")
            if item_llm is None or user_llm is None or item_llm is user_llm:
                raise ValueError("HLLM needs separate item_llm and user_llm decoders with matching hidden sizes.")
            if item_llm.config.hidden_size != user_llm.config.hidden_size:
                raise ValueError("HLLM needs separate decoders with matching hidden sizes.")

            self.hierarchical = True
            self.item_llm = item_llm
            self.user_llm = user_llm
            self.user_model = None
            self.vocab_size = vocab_size
            self.d_model = item_llm.config.hidden_size
            self.n_heads = None
            self.n_layers = None
            self.max_seq_len = max_seq_len
            self.use_time_embedding = False
            self.use_rel_pos_bias = False
            self.num_time_buckets = num_time_buckets
            self.time_bucket_fn = time_bucket_fn
            self.freeze_item_embeddings = False

            weights = item_llm.get_input_embeddings().weight
            self.item_token = nn.Parameter(weights.new_empty(1, 1, self.d_model))
            nn.init.normal_(self.item_token, std=0.02)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature), device=weights.device))
            # The user decoder receives item features directly through inputs_embeds.
            self.user_llm.get_input_embeddings().requires_grad_(False)
            return

        if item_embeddings is None or vocab_size is None:
            raise ValueError("Cached HLLM mode requires both item_embeddings and vocab_size; pass item_llm and user_llm for end-to-end mode.")

        self.hierarchical = False
        self.item_llm = None
        self.user_llm = None
        self.item_token = None
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_time_embedding = use_time_embedding
        self.num_time_buckets = num_time_buckets
        self.time_bucket_fn = time_bucket_fn
        self.freeze_item_embeddings = freeze_item_embeddings
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature))) if learn_temperature else None

        # Load item embeddings
        if isinstance(item_embeddings, str):
            item_embeddings = torch.load(item_embeddings, map_location='cpu', weights_only=True)

        if item_embeddings.shape[0] != vocab_size:
            raise ValueError(f"item_embeddings.shape[0]={item_embeddings.shape[0]} "
                             f"!= vocab_size={vocab_size}. "
                             "Embedding tensor must be indexed by token_id "
                             "(row i = embedding of vocab token i, row 0 = PAD).")
        if item_embeddings.shape[1] != d_model and not project_items:
            raise ValueError(f"item_embeddings.shape[1]={item_embeddings.shape[1]} != d_model={d_model}; set project_items=True to learn a projection")
        self.item_projection = nn.Identity() if item_embeddings.shape[1] == d_model else nn.Linear(item_embeddings.shape[1], d_model, bias=False)
        # Optional pretrained causal base model accepting inputs_embeds.
        # Do not load checkpoints or execute remote model code implicitly.
        self.user_model = user_model
        if user_model is not None and user_model.config.hidden_size != d_model:
            raise ValueError("user_model.config.hidden_size must match d_model")

        # Preserve raw input magnitudes for an external pretrained User LLM.
        # The historical small-encoder path keeps its normalized cache.
        item_embeddings = item_embeddings.float().clone()
        if user_model is None:
            item_embeddings = F.normalize(item_embeddings, dim=-1, eps=1e-8)
        item_embeddings[0].zero_()

        if freeze_item_embeddings:
            self.register_buffer('item_embeddings', item_embeddings)
        else:
            self.item_embeddings = nn.Parameter(item_embeddings)
            # Keep row 0 (PAD) strictly zero throughout fine-tuning.
            self.item_embeddings.register_hook(self._zero_pad_grad)

        # Positional embedding
        self.position_embedding = nn.Embedding(max_seq_len, d_model) if user_model is None else None

        # Time embedding
        if use_time_embedding and user_model is None:
            self.time_embedding = nn.Embedding(num_time_buckets + 1, d_model, padding_idx=0)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([HLLMTransformerBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)] if user_model is None else [])

        # Relative position bias
        self.use_rel_pos_bias = use_rel_pos_bias
        if use_rel_pos_bias and user_model is None:
            self.rel_pos_bias = RelPosBias(n_heads, max_seq_len)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    @classmethod
    def from_backbones(cls, item_llm, user_llm, *, max_text_length=256, negative_threshold=0.99, temperature=0.07):
        """Construct an end-to-end hierarchical HLLM from Item and User LLMs."""
        return cls(
            item_llm=item_llm,
            user_llm=user_llm,
            max_text_length=max_text_length,
            negative_threshold=negative_threshold,
            temperature=temperature,
        )

    @staticmethod
    def _zero_pad_grad(grad):
        grad = grad.clone()
        grad[0].zero_()
        return grad

    def _init_weights(self):
        """Initialize trainable scratch parameters without touching pretrained or semantic weights."""
        for name, param in self.named_parameters():
            if name in ('item_embeddings', 'item_token', 'logit_scale') or name.startswith(('user_model.', 'item_llm.', 'user_llm.')):
                continue
            if 'weight' in name and len(param.shape) > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)

    def _time_diff_to_bucket(self, time_diffs):
        """Map time differences to bucket indices."""
        time_diffs = time_diffs.float() / 60.0  # seconds to minutes
        time_diffs = torch.clamp(time_diffs, min=1e-6)

        if self.time_bucket_fn == 'sqrt':
            buckets = torch.sqrt(time_diffs).long()
        elif self.time_bucket_fn == 'log':
            buckets = torch.log(time_diffs).long()
        else:
            raise ValueError(f"Unsupported time_bucket_fn: {self.time_bucket_fn}")

        buckets = torch.clamp(buckets, min=0, max=self.num_time_buckets - 1)
        return buckets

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
        if not self.hierarchical:
            raise RuntimeError("encode_items() requires end-to-end hierarchical mode (item_llm and user_llm).")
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
        decoder = self.user_llm if self.hierarchical else self.user_model
        if decoder is None:
            raise RuntimeError("encode_users() requires a causal user_llm / user_model backbone.")
        if item_vectors.ndim != 3 or attention_mask.shape != item_vectors.shape[:2]:
            raise ValueError("item_vectors must have shape (B, L, D) matching attention_mask (B, L).")
        dtype = decoder.get_input_embeddings().weight.dtype
        return decoder(inputs_embeds=item_vectors.to(dtype), attention_mask=attention_mask, use_cache=False).last_hidden_state

    @torch.no_grad()
    def clamp_logit_scale(self):
        """Constrain the learned score multiplier to the reference range `[1, 100]`."""
        if self.logit_scale is not None:
            self.logit_scale.clamp_(0, math.log(100))

    def _logit_scale(self):
        """Project the learned parameter before scoring so gradients survive at either bound."""
        if self.logit_scale is not None:
            # SeqTrainer and custom cached-mode loops do not call the HLLMTrainer step hook.
            self.clamp_logit_scale()
            return self.logit_scale.exp()
        return 1.0 / self.temperature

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
        scale = self._logit_scale()
        logits = torch.cat((positive_logits * scale, (negative_logits * scale).masked_fill(false_negatives, -torch.inf)), dim=1)
        return F.cross_entropy(logits, states.new_zeros(states.size(0), dtype=torch.long), reduction="sum")

    def encode(self, seq_tokens, time_diffs=None):
        """Encode history into states in cached-embedding mode, masking PAD keys and outputs.

        Parameters
        ----------
        seq_tokens : torch.Tensor
            Item token IDs of shape `(B, L)`.
        time_diffs : torch.Tensor, optional
            Time differences in seconds of shape `(B, L)`.

        Returns
        -------
        torch.Tensor
            States of shape `(B, L, d_model)`.
        """
        if self.hierarchical:
            raise RuntimeError("Use encode_items() and encode_users() in end-to-end hierarchical mode.")
        batch_size, seq_len = seq_tokens.shape
        if seq_len > self.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len")
        padding_mask = seq_tokens.ne(0)

        # Look up item embeddings
        item_emb = self.item_projection(self.item_embeddings[seq_tokens])
        if self.user_model is not None:
            # Position/time modelling belongs to the supplied causal LLM.
            # Cached embeddings/projection may be FP32 while a pretrained
            # User LLM uses FP16/BF16; align inputs without breaking gradients.
            item_emb = item_emb.to(dtype=self.user_model.get_input_embeddings().weight.dtype)
            if self.training and getattr(self.user_model, 'is_gradient_checkpointing', False) and not item_emb.requires_grad:
                # Reentrant checkpointing needs a gradient-carrying input even
                # when the item cache is frozen. Preserve any projection graph.
                item_emb.requires_grad_(True)
            outputs = self.user_model(inputs_embeds=item_emb, attention_mask=padding_mask.long(), use_cache=False, return_dict=True)
            return outputs.last_hidden_state.masked_fill(~padding_mask.unsqueeze(-1), 0)

        # Add positional embedding
        positions = torch.arange(seq_len, dtype=torch.long, device=seq_tokens.device)
        pos_emb = self.position_embedding(positions)
        embeddings = item_emb + pos_emb.unsqueeze(0)

        # Add time embedding if provided
        if self.use_time_embedding:
            if time_diffs is None:
                time_diffs = torch.zeros(batch_size, seq_len, dtype=torch.long, device=seq_tokens.device)

            time_buckets = self._time_diff_to_bucket(time_diffs)
            time_emb = self.time_embedding(time_buckets)
            embeddings = embeddings + time_emb

        embeddings = self.dropout(embeddings)
        embeddings = embeddings * padding_mask.unsqueeze(-1).to(embeddings.dtype)

        # Get relative position bias
        rel_pos_bias = None
        if self.use_rel_pos_bias:
            rel_pos_bias = self.rel_pos_bias(seq_len)

        # Pass through transformer blocks
        x = embeddings
        for block in self.transformer_blocks:
            x = block(x, rel_pos_bias=rel_pos_bias, padding_mask=padding_mask)
        return x

    def score_items(self, states, item_ids=None, paired=False, item_vectors=None):
        """Compute temperature-scaled cosine similarity scores against candidate items.

        Works in both cached-embedding mode (looking up `self.item_embeddings`)
        and end-to-end hierarchical mode (when pre-encoded `item_vectors` are
        supplied).

        Parameters
        ----------
        states : torch.Tensor
            User hidden states of shape `(..., d_model)`.
        item_ids : torch.Tensor, optional
            Subset or paired indices into the item table.
        paired : bool, default=False
            If `True`, score one paired item vector per state.
        item_vectors : torch.Tensor, optional
            Externally encoded candidate item vectors (e.g. from `encode_items`
            or `HLLMTrainer.item_vectors`). Required in hierarchical mode.

        Returns
        -------
        torch.Tensor
            Scaled cosine similarity scores.
        """
        states = F.normalize(states.float(), dim=-1, eps=1e-8)
        if item_vectors is not None:
            items = item_vectors if item_ids is None else item_vectors[item_ids]
            items = F.normalize(items.float(), dim=-1, eps=1e-8)
        else:
            items = self.get_item_embeddings(item_ids)
        scale = self._logit_scale()
        logits = (states * items).sum(dim=-1) if paired else torch.matmul(states, items.t())
        return logits * scale

    def get_item_embeddings(self, item_ids=None):
        """Normalized candidate vectors in cached mode, including the optional projection."""
        if self.hierarchical:
            raise RuntimeError("get_item_embeddings() is only available in cached-embedding mode.")
        items = self.item_embeddings if item_ids is None else self.item_embeddings[item_ids]
        return F.normalize(self.item_projection(items).float(), dim=-1, eps=1e-8)

    def compute_loss(self, item_input_ids, item_attention_mask, histories, targets, negatives):
        """Encode item text and user histories end to end and return summed sampled NCE loss.

        Parameters
        ----------
        item_input_ids : torch.Tensor
            Left-padded real item token IDs of shape `(N_items, T)` (excluding PAD row 0).
        item_attention_mask : torch.Tensor
            Boolean or binary mask matching `item_input_ids`.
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
        if not self.hierarchical:
            raise RuntimeError("compute_loss() requires end-to-end hierarchical mode (item_llm and user_llm).")
        items = F.pad(self.encode_items(item_input_ids, item_attention_mask), (0, 0, 1, 0))
        states = self.encode_users(items[histories], histories.ne(0))
        valid = targets.ne(0)
        return self.sampled_loss(states[valid], items[targets[valid]], items[negatives])

    if TYPE_CHECKING:

        @overload
        def forward(self, seq_tokens: torch.Tensor, time_diffs: torch.Tensor | None = None) -> torch.Tensor:
            ...

        @overload
        def forward(self, item_input_ids: torch.Tensor, item_attention_mask: torch.Tensor, histories: torch.Tensor, targets: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
            ...

    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Forward pass dispatching by mode.

        - Cached mode: `forward(seq_tokens, time_diffs=None)` returns
          full-vocabulary logits `(B, L, vocab_size)`.
        - Hierarchical mode: delegates to `compute_loss(item_input_ids,
          item_attention_mask, histories, targets, negatives)` and returns the
          summed sampled NCE loss.
        """
        if self.hierarchical:
            return self.compute_loss(*args, **kwargs)
        return self._forward_cached(*args, **kwargs)

    def _forward_cached(self, seq_tokens, time_diffs=None):
        return self.score_items(self.encode(seq_tokens, time_diffs))
