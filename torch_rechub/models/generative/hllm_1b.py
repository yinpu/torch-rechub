"""End-to-end HLLM with separate item and user decoder backbones."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class HLLM1B(nn.Module):
    """Predict the embedding of the next item from a sequence of item embeddings."""

    def __init__(self, item_llm, user_llm, max_text_length=256, negative_threshold=0.99):
        super().__init__()
        if item_llm is user_llm or item_llm.config.hidden_size != user_llm.config.hidden_size:
            raise ValueError("HLLM needs separate decoders with matching hidden sizes.")
        self.item_llm = item_llm
        self.user_llm = user_llm
        self.max_text_length = max_text_length
        self.negative_threshold = negative_threshold
        weights = item_llm.get_input_embeddings().weight
        self.item_token = nn.Parameter(weights.new_empty(1, 1, weights.size(1)))
        nn.init.normal_(self.item_token, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=weights.device))
        # The user decoder receives item features directly through inputs_embeds.
        self.user_llm.get_input_embeddings().requires_grad_(False)

    def encode_items(self, input_ids, attention_mask):
        """Append one learned token and read its final hidden state."""
        text = self.item_llm.get_input_embeddings()(input_ids)
        inputs = torch.cat((text, self.item_token.expand(text.size(0), -1, -1)), dim=1)
        mask = F.pad(attention_mask, (0, 1), value=True)
        positions = torch.arange(self.max_text_length + 1 - inputs.size(1), self.max_text_length + 1, device=inputs.device)
        return self.item_llm(inputs_embeds=inputs, attention_mask=mask, position_ids=positions.unsqueeze(0), use_cache=False).last_hidden_state[:, -1]

    def encode_users(self, item_vectors, attention_mask):
        """Encode a sequence of item vectors with the causal user decoder."""
        dtype = self.user_llm.get_input_embeddings().weight.dtype
        return self.user_llm(inputs_embeds=item_vectors.to(dtype), attention_mask=attention_mask, use_cache=False).last_hidden_state

    def sampled_loss(self, states, positives, negatives):
        """Sum the recommendation loss over the valid next-item targets."""
        states = F.normalize(states.float(), dim=-1)
        positives = F.normalize(positives.float(), dim=-1)
        negatives = F.normalize(negatives.float(), dim=-1)
        positive_logits = (states * positives).sum(dim=-1, keepdim=True)
        negative_logits = states @ negatives.T
        with torch.no_grad():
            false_negatives = positives @ negatives.T > self.negative_threshold
        scale = self.logit_scale.exp()
        logits = torch.cat((positive_logits * scale, (negative_logits * scale).masked_fill(false_negatives, -torch.inf)), dim=1)
        return F.cross_entropy(logits, states.new_zeros(states.size(0), dtype=torch.long), reduction="sum")

    def forward(self, item_input_ids, item_attention_mask, histories, targets, negatives):
        """Compute the summed next-item loss for a batch of tokenized items.

        Histories, targets, and negatives index the text batch starting at 1.
        Index 0 is reserved for padding in histories and targets.
        """
        self.clamp_logit_scale()
        items = F.pad(self.encode_items(item_input_ids, item_attention_mask), (0, 0, 1, 0))
        states = self.encode_users(items[histories], histories.ne(0))
        valid = targets.ne(0)
        return self.sampled_loss(states[valid], items[targets[valid]], items[negatives])

    @torch.no_grad()
    def clamp_logit_scale(self):
        """Constrain the learned score multiplier to the reference range."""
        self.logit_scale.clamp_(0, math.log(100))
