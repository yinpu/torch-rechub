import importlib.util

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
pytestmark = pytest.mark.skipif(not HAS_TORCH, reason="torch is not installed")

if HAS_TORCH:
    import torch

    from torch_rechub.models.generative.hllm import HLLMModel


def test_hllm_accepts_token_indexed_item_embeddings():
    item_embeddings = torch.randn(5, 4) * 10
    item_embeddings[0].zero_()

    model = HLLMModel(
        item_embeddings=item_embeddings,
        vocab_size=5,
        d_model=4,
        n_heads=2,
        n_layers=1,
        max_seq_len=3,
    )

    assert model.item_embeddings.shape == (5, 4)
    assert torch.equal(model.item_embeddings[0], torch.zeros(4))
    assert model.temperature == pytest.approx(0.07)
    assert torch.allclose(model.item_embeddings[1:].norm(dim=-1), torch.ones(4), atol=1e-6)


def test_hllm_forward_returns_bounded_cosine_logits():
    item_embeddings = torch.randn(5, 4) * 10
    item_embeddings[0].zero_()
    model = HLLMModel(
        item_embeddings=item_embeddings,
        vocab_size=5,
        d_model=4,
        n_heads=2,
        n_layers=0,
        max_seq_len=3,
        dropout=0.0,
        use_rel_pos_bias=False,
        use_time_embedding=False,
    )

    logits = model(torch.tensor([[1, 2, 0]]))
    bound = 1.0 / model.temperature

    assert logits.shape == (1, 3, 5)
    assert logits.max().item() <= bound + 1e-5
    assert logits.min().item() >= -bound - 1e-5


def test_hllm_rejects_wrong_vocab_size():
    item_embeddings = torch.randn(4, 4)

    with pytest.raises(ValueError, match=r"item_embeddings\.shape\[0\]=4 != vocab_size=5"):
        HLLMModel(
            item_embeddings=item_embeddings,
            vocab_size=5,
            d_model=4,
            n_heads=2,
            n_layers=1,
            max_seq_len=3,
        )


def test_hllm_rejects_wrong_embedding_dim():
    item_embeddings = torch.randn(5, 3)

    with pytest.raises(ValueError, match=r"item_embeddings\.shape\[1\]=3 != d_model=4"):
        HLLMModel(
            item_embeddings=item_embeddings,
            vocab_size=5,
            d_model=4,
            n_heads=2,
            n_layers=1,
            max_seq_len=3,
        )


def test_hllm_trainable_item_embeddings_preserves_semantic_init_and_zero_pad():
    item_embeddings = torch.randn(5, 4) * 5
    item_embeddings[0] = torch.ones(4)
    model = HLLMModel(
        item_embeddings=item_embeddings,
        vocab_size=5,
        d_model=4,
        n_heads=2,
        n_layers=1,
        max_seq_len=3,
        freeze_item_embeddings=False,
    )

    assert isinstance(model.item_embeddings, torch.nn.Parameter)
    assert torch.equal(model.item_embeddings[0], torch.zeros(4))
    expected_row1 = torch.nn.functional.normalize(item_embeddings[1:2].float(), dim=-1)
    assert torch.allclose(model.item_embeddings[1:2], expected_row1, atol=1e-6)

    logits = model(torch.tensor([[0, 1, 2]]))
    loss = logits.sum()
    loss.backward()
    assert model.item_embeddings.grad is not None
    assert torch.equal(model.item_embeddings.grad[0], torch.zeros(4))
    assert model.item_embeddings.grad[1:].norm() > 0


def test_hllm_trainer_rejects_cached_embedding_model():
    from torch_rechub.trainers import HLLMTrainer

    item_embeddings = torch.randn(5, 4)
    item_embeddings[0].zero_()
    model = HLLMModel(item_embeddings=item_embeddings, vocab_size=5, d_model=4, n_heads=2, n_layers=1, max_seq_len=3)
    item_ids = torch.tensor([[0, 0], [1, 2], [2, 3]])
    with pytest.raises(ValueError, match="end-to-end hierarchical HLLMModel"):
        HLLMTrainer(model, item_ids, item_ids.ne(0))


def test_hllm_hierarchical_score_items_and_input_validation():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = HLLMModel.from_backbones(transformers.LlamaModel(cfg), transformers.LlamaModel(cfg), max_text_length=3)

    with pytest.raises(ValueError, match="exceeds max_text_length"):
        model.encode_items(torch.ones(2, 4, dtype=torch.long), torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="matching shapes"):
        model.encode_items(torch.ones(2, 3, dtype=torch.long), torch.ones(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="matching attention_mask"):
        model.encode_users(torch.randn(2, 3, 16), torch.ones(2, 2, dtype=torch.bool))

    states = torch.randn(2, 16)
    catalog = torch.randn(5, 16)
    scores = model.score_items(states, item_vectors=catalog)
    expected = (torch.nn.functional.normalize(states, dim=-1) @ torch.nn.functional.normalize(catalog, dim=-1).t()) * model.logit_scale.exp()
    assert scores.shape == (2, 5)
    torch.testing.assert_close(scores, expected)
    paired = model.score_items(states, item_ids=torch.tensor([1, 3]), paired=True, item_vectors=catalog)
    torch.testing.assert_close(paired, torch.stack([expected[0, 1], expected[1, 3]]))


def test_hllm_cached_user_model_with_gradient_checkpointing_and_projection():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    user_llm = transformers.LlamaModel(cfg)
    user_llm.gradient_checkpointing_enable()
    emb = torch.randn(6, 24)
    emb[0].zero_()
    model = HLLMModel(item_embeddings=emb, vocab_size=6, d_model=16, user_model=user_llm, project_items=True, freeze_item_embeddings=False)
    model.train()
    logits = model(torch.tensor([[0, 1, 2], [1, 3, 4]]))
    assert logits.shape == (2, 3, 6)
    logits.sum().backward()
    assert model.item_embeddings.grad is not None
    assert torch.equal(model.item_embeddings.grad[0], torch.zeros(24))


def test_hllm_multiple_sampled_loss_calls_before_single_backward():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = HLLMModel.from_backbones(transformers.LlamaModel(cfg), transformers.LlamaModel(cfg), max_text_length=3)

    states_a = torch.randn(2, 16, requires_grad=True)
    states_b = torch.randn(2, 16, requires_grad=True)
    positives = torch.randn(2, 16)
    negatives = torch.randn(3, 16)

    loss = model.sampled_loss(states_a, positives, negatives) + model.sampled_loss(states_b, positives, negatives)
    loss.backward()

    assert model.logit_scale.grad is not None
    assert states_a.grad is not None and states_b.grad is not None


def test_hllm_hierarchical_state_dict_does_not_duplicate_user_llm():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = HLLMModel.from_backbones(transformers.LlamaModel(cfg), transformers.LlamaModel(cfg), max_text_length=3)

    keys = list(model.state_dict().keys())
    assert model.user_model is None
    assert any(key.startswith("user_llm.") for key in keys)
    assert not any(key.startswith("user_model.") for key in keys)


@pytest.mark.parametrize("initial, expected", [(-0.01, 1.), (4.62, 100.)])
def test_cached_temperature_recovers_after_crossing_bounds(initial, expected):
    model = HLLMModel(torch.eye(4), vocab_size=4, d_model=4, n_heads=1, n_layers=1, learn_temperature=True)
    with torch.no_grad():
        model.logit_scale.fill_(initial)
    # Sampled softmax scores positives and negatives before a single backward.
    scores = model.score_items(torch.eye(4)) + model.score_items(torch.eye(4))
    scores.sum().backward()
    assert model.logit_scale.exp().item() == pytest.approx(expected)
    # Two passes over three non-padding unit vectors.
    assert model.logit_scale.grad.item() == pytest.approx(6 * expected)
