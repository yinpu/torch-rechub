"""Verify HLLM gradients, optimizer offload, and distributed updates."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaModel

from torch_rechub.models.generative import HLLMModel
from torch_rechub.trainers import HLLMTrainer


def _model(seed=17):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=12, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    return HLLMModel.from_backbones(LlamaModel(config), LlamaModel(config), max_text_length=3)


def _batch():
    item_ids = torch.tensor([[0, 0, 0], [0, 1, 4], [0, 1, 5], [1, 8, 6], [1, 9, 7]])
    histories = torch.tensor([[0, 1, 2], [2, 3, 1]])
    labels = torch.tensor([[0, 2, 3], [3, 1, 4]])
    negatives = torch.tensor([1, 1, 4])
    return item_ids, histories, labels, negatives


def test_reencoding_and_cpu_offload_match_direct_training(tmp_path):
    model = _model()
    direct = copy.deepcopy(model)
    item_ids, histories, labels, negatives = _batch()
    trainer = HLLMTrainer(model, item_ids, item_ids.ne(0), item_batch_size=2, micro_batch_size=1, offload_directory=tmp_path)

    loss, count = trainer.backward(histories, labels, negatives)
    direct_loss = direct.compute_loss(item_ids[1:], item_ids[1:].ne(0), histories, labels, negatives)
    (direct_loss / count).backward()

    assert count == 5
    torch.testing.assert_close(torch.tensor(loss), direct_loss.detach())
    for (name, actual), (_, expected) in zip(model.named_parameters(), direct.named_parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=5e-4, atol=2e-5, msg=name)
    assert model.item_token.grad.norm() > 0
    assert model.user_llm.layers[0].self_attn.q_proj.weight.grad.norm() > 0

    reference = torch.optim.AdamW((p for p in direct.parameters() if p.requires_grad), lr=1e-4, weight_decay=0.01, fused=True)
    trainer.step()
    reference.step()
    for actual, expected in zip(model.parameters(), direct.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


def test_train_step_matches_backward_then_step():
    model_a = _model(23)
    model_b = copy.deepcopy(model_a)
    item_ids, histories, labels, negatives = _batch()
    trainer_a = HLLMTrainer(model_a, item_ids, item_ids.ne(0), item_batch_size=2, micro_batch_size=1)
    trainer_b = HLLMTrainer(model_b, item_ids, item_ids.ne(0), item_batch_size=2, micro_batch_size=1)

    loss_a, count_a = trainer_a.train_step(histories, labels, negatives)
    loss_b, count_b = trainer_b.backward(histories, labels, negatives)
    trainer_b.step()

    assert count_a == count_b == 5
    assert loss_a == pytest.approx(loss_b)
    for actual, expected in zip(model_a.parameters(), model_b.parameters()):
        torch.testing.assert_close(actual, expected)


def _train_steps(seed):
    model = _model(seed)
    item_ids, histories, labels, negatives = _batch()
    trainer = HLLMTrainer(model, item_ids, item_ids.ne(0), item_batch_size=2, micro_batch_size=1)
    losses = []
    for batch_size in (2, 1):
        loss, count = trainer.backward(histories[:batch_size], labels[:batch_size], negatives)
        losses.append(loss / count)
        trainer.step()
    return {"losses": torch.tensor(losses), "weights": model.state_dict()}


def _distributed_worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        # Different initial weights verify that the trainer synchronizes replicas.
        torch.save(_train_steps(17 + rank), directory / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required for the distributed CPU check")
def test_distributed_update_matches_single_process_with_uneven_and_empty_shards(tmp_path):
    expected = _train_steps(17)
    mp.spawn(_distributed_worker, args=(tmp_path,), nprocs=2)
    for rank in range(2):
        actual = torch.load(tmp_path / f"rank-{rank}.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=3e-6)


def test_hllm_trainer_context_manager_cleans_up_offload_file(tmp_path):
    model = _model(31)
    item_ids, histories, labels, negatives = _batch()
    expected_state = tmp_path / "exp_avg_sq.rank0"

    with HLLMTrainer(model, item_ids, item_ids.ne(0), item_batch_size=2, micro_batch_size=1, offload_directory=tmp_path) as trainer:
        assert expected_state.exists()
        trainer.train_step(histories, labels, negatives)

    assert not expected_state.exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_item_dropout_replay_matches_direct_gradients_and_preserves_rng(device):
    model = _model()
    config = copy.deepcopy(model.item_llm.config)
    config.attention_dropout = 0.3
    model.item_llm = LlamaModel(config)
    model.to(device).train()
    direct = copy.deepcopy(model)
    ids, histories, labels, negatives = [tensor.to(device) for tensor in _batch()]
    trainer = HLLMTrainer(model, ids, ids.ne(0), item_batch_size=2, micro_batch_size=2)
    torch.manual_seed(42)
    loss, count = trainer.backward(histories, labels, negatives)
    after = torch.get_rng_state()
    if device == "cuda":
        cuda_after = torch.cuda.get_rng_state()

    # Keep the same length-sorted chunks and random masks, but retain the full graph.
    torch.manual_seed(42)
    chunks = [direct.encode_items(tokens, mask) for _, tokens, mask in trainer._item_batches(torch.arange(1, 5))]
    vectors = torch.cat([torch.zeros(1, model.d_model, device=device), *chunks])
    states = direct.encode_users(vectors[histories], histories.ne(0))
    valid = labels.ne(0)
    reference = direct.sampled_loss(states[valid], vectors[labels[valid]], vectors[negatives])
    (reference / count).backward()
    assert loss == pytest.approx(reference.item())
    torch.testing.assert_close(after, torch.get_rng_state())
    if device == "cuda":
        torch.testing.assert_close(cuda_after, torch.cuda.get_rng_state())
    for (name, actual), (_, expected) in zip(model.named_parameters(), direct.named_parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=5e-4, atol=2e-5, msg=name)
