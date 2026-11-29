"""Process and output handling for benchmarks launched with torchrun."""

import os
from contextlib import contextmanager

import torch
import torch.distributed as dist


def distributed_requested():
    """Return whether torchrun launched multiple training processes."""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def world_size():
    """Return the number of active benchmark processes."""
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def is_primary():
    """Return whether this process owns benchmark outputs."""
    return world_size() == 1 or dist.get_rank() == 0


@contextmanager
def benchmark_device(device_name):
    """Select the local device and own the lifetime of a torchrun process group."""
    device = torch.device(device_name)
    if not distributed_requested():
        yield device
        return
    if not dist.is_available():
        raise RuntimeError("torchrun requires a PyTorch build with distributed support.")

    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    elif device.type == "cpu":
        dist.init_process_group("gloo")
    else:
        raise ValueError("Distributed benchmarks require CUDA or CPU devices.")
    try:
        yield device
    finally:
        dist.destroy_process_group()


def create_output_directory(path, *, exist_ok):
    """Create shared output on rank zero and propagate creation errors."""
    if world_size() == 1:
        path.mkdir(parents=True, exist_ok=exist_ok)
        return
    error = [None]
    if is_primary():
        try:
            path.mkdir(parents=True, exist_ok=exist_ok)
        except OSError as exc:
            error[0] = exc
    dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise error[0]


def supports_bf16(device):
    """Use one BF16 setting across all training ranks."""
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        supported = torch.cuda.is_bf16_supported()
    if world_size() > 1:
        capability = torch.tensor(supported, dtype=torch.int32, device=device)
        dist.all_reduce(capability, op=dist.ReduceOp.MIN)
        supported = bool(capability.item())
    return supported
