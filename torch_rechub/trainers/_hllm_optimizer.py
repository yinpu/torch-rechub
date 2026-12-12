"""AdamW helpers for hierarchical HLLM training."""

from pathlib import Path

import torch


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
