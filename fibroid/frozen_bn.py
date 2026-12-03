"""Freeze BatchNorm running buffers while leaving affine parameters trainable.

Stage-2 mechanism control (see campaigns/elva_20261116/STAGE2_PLAN.md): all arms
keep W0 running_mean / running_var / num_batches_tracked throughout training and
evaluation. Affine weight/bias remain trainable.

``enforce`` only sets BN modules to eval (so running stats are used and not
updated). It never ``copy_``-repairs buffers: that would invalidate autograd
saved-buffer versions and hide drift. Call ``assert_unchanged`` to detect drift
before any optional repair. Resume rejects mismatched buffers instead of
silently replacing them.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

BN_RUNNING_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def is_bn_running_buffer_name(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in BN_RUNNING_SUFFIXES


def iter_batchnorm_modules(model: nn.Module) -> Iterable[nn.modules.batchnorm._BatchNorm]:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            yield module


def snapshot_bn_running_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: buf.detach().cpu().clone()
        for name, buf in model.named_buffers()
        if is_bn_running_buffer_name(name)
    }


def restore_bn_running_buffers(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Explicit repair only — never call between forward and backward."""
    with torch.no_grad():
        state = dict(model.named_buffers())
        for name, expected in snapshot.items():
            if name not in state:
                raise RuntimeError(f"missing BN buffer {name} while restoring frozen stats")
            state[name].copy_(expected.to(device=state[name].device, dtype=state[name].dtype))


def enforce_bn_eval_for_running_stats(model: nn.Module) -> None:
    """Keep BN modules in eval so running buffers are used and not updated.

    Affine parameters still receive gradients when the parent graph is trained.
    Call after every ``model.train()`` because train() recursively sets children.
    Does NOT rewrite buffer tensors.
    """
    for module in iter_batchnorm_modules(model):
        module.eval()


def assert_bn_running_buffers_equal(
    model: nn.Module, snapshot: dict[str, torch.Tensor], label: str = ""
) -> None:
    """Fail closed on drift. Does not repair."""
    current = snapshot_bn_running_buffers(model)
    prefix = f"{label} ".strip()
    prefix = f"{prefix} " if prefix else ""
    if current.keys() != snapshot.keys():
        raise RuntimeError(f"{prefix}BN buffer key mismatch")
    for name in snapshot:
        if not torch.equal(current[name], snapshot[name].cpu()):
            raise RuntimeError(f"{prefix}BN running buffer changed: {name}")


class FrozenBNRunningStats:
    """Snapshot W0 BN running buffers; enforce eval-only; assert never silently repairs."""

    def __init__(self, model: nn.Module):
        self.snapshot = snapshot_bn_running_buffers(model)
        enforce_bn_eval_for_running_stats(model)

    def enforce(self, model: nn.Module) -> None:
        """Set BN modules to eval only — no buffer copy_."""
        enforce_bn_eval_for_running_stats(model)

    def assert_unchanged(self, model: nn.Module, label: str = "") -> None:
        assert_bn_running_buffers_equal(model, self.snapshot, label=label)

    def reject_mismatch_on_resume(self, model: nn.Module) -> None:
        """Resume gate: refuse silent replacement of drifted BN running buffers."""
        assert_bn_running_buffers_equal(model, self.snapshot, label="resume")
        enforce_bn_eval_for_running_stats(model)
