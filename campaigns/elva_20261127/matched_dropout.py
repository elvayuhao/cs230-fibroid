"""Unlaunched matched ordinary-dropout primitive; no legacy source mutation.

Elementwise Bernoulli dropout after each standard UNet ReLU, with inverted
scaling. Masks are keyed per batch/layer and drawn using a private CPU RNG.
Hooks preserve every W0 parameter/buffer key. Evaluation is exactly unchanged.
This is NOT a production runner, a result, or authorization to launch a job.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math

import torch
from torch import nn

from fibroid.model import UNet


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def keyed_mask(shape, *, p, seed, epoch, step, layer):
    """Pure, reproducible bool keep mask; never consumes caller RNG."""
    if not isinstance(p, (float, int)) or isinstance(p, bool) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError("dropout p must be finite in [0, 1)")
    for value, name, minimum in ((seed, "seed", 0), (epoch, "epoch", 1), (step, "step", 0)):
        _integer(value, name, minimum)
    if not isinstance(layer, str) or not layer:
        raise ValueError("explicit layer identity required")
    shape = tuple(shape)
    if len(shape) != 4 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("positive NCHW shape required")
    key = f"elva-elementwise-dropout-v1|{seed}|{epoch}|{step}|{layer}".encode()
    derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(derived)
    keep = (torch.ones(shape, dtype=torch.bool) if p == 0 else
            torch.rand(shape, generator=generator, device="cpu") >= p)
    return keep, {"layer": layer, "shape": list(shape), "seed": derived,
                  "p": float(p), "dropped": int((~keep).sum()), "elements": keep.numel(),
                  "keep_mask_sha256": hashlib.sha256(keep.numpy().tobytes()).hexdigest()}


class MatchedDropout:
    """Scoped hooks on an unmodified standard UNet; control uses p=0.

    Every training forward must be enclosed in ``batch`` exactly once. The
    resulting records let a future artifact auditor independently replay masks.
    Frozen BN must still be enforced separately by the runner.
    """
    def __init__(self, model, *, p=0.1, seed=0):
        if type(model) is not UNet or model.variant != "standard":
            raise ValueError("exact standard UNet required; no combined interventions")
        keyed_mask((1, 1, 1, 1), p=p, seed=seed, epoch=1, step=0, layer="validation")
        if getattr(model, "_elva_matched_dropout", None) is not None:
            raise RuntimeError("model already has an active dropout controller")
        if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
            raise RuntimeError("pre-existing forward hooks are not supported")
        self.model, self.p, self.seed = model, float(p), seed
        self.layers = tuple((name, module) for name, module in model.named_modules() if isinstance(module, nn.ReLU))
        expected = 2 * (len(model.encoders) + len(model.decoders))
        if not self.layers or len(self.layers) != expected:
            raise ValueError("unexpected standard UNet ReLU inventory")
        self._handles, self._active, self._seen, self._closed = [], None, set(), False
        self.records = []
        # Plain attribute only: no parameter/buffer/module or state_dict change.
        model._elva_matched_dropout = self
        try:
            for name, module in self.layers:
                self._handles.append(module.register_forward_hook(self._hook(name)))
        except BaseException:
            self.close()
            raise

    def _hook(self, name):
        def apply(module, _inputs, output):
            if not self.model.training:
                return output
            if not module.training or self._active is None:
                raise RuntimeError("training dropout needs explicit batch context and consistent modes")
            if any(row["layer"] == name for row in self.records):
                raise RuntimeError("more than one training forward in dropout batch")
            if not output.is_floating_point() or output.ndim != 4 or not torch.isfinite(output).all():
                raise ValueError("finite NCHW activation required")
            epoch, step = self._active
            keep, record = keyed_mask(tuple(output.shape), p=self.p, seed=self.seed,
                                       epoch=epoch, step=step, layer=name)
            self.records.append(record)
            if self.p == 0:
                return output
            return output * keep.to(device=output.device, dtype=output.dtype) / (1 - self.p)
        return apply

    @contextmanager
    def batch(self, *, epoch, step):
        _integer(epoch, "epoch", 1); _integer(step, "step")
        if self._closed or self._active is not None or (epoch, step) in self._seen:
            raise RuntimeError("closed, nested or duplicate dropout batch")
        if not self.model.training:
            raise RuntimeError("batch context is training-only")
        self._active, self.records = (epoch, step), []
        self._seen.add((epoch, step))
        try:
            yield self.records
            if [row["layer"] for row in self.records] != [name for name, _ in self.layers]:
                raise RuntimeError("incomplete or reordered dropout layer coverage")
        finally:
            self._active = None

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if getattr(self.model, "_elva_matched_dropout", None) is self:
            delattr(self.model, "_elva_matched_dropout")
        self._active, self._closed = None, True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
