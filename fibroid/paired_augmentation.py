"""Isolated v2 augmentation and evidence helpers; not used by legacy training.

Equal center slices get exactly equal transforms/noise for 1/3/5 channels within
one pinned numerical environment. This is not a promise of cross-platform
bitwise portability. Future comparisons need a new matched control.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform

import numpy as np
import torch
import torch.nn.functional as F

VERSION = "paired-center-v2"


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(list(value.shape)).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def _generator(seed, purpose, offset=0):
    key = json.dumps([VERSION, int(seed), purpose, int(offset)]).encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63)
    return torch.Generator(device="cpu").manual_seed(value)


def paired_augment(images, targets, seed):
    """CPU float32 NCHW inputs; channels must be centered relative slices.

    Returns augmented images, jointly warped binary targets, and decomposed
    fingerprints. It does not use/change global CPU/CUDA/NumPy RNG state, mutate
    inputs, access files, or know training/validation membership.
    """
    if images.ndim != 4 or targets.ndim != 4:
        raise ValueError("NCHW tensors required")
    batch, channels, height, width = images.shape
    if channels not in (1, 3, 5) or batch < 1 or targets.shape[1] < 1:
        raise ValueError("Nonempty batch and 1/3/5 centered image channels required")
    if targets.shape[0] != batch or targets.shape[2:] != (height, width):
        raise ValueError("Image/target geometry mismatch")
    for tensor in (images, targets):
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32:
            raise ValueError("CPU float32 inputs required")
        if tensor.requires_grad or not torch.isfinite(tensor).all():
            raise ValueError("Finite, non-gradient data tensors required")
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("Targets must be in [0,1]")

    spatial = _generator(seed, "spatial")
    angle = (torch.rand(batch, generator=spatial) * 2 - 1) * math.radians(10)
    zoom = 1 + (torch.rand(batch, generator=spatial) * 2 - 1) * .1
    shift = (torch.rand(batch, 2, generator=spatial) * 2 - 1) * .1
    cosine, sine = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([torch.stack([cosine, -sine, shift[:, 0]], 1),
                         torch.stack([sine, cosine, shift[:, 1]], 1)], 1)
    # Always build the same one-channel grid, and warp each channel separately.
    grid = F.affine_grid(theta, [batch, 1, height, width], align_corners=False)
    photometric = _generator(seed, "photometric")
    contrast = 1 + (torch.rand(batch, 1, 1, 1, generator=photometric) * 2 - 1) * .15
    brightness = (torch.rand(batch, 1, 1, 1, generator=photometric) * 2 - 1) * .15
    outputs, noises = [], {}
    for channel in range(channels):
        offset = channel - channels // 2
        x = F.grid_sample(images[:, channel:channel+1].contiguous(), grid,
                          mode="bilinear", padding_mode="border", align_corners=False)
        noise = torch.randn(batch, 1, height, width,
                            generator=_generator(seed, "noise", offset)) * .03
        outputs.append(x * contrast + brightness + noise)
        noises[str(offset)] = tensor_digest(noise)
    augmented = torch.cat(outputs, dim=1)
    target = (F.grid_sample(targets, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False) > .5).float()
    center = channels // 2
    evidence = {
        "version": VERSION, "seed": int(seed), "channels": channels,
        "raw_center": tensor_digest(images[:, center:center+1]),
        "raw_targets": tensor_digest(targets), "theta": tensor_digest(theta),
        "contrast": tensor_digest(contrast), "brightness": tensor_digest(brightness),
        "center_noise": noises["0"], "relative_noise": noises,
        "augmented_center": tensor_digest(augmented[:, center:center+1]),
        "augmented_targets": tensor_digest(target),
        "full_augmented_input": tensor_digest(augmented),
    }
    return augmented, target, evidence


MATCHED_KEYS = ("version", "seed", "raw_center", "raw_targets", "theta",
                "contrast", "brightness", "center_noise", "augmented_center",
                "augmented_targets")


def assert_matched_center(left, right):
    """Do not compare full-input hashes when context channels intentionally differ."""
    for key in MATCHED_KEYS:
        if key not in left or key not in right or left[key] != right[key]:
            raise AssertionError(f"Paired center stream mismatch: {key}")


def numerical_environment():
    return {"torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "machine": platform.machine(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "capability_override": os.environ.get("ATEN_CPU_CAPABILITY"),
            "torch_threads": torch.get_num_threads(),
            "cuda_build": torch.version.cuda}


def require_pinned_remote_cpu():
    """New remote runner must set dispatch before importing torch, not mid-run."""
    env = numerical_environment()
    if (env["machine"] != "x86_64" or env["capability_override"] != "default"
            or env["cpu_capability"] != "NO AVX" or env["torch_threads"] != 4):
        raise RuntimeError("Paired remote CPU contract not established before import")
    return env
