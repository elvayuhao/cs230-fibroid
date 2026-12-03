"""Read-only tensor/AdamW audit component for the unlaunched Dropout study.

No runner imports, optimizer construction/updates, file writes, or acceptance
marker. Caller must bind actual original-W0/source/config/files independently.
This does not replace mask/input replay or saved-prediction re-inference.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

import numpy as np
import torch

from fibroid.model import UNet


BN_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid integer {name}")
    return value


def canonical(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def tensor_state_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(canonical([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _finite_tensor(value, expected, label):
    require(type(value) is torch.Tensor, f"Missing tensor: {label}")
    require(value.shape == expected.shape and value.dtype == expected.dtype,
            f"Tensor shape/dtype mismatch: {label}")
    require(bool(torch.isfinite(value).all()), f"Nonfinite tensor: {label}")


def _rng_structure(rng, *, require_cuda):
    require(type(rng) is dict and {"torch", "numpy", "python"} <= set(rng),
            "Incomplete checkpoint RNG evidence")
    state = rng["torch"]
    require(type(state) is torch.Tensor and state.dtype == torch.uint8
            and state.ndim == 1 and state.numel() > 0, "Invalid torch RNG state")
    # Private validators never restore the process-global generators.
    try:
        torch.Generator(device="cpu").set_state(state.cpu())
        random.Random().setstate(rng["python"])
        np.random.RandomState(0).set_state(rng["numpy"])
    except Exception as exc:
        raise ValueError("Malformed saved RNG state") from exc
    cuda = rng.get("cuda")
    require(not require_cuda or isinstance(cuda, (tuple, list)) and len(cuda) > 0,
            "Missing CUDA RNG evidence")
    if cuda is not None:
        require(isinstance(cuda, (tuple, list)), "Invalid CUDA RNG list")
        for value in cuda:
            require(type(value) is torch.Tensor and value.dtype == torch.uint8
                    and value.ndim == 1 and value.numel() > 0, "Invalid CUDA RNG tensor")


def inspect_checkpoint(payload, *, initial_state, expected_config, expected_epoch,
                       expected_best_epoch, expected_best_dice, expected_stream_sha256):
    """Inspect one in-memory payload against externally trusted expectations.

    Fixed study/parent/source/cache validation belongs to the full auditor. The
    config argument must not be copied from the checkpoint being checked.
    CUDA RNG is structurally checked on CPU, not restored on a CUDA device.
    """
    integer(expected_epoch, "expected epoch")
    integer(expected_best_epoch, "best epoch")
    steps = integer(expected_config["steps_per_epoch"], "steps per epoch", 1)
    require("epochs" not in expected_config, "Use archived additional_epochs schema only")
    epochs = integer(expected_config["additional_epochs"], "additional epochs", 1)
    require(expected_epoch <= epochs and expected_best_epoch <= expected_epoch,
            "Impossible checkpoint epoch selection")
    require(type(expected_best_dice) in (float, int) and math.isfinite(expected_best_dice)
            and 0 <= expected_best_dice <= 1, "Invalid best Dice")
    require(type(payload) is dict, "Checkpoint mapping required")
    require(canonical(payload["config"]) == canonical(expected_config),
            "Checkpoint config differs from trusted config")
    for key, expected in (("epoch", expected_epoch), ("next_epoch", expected_epoch + 1),
                          ("best_epoch", expected_best_epoch),
                          ("completed_updates", expected_epoch * steps)):
        require(type(payload[key]) is int and payload[key] == expected, f"Checkpoint {key} mismatch")
    require(type(payload["best_dice"]) in (float, int)
            and math.isfinite(payload["best_dice"])
            and abs(payload["best_dice"] - expected_best_dice) < 1e-12,
            "Checkpoint best metric mismatch")
    if expected_epoch == 0:
        require(expected_stream_sha256 is None, "Epoch zero has no training stream")
    else:
        require(type(expected_stream_sha256) is str and len(expected_stream_sha256) == 64
                and all(c in "0123456789abcdef" for c in expected_stream_sha256),
                "Expected verified actual stream digest")
    require(payload["stream_sha256"] == expected_stream_sha256,
            "Checkpoint actual-input stream binding mismatch")
    require(payload["dropout_p"] == expected_config["dropout_p"]
            and payload["matched_dropout_seed"] == expected_config["matched_dropout_seed"],
            "Checkpoint dropout identity mismatch")

    # Reconstruct architecture inventory only, without affecting global RNG or
    # using/creating an optimizer. All parameter state IDs must follow this order.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        architecture = UNet(1, channels=tuple(expected_config["model_channels"]),
                            variant="standard").float()
    architecture_state = architecture.state_dict()
    parameter_names = [name for name, _ in architecture.named_parameters()]
    buffers = {name for name in architecture_state if name.rsplit(".", 1)[-1] in BN_SUFFIXES}
    require(set(initial_state) == set(architecture_state) == set(payload["model"]),
            "Checkpoint model/original initialization inventory mismatch")
    require(set(payload["frozen_bn"]) == buffers, "Incomplete frozen BN inventory")
    changed = 0
    for name, reference in initial_state.items():
        _finite_tensor(reference, architecture_state[name], "original:" + name)
        actual = payload["model"][name]
        _finite_tensor(actual, reference, name)
        if name in buffers:
            _finite_tensor(payload["frozen_bn"][name], reference, "frozen:" + name)
            require(torch.equal(actual.cpu(), reference.cpu())
                    and torch.equal(payload["frozen_bn"][name].cpu(), reference.cpu()),
                    "Frozen BN buffer changed: " + name)
        else:
            changed += int(not torch.equal(actual.cpu(), reference.cpu()))
    require((changed == 0) if expected_epoch == 0 else (changed > 0),
            "Epoch-zero or trained-weight identity mismatch")

    optimizer = payload["optimizer"]
    require(type(optimizer) is dict and set(optimizer) == {"state", "param_groups"},
            "Unexpected optimizer payload schema")
    groups, states = optimizer["param_groups"], optimizer["state"]
    require(type(groups) is list and len(groups) == 1, "Exactly one AdamW parameter group required")
    group = groups[0]
    ids = list(range(len(parameter_names)))
    require(type(group["params"]) is list and all(type(v) is int for v in group["params"])
            and group["params"] == ids, "Optimizer parameter order/inventory mismatch")
    require(group["lr"] == expected_config["lr"]
            and group["weight_decay"] == expected_config["weight_decay"]
            and tuple(group["betas"]) == (.9, .999) and group["eps"] == 1e-8,
            "Unexpected AdamW hyperparameters")
    for field in ("amsgrad", "maximize", "capturable", "differentiable"):
        require(group.get(field) is False, "Unexpected AdamW flag: " + field)
    require(group.get("foreach") in (None, False) and group.get("fused") in (None, False),
            "Unreviewed AdamW backend option")
    require(type(states) is dict and all(type(k) is int for k in states),
            "Invalid optimizer state IDs")
    require(set(states) == (set(ids) if expected_epoch else set()),
            "Incomplete AdamW state coverage")
    for identifier, name in enumerate(parameter_names):
        if expected_epoch == 0:
            break
        item = states[identifier]
        require(set(item) == {"step", "exp_avg", "exp_avg_sq"}, "Unexpected AdamW state schema")
        count = item["step"]
        require(type(count) is torch.Tensor and count.numel() == 1
                and count.ndim == 0 and bool(torch.isfinite(count))
                and float(count) == expected_epoch * steps,
                "Nonfinite, fractional or wrong actual optimizer step")
        _finite_tensor(item["exp_avg"], initial_state[name], "AdamW mean:" + name)
        _finite_tensor(item["exp_avg_sq"], initial_state[name], "AdamW variance:" + name)
        require(bool((item["exp_avg_sq"] >= 0).all()), "Negative AdamW second moment")
    _rng_structure(payload["rng"], require_cuda=bool(expected_config.get("compute", {}).get("gpu")))
    return {"status": "checkpoint_tensors_and_optimizer_checked", "epoch": expected_epoch,
            "optimizer_steps_per_parameter": expected_epoch * steps,
            "parameter_states": len(states), "frozen_bn_buffers": len(buffers),
            "changed_parameter_tensors": changed,
            "model_sha256": tensor_state_sha256(payload["model"]),
            "optimizer_updates_performed_by_auditor": 0,
            "acceptance_marker_written": False,
            "scope": "checkpoint only; full data/mask/prediction artifact audit still required"}
