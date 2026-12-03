"""Independent, read-only ordinary-Dropout mask-evidence checks.

This module deliberately imports neither the training runner nor matched_dropout.
It recreates the specified keyed CPU Bernoulli experiment from trusted input
geometry, not from potentially corrupted saved shapes/seeds. It performs no
optimizer updates, file writes, network calls, or acceptance/launch marking.
This is one component of a future full artifact audit, NOT that audit itself.
"""
from __future__ import annotations

import hashlib
import math

import torch


PROBABILITIES = {"control": 0.0, "ordinary_dropout": 0.1}
RECORD_KEYS = {"layer", "shape", "seed", "p", "dropped", "elements",
               "keep_mask_sha256"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum,
            f"{name} must be an integer >= {minimum}")
    return value


def expected_relu_geometry(model_channels, input_shape, *, max_layer_elements=67108864):
    """Derive every ReLU name/shape from the unchanged standard UNet topology.

    That UNet concatenates transpose-convolution output with unpadded skips,
    so non-divisible image sizes are rejected instead of pretending they work.
    Allocation bounds are checked before any dense mask is materialized.
    """
    channels, shape = tuple(model_channels), tuple(input_shape)
    require(2 <= len(channels) <= 8, "Unsupported encoder depth")
    for channel in channels:
        integer(channel, "model channel", 1)
    require(len(shape) == 4, "Expected NCHW geometry")
    for size in shape:
        integer(size, "input dimension", 1)
    require(shape[1] == 1, "Ordinary Dropout study requires one input slice")
    integer(max_layer_elements, "allocation limit", 1)
    divisor = 2 ** (len(channels) - 1)
    require(shape[2] % divisor == shape[3] % divisor == 0,
            "Geometry incompatible with unpadded standard UNet skips")
    expected = []
    for index, width in enumerate(channels):
        size = [shape[0], width, shape[2] // (2 ** index), shape[3] // (2 ** index)]
        for relu in (2, 5):
            expected.append((f"encoders.{index}.{relu}", size.copy()))
    for index, encoder_index in enumerate(range(len(channels) - 2, -1, -1)):
        size = [shape[0], channels[encoder_index],
                shape[2] // (2 ** encoder_index), shape[3] // (2 ** encoder_index)]
        for relu in (2, 5):
            expected.append((f"decoders.{index}.{relu}", size.copy()))
    require(all(math.prod(size) <= max_layer_elements for _, size in expected),
            "Mask replay exceeds per-layer allocation limit")
    return expected


def verify_batch_masks(records, *, arm, seed, epoch, step, model_channels,
                       input_shape, max_layer_elements=67108864):
    """Recompute every saved layer's full mask, count, key and SHA256.

    Caller must separately verify immutable config/source/runtime/input bindings.
    Exact CPU torch RNG reproduction is same-runtime evidence, not a promise of
    cross-platform portability. Hash agreement does not prove correct weights,
    optimizer updates, or validation predictions: those need the full auditor.
    """
    require(arm in PROBABILITIES, "Unreviewed dropout arm")
    integer(seed, "seed")
    integer(epoch, "epoch", 1)
    integer(step, "step")
    specs = expected_relu_geometry(model_channels, input_shape,
                                  max_layer_elements=max_layer_elements)
    require(type(records) is list and len(records) == len(specs),
            "Incomplete dropout layer inventory")
    probability = PROBABILITIES[arm]
    total_elements = total_dropped = 0
    for record, (layer, shape) in zip(records, specs):
        require(type(record) is dict and set(record) == RECORD_KEYS,
                "Unexpected dropout record schema")
        require(record["layer"] == layer, "Reordered or substituted dropout layer")
        require(type(record["shape"]) is list
                and all(type(v) is int for v in record["shape"])
                and record["shape"] == shape, "Dropout activation geometry mismatch")
        for name in ("seed", "elements", "dropped"):
            integer(record[name], name)
        require(type(record["p"]) is float and record["p"] == probability,
                "Dropout probability differs from fixed arm")
        key = f"elva-elementwise-dropout-v1|{seed}|{epoch}|{step}|{layer}".encode()
        derived = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2 ** 63)
        require(record["seed"] == derived, "Dropout derived seed mismatch")
        count = math.prod(shape)
        require(record["elements"] == count and record["dropped"] <= count,
                "Dropout element accounting mismatch")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derived)
        keep = (torch.ones(shape, dtype=torch.bool, device="cpu") if probability == 0
                else torch.rand(shape, generator=generator, device="cpu") >= probability)
        dropped = count - int(keep.sum().item())
        digest = hashlib.sha256(keep.numpy().tobytes()).hexdigest()
        require(record["dropped"] == dropped, "Dropout dropped-count mismatch")
        require(type(record["keep_mask_sha256"]) is str
                and record["keep_mask_sha256"] == digest, "Dropout mask hash mismatch")
        total_elements += count
        total_dropped += dropped
    return {"status": "batch_mask_records_reproduced", "arm": arm,
            "epoch": epoch, "step": step, "layers": len(specs),
            "elements": total_elements, "dropped": total_dropped,
            "optimizer_updates_performed": 0, "acceptance_marker_written": False,
            "scope": "mask evidence only; full artifact audit still required"}
