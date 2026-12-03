"""Cheap negative-control image edits for Stage-3A training-only QC.

These are hypothetical local constructions (ring-median fill and Jacobi harmonic
smoothing), not learned/generative reconstructions and not verified healthy tissue.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from .data import MYOMA

UTERINE_WALL = 1
RING_RADIUS = 5
MIN_RING_PIXELS = 8
HARMONIC_ITERS = 200
EDIT_METHODS = ("ring_median", "harmonic")


def require_finite(array: np.ndarray, label: str) -> None:
    if not np.isfinite(array).all():
        raise RuntimeError(f"non-finite array: {label}")


def binary_disk(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (yy * yy + xx * xx) <= radius * radius


def touches_image_edge(mask: np.ndarray) -> bool:
    if mask.ndim != 2:
        raise ValueError("edit mask must be 2D")
    if not mask.any():
        return False
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def uterine_wall_ring(
    edit_mask: np.ndarray,
    label_slice: np.ndarray,
    *,
    ring_radius: int = RING_RADIUS,
    min_ring_pixels: int = MIN_RING_PIXELS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dilated ring around edit_mask restricted to uterine wall, excluding all myoma."""
    edit = np.asarray(edit_mask, dtype=bool)
    labels = np.asarray(label_slice)
    if edit.shape != labels.shape:
        raise ValueError("edit_mask/label_slice shape mismatch")
    dilated = ndimage.binary_dilation(edit, structure=binary_disk(ring_radius))
    ring = dilated & ~edit
    myoma = labels == MYOMA
    wall = labels == UTERINE_WALL
    valid = ring & wall & ~myoma
    n = int(valid.sum())
    stats = {
        "ring_radius": ring_radius,
        "n_ring_candidates": int(ring.sum()),
        "n_valid_wall_ring": n,
        "min_ring_pixels": min_ring_pixels,
        "ok": n >= min_ring_pixels,
    }
    if n < min_ring_pixels:
        raise RuntimeError(
            f"uterine-wall ring too small: {n} < {min_ring_pixels} "
            "(lesions excluded; background not substituted)"
        )
    return valid, stats


def ring_median_value(image: np.ndarray, ring_mask: np.ndarray) -> float:
    vals = np.asarray(image, dtype=np.float64)[ring_mask]
    if vals.size == 0:
        raise RuntimeError("empty ring for median")
    return float(np.median(vals))


def assert_outside_mask_preserved(original: np.ndarray, edited: np.ndarray, edit_mask: np.ndarray) -> None:
    outside = ~np.asarray(edit_mask, dtype=bool)
    if not np.array_equal(original[outside], edited[outside]):
        raise RuntimeError("pixels outside edit mask changed")


def apply_ring_median(
    image: np.ndarray,
    edit_mask: np.ndarray,
    label_slice: np.ndarray,
    *,
    ring_radius: int = RING_RADIUS,
    min_ring_pixels: int = MIN_RING_PIXELS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace only masked pixels with the median of the valid uterine-wall ring."""
    img = np.asarray(image, dtype=np.float32)
    edit = np.asarray(edit_mask, dtype=bool)
    require_finite(img, "ring_median.input")
    out = img.copy()
    if not edit.any():
        return out, {
            "method": "ring_median",
            "empty_edit": True,
            "median": None,
            "rms_edit_energy": 0.0,
            "n_edit": 0,
            "ring": {"ok": True, "n_valid_wall_ring": 0},
        }
    ring, ring_stats = uterine_wall_ring(
        edit, label_slice, ring_radius=ring_radius, min_ring_pixels=min_ring_pixels
    )
    median = ring_median_value(img, ring)
    out[edit] = np.float32(median)
    require_finite(out, "ring_median.output")
    assert_outside_mask_preserved(img, out, edit)
    delta = out.astype(np.float64) - img.astype(np.float64)
    stats = {
        "method": "ring_median",
        "empty_edit": False,
        "median": median,
        "n_edit": int(edit.sum()),
        "rms_edit_energy": float(np.sqrt(np.mean(np.square(delta[edit])))),
        "max_abs_edit": float(np.max(np.abs(delta[edit]))),
        "ring": ring_stats,
        "boundary_discontinuity": _boundary_discontinuity(img, out, edit),
    }
    return out, stats


def boundary_crossing_pairs(edit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Explicit horizontal/vertical neighbor pairs that cross the edit mask boundary.

    Returns (inside_coords, outside_coords) each of shape (N, 2) as (row, col).
    Opposing signed jumps cannot cancel because each pair contributes |Δ|.
    """
    edit = np.asarray(edit_mask, dtype=bool)
    parts_in: list[np.ndarray] = []
    parts_out: list[np.ndarray] = []

    left, right = edit[:, :-1], edit[:, 1:]
    m = left & ~right
    rs, cs = np.where(m)
    if rs.size:
        parts_in.append(np.stack([rs, cs], axis=1))
        parts_out.append(np.stack([rs, cs + 1], axis=1))
    m = right & ~left
    rs, cs = np.where(m)
    if rs.size:
        parts_in.append(np.stack([rs, cs + 1], axis=1))
        parts_out.append(np.stack([rs, cs], axis=1))

    up, down = edit[:-1, :], edit[1:, :]
    m = up & ~down
    rs, cs = np.where(m)
    if rs.size:
        parts_in.append(np.stack([rs, cs], axis=1))
        parts_out.append(np.stack([rs + 1, cs], axis=1))
    m = down & ~up
    rs, cs = np.where(m)
    if rs.size:
        parts_in.append(np.stack([rs + 1, cs], axis=1))
        parts_out.append(np.stack([rs, cs], axis=1))

    if not parts_in:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(parts_in, axis=0), np.concatenate(parts_out, axis=0)


def mean_abs_boundary_jump(image: np.ndarray, edit_mask: np.ndarray) -> float:
    """Mean absolute intensity difference over explicit crossing neighbor pairs."""
    inside, outside = boundary_crossing_pairs(edit_mask)
    if inside.shape[0] == 0:
        return 0.0
    img = np.asarray(image, dtype=np.float64)
    diffs = img[inside[:, 0], inside[:, 1]] - img[outside[:, 0], outside[:, 1]]
    return float(np.mean(np.abs(diffs)))


def _boundary_discontinuity(original: np.ndarray, edited: np.ndarray, edit_mask: np.ndarray) -> dict[str, float]:
    """Mean |adjacent| jump across mask-crossing H/V pairs before/after edit."""
    edit = np.asarray(edit_mask, dtype=bool)
    if not edit.any():
        return {"before": 0.0, "after": 0.0, "n_pairs": 0}
    inside, _outside = boundary_crossing_pairs(edit)
    return {
        "before": mean_abs_boundary_jump(original, edit),
        "after": mean_abs_boundary_jump(edited, edit),
        "n_pairs": int(inside.shape[0]),
    }


def apply_harmonic(
    image: np.ndarray,
    edit_mask: np.ndarray,
    label_slice: np.ndarray,
    *,
    n_iters: int = HARMONIC_ITERS,
    ring_radius: int = RING_RADIUS,
    min_ring_pixels: int = MIN_RING_PIXELS,
    reject_edge_touching: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Median-init masked region, then Jacobi 4-neighbor averaging with fixed exterior."""
    img = np.asarray(image, dtype=np.float32)
    edit = np.asarray(edit_mask, dtype=bool)
    require_finite(img, "harmonic.input")
    out = img.copy()
    if not edit.any():
        return out, {
            "method": "harmonic",
            "empty_edit": True,
            "median": None,
            "n_iters": 0,
            "rms_edit_energy": 0.0,
            "n_edit": 0,
            "ring": {"ok": True, "n_valid_wall_ring": 0},
        }
    if reject_edge_touching and touches_image_edge(edit):
        raise RuntimeError("harmonic edit region touches image edge; rejected")
    ring, ring_stats = uterine_wall_ring(
        edit, label_slice, ring_radius=ring_radius, min_ring_pixels=min_ring_pixels
    )
    median = ring_median_value(img, ring)
    work = img.astype(np.float64).copy()
    work[edit] = median
    # Jacobi: update only edit pixels; neighbors outside stay fixed boundary values.
    for _ in range(n_iters):
        padded = np.pad(work, 1, mode="edge")  # no wrap-around; edge clamp for indexing only
        up = padded[:-2, 1:-1]
        down = padded[2:, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]
        avg = 0.25 * (up + down + left + right)
        nxt = work.copy()
        nxt[edit] = avg[edit]
        work = nxt
    out = work.astype(np.float32)
    # Exact exterior preservation (Jacobi never wrote outside, but enforce).
    out[~edit] = img[~edit]
    require_finite(out, "harmonic.output")
    assert_outside_mask_preserved(img, out, edit)
    delta = out.astype(np.float64) - img.astype(np.float64)
    stats = {
        "method": "harmonic",
        "empty_edit": False,
        "median": median,
        "n_iters": n_iters,
        "n_edit": int(edit.sum()),
        "rms_edit_energy": float(np.sqrt(np.mean(np.square(delta[edit])))),
        "max_abs_edit": float(np.max(np.abs(delta[edit]))),
        "ring": ring_stats,
        "boundary_discontinuity": _boundary_discontinuity(img, out, edit),
        "edge_touching": False,
    }
    return out, stats


def apply_edit(
    method: str,
    image: np.ndarray,
    edit_mask: np.ndarray,
    label_slice: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, dict[str, Any]]:
    if method == "ring_median":
        return apply_ring_median(image, edit_mask, label_slice, **kwargs)
    if method == "harmonic":
        return apply_harmonic(image, edit_mask, label_slice, **kwargs)
    raise ValueError(f"unknown edit method {method!r}; choose from {EDIT_METHODS}")
