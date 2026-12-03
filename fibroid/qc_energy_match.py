"""Amplitude-matched (energy-scaled) partial perturbations for Stage-3B.

Downscales saved Stage-3A deltas to a common within-case/method RMS; never amplifies.
These remain PARTIAL HYPOTHETICAL PERTURBATIONS — not lesion removal or healthy tissue.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .qc_edits import assert_outside_mask_preserved, mean_abs_boundary_jump, require_finite

DOSES = (0.25, 0.5, 1.0)
E_STAR_MIN = 1e-6
RMS_RTOL = 1e-4
RMS_ATOL = 1e-7
ROLE_NAMES = ("lesion", "sham0", "sham1", "sham2")


def _require_finite_scalar(value: float, label: str) -> float:
    v = float(value)
    if not np.isfinite(v):
        raise RuntimeError(f"non-finite {label}: {value!r}")
    return v


def support_rms(delta: np.ndarray, support: np.ndarray) -> float:
    """RMS of delta within support, float64. Fails on empty/nonfinite/shape mismatch."""
    d = np.asarray(delta, dtype=np.float64)
    m = np.asarray(support, dtype=bool)
    if d.shape != m.shape:
        raise ValueError(f"delta/support shape mismatch: {d.shape} vs {m.shape}")
    require_finite(d, "support_rms.delta")
    if not m.any():
        raise RuntimeError("empty support refused for RMS")
    vals = d[m]
    if not np.isfinite(vals).all():
        raise RuntimeError("non-finite values inside support for RMS")
    return float(np.sqrt(np.mean(np.square(vals))))


def verify_perturbation_bundle(
    original: np.ndarray,
    edited_by_role: dict[str, np.ndarray],
    masks_by_role: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Verify equal areas, exterior preservation, finite values; return deltas and energies."""
    if set(edited_by_role) != set(ROLE_NAMES) or set(masks_by_role) != set(ROLE_NAMES):
        raise ValueError(f"expected roles {ROLE_NAMES}")
    orig = np.asarray(original, dtype=np.float32)
    require_finite(orig, "original")
    areas = {}
    deltas = {}
    energies = {}
    for role in ROLE_NAMES:
        edited = np.asarray(edited_by_role[role], dtype=np.float32)
        mask = np.asarray(masks_by_role[role], dtype=bool)
        require_finite(edited, f"{role}.edited")
        if edited.shape != orig.shape or mask.shape != orig.shape:
            raise ValueError(f"{role}: shape mismatch")
        if not mask.any():
            raise RuntimeError(f"{role}: empty mask refused")
        assert_outside_mask_preserved(orig, edited, mask)
        delta = edited.astype(np.float64) - orig.astype(np.float64)
        if np.max(np.abs(delta[~mask])) > 0:
            raise RuntimeError(f"{role}: nonzero delta outside support")
        areas[role] = int(mask.sum())
        deltas[role] = delta
        energies[role] = support_rms(delta, mask)
    area0 = areas["lesion"]
    if any(areas[r] != area0 for r in ROLE_NAMES):
        raise RuntimeError(f"unequal mask areas: {areas}")
    e_star = float(min(energies[r] for r in ROLE_NAMES))
    return {
        "deltas": deltas,
        "energies": energies,
        "areas": areas,
        "e_star": e_star,
        "uninformative": e_star <= E_STAR_MIN,
    }


def scale_factor(dose: float, e_star: float, e_j: float) -> float:
    """a * (E_star / E_j); refuses NaN/Inf; requires 0<=dose<=1 and 0<=E_star<=E_j."""
    a = _require_finite_scalar(dose, "dose")
    es = _require_finite_scalar(e_star, "E_star")
    ej = _require_finite_scalar(e_j, "E_j")
    if a < 0.0 or a > 1.0:
        raise RuntimeError(f"dose out of [0, 1]: {a}")
    if ej <= 0.0:
        raise RuntimeError(f"non-positive E_j refused: {ej}")
    if es < 0.0:
        raise RuntimeError(f"negative E_star refused: {es}")
    if es > ej + 1e-15:
        raise RuntimeError(f"E_star > E_j refused: {es} > {ej}")
    s = a * es / ej
    if not np.isfinite(s):
        raise RuntimeError(f"non-finite scale: {s}")
    if s > 1.0 + 1e-15:
        raise RuntimeError(f"amplifying scale refused: {s} > 1")
    return float(s)


def apply_scaled_perturbation(
    original: np.ndarray,
    delta: np.ndarray,
    support: np.ndarray,
    *,
    dose: float,
    e_star: float,
    e_j: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (edited_f32, delta_prime_f64, rounded_diff_f64, stats).

    ``delta_prime`` is the theoretical scaled delta; ``rounded_diff`` is the actual
    ``float32(edited) - float64(original)`` after float32 rounding.
    dose=0 → identity.
    """
    orig_f32 = np.asarray(original, dtype=np.float32)
    require_finite(orig_f32, "apply.original")
    d = np.asarray(delta, dtype=np.float64)
    m = np.asarray(support, dtype=bool)
    if d.shape != orig_f32.shape or m.shape != orig_f32.shape:
        raise ValueError(
            f"shape mismatch original/delta/support: {orig_f32.shape} / {d.shape} / {m.shape}"
        )
    require_finite(d, "apply.delta")
    a = _require_finite_scalar(dose, "dose")
    if a < 0.0 or a > 1.0:
        raise RuntimeError(f"dose out of [0, 1]: {a}")
    if not m.any() and a != 0.0:
        raise RuntimeError("empty support refused for nonzero dose")
    # Outside support of input delta must already be zero (caller/verify contract).
    if m.any() and np.max(np.abs(d[~m])) > 0:
        raise RuntimeError("input delta nonzero outside support")

    if a == 0.0:
        edited = orig_f32.copy()
        delta_prime = np.zeros_like(d)
        rounded_diff = edited.astype(np.float64) - orig_f32.astype(np.float64)
        if np.max(np.abs(rounded_diff)) > 0:
            raise RuntimeError("dose=0 identity failed")
        require_finite(edited, "apply.edited_f32")
        return edited, delta_prime, rounded_diff, {
            "dose": 0.0,
            "scale": 0.0,
            "e_j": float(e_j),
            "e_star": float(e_star),
            "target_rms": 0.0,
            "measured_rms": 0.0,
            "boundary_jump": mean_abs_boundary_jump(edited, m) if m.any() else 0.0,
            "identity": True,
            "label": "PARTIAL HYPOTHETICAL PERTURBATIONS",
        }

    scale = scale_factor(a, e_star, e_j)
    delta_prime = np.zeros_like(d)
    delta_prime[m] = scale * d[m]
    edited64 = orig_f32.astype(np.float64) + delta_prime
    require_finite(edited64, "apply.edited64")
    edited = edited64.astype(np.float32)
    require_finite(edited, "apply.edited_f32")
    assert_outside_mask_preserved(orig_f32, edited, m)
    # Actual rounded difference after float32 cast (may differ from theoretical delta_prime).
    rounded_diff = edited.astype(np.float64) - orig_f32.astype(np.float64)
    if np.max(np.abs(rounded_diff[~m])) > 0:
        raise RuntimeError("rounded diff nonzero outside support")
    measured = support_rms(rounded_diff, m)
    target = float(a) * float(e_star)
    stats = {
        "dose": float(a),
        "scale": scale,
        "e_j": float(e_j),
        "e_star": float(e_star),
        "target_rms": target,
        "measured_rms": measured,
        "boundary_jump": mean_abs_boundary_jump(edited, m),
        "identity": False,
        "label": "PARTIAL HYPOTHETICAL PERTURBATIONS",
    }
    return edited, delta_prime, rounded_diff, stats


def assert_matched_rms(
    measured: dict[str, float],
    *,
    target_rms: float,
    rtol: float = RMS_RTOL,
    atol: float = RMS_ATOL,
) -> float:
    """Fail closed on pairwise spread and on deviation from prescribed dose*E_star.

    Uses max-min pairwise range (not mean-centered checks, which can hide spread)
    plus each role vs ``target_rms = dose * E_star``.
    """
    if set(measured) != set(ROLE_NAMES):
        raise ValueError("measured RMS roles incomplete")
    target = _require_finite_scalar(target_rms, "target_rms")
    vals = [_require_finite_scalar(measured[r], f"measured_rms.{r}") for r in ROLE_NAMES]
    lo, hi = min(vals), max(vals)
    # Pairwise / range check: max-min must stay within tolerance of the larger magnitude.
    spread = hi - lo
    spread_tol = atol + rtol * max(abs(hi), abs(lo), abs(target))
    if spread > spread_tol:
        raise RuntimeError(
            f"matched RMS pairwise spread {spread} exceeds tol {spread_tol} "
            f"(min={lo}, max={hi}, rtol={rtol}, atol={atol})"
        )
    for role, v in zip(ROLE_NAMES, vals):
        if abs(v - target) > atol + rtol * max(abs(target), abs(v)):
            raise RuntimeError(
                f"measured RMS for {role}={v} != target dose*E_star={target} "
                f"(rtol={rtol}, atol={atol})"
            )
    return float(np.mean(vals))


def match_bundle_at_dose(
    original: np.ndarray,
    deltas: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    energies: dict[str, float],
    e_star: float,
    dose: float,
) -> dict[str, Any]:
    """Scale all four roles to dose*E_star; validate matched float32 RMS."""
    es = _require_finite_scalar(e_star, "E_star")
    if es <= E_STAR_MIN:
        raise RuntimeError("refusing to match uninformative E_star")
    a = _require_finite_scalar(dose, "dose")
    if a < 0.0 or a > 1.0:
        raise RuntimeError(f"dose out of [0, 1]: {a}")
    target = a * es
    edited = {}
    delta_primes = {}
    rounded_diffs = {}
    stats = {}
    measured = {}
    for role in ROLE_NAMES:
        if deltas[role].shape != masks[role].shape:
            raise ValueError(f"{role}: delta/mask shape mismatch")
        ed, dp, rd, st = apply_scaled_perturbation(
            original,
            deltas[role],
            masks[role],
            dose=a,
            e_star=es,
            e_j=energies[role],
        )
        edited[role] = ed
        delta_primes[role] = dp
        rounded_diffs[role] = rd
        stats[role] = st
        measured[role] = st["measured_rms"]
        if st["scale"] > 1.0 + 1e-15:
            raise RuntimeError("amplification leaked")
    matched = assert_matched_rms(measured, target_rms=target)
    return {
        "dose": float(a),
        "edited": edited,
        "delta_primes": delta_primes,
        "rounded_diffs": rounded_diffs,
        "stats": stats,
        "measured_rms": measured,
        "matched_rms": matched,
        "target_rms": target,
        "label": "PARTIAL HYPOTHETICAL PERTURBATIONS",
    }
