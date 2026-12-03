"""Deterministic training-only case and sham-mask selection for Stage-3A QC."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .data import META_FILE, MYOMA, load_meta, split_patients
from .experiment import split_hash
from .qc_edits import RING_RADIUS, UTERINE_WALL, binary_disk, touches_image_edge, uterine_wall_ring


def _stable_u32(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


EXPECTED_SPLIT_HASH = "2c2fbd385c44bd6b"
EXPECTED_FOLDS_SHA256 = "c5d025bf53c2dec8f0af4ac7a29b568616f795310a4606f7d7b2e08b33961a4b"
EXPECTED_N_TRAIN = 204
EXPECTED_N_VAL = 36
EXPECTED_N_TEST = 60
QC_SEED = 20261116
MAX_INSPECT = 24
MAX_ELIGIBLE = 12
MIN_ELIGIBLE = 8
MIN_COMPONENT_AREA = 8
MAX_COMPONENT_AREA = 256
SHAM_MYOMA_CLEARANCE = 3
N_SHAMS = 3


def assert_split_gate(meta: dict, *, fold: int = 0) -> tuple[list[str], list[str], list[str], str]:
    """Reproduce fold0/seed0 split; assert hash/sizes before any patient archive is opened."""
    train_ids, val_ids, test_ids = split_patients(meta, fold, exclude_irregular=False)
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise RuntimeError("split overlap detected")
    if len(train_ids) != EXPECTED_N_TRAIN or len(val_ids) != EXPECTED_N_VAL or len(test_ids) != EXPECTED_N_TEST:
        raise RuntimeError(
            f"unexpected split sizes {len(train_ids)}/{len(val_ids)}/{len(test_ids)}; "
            f"expected {EXPECTED_N_TRAIN}/{EXPECTED_N_VAL}/{EXPECTED_N_TEST}"
        )
    sh = split_hash(train_ids, val_ids, test_ids)
    if sh != EXPECTED_SPLIT_HASH:
        raise RuntimeError(f"split hash mismatch: {sh} != {EXPECTED_SPLIT_HASH}")
    return list(train_ids), list(val_ids), list(test_ids), sh


def reject_non_train_ids(patient_ids, train_ids, val_ids, test_ids) -> None:
    """Fail closed if any requested ID is val/test — call BEFORE reading NPZ files."""
    requested = set(patient_ids)
    forbidden = (set(val_ids) | set(test_ids)) & requested
    if forbidden:
        raise RuntimeError(f"refusing non-train patient IDs before file read: {sorted(forbidden)}")
    unknown = requested - set(train_ids)
    if unknown:
        raise RuntimeError(f"refusing unknown/non-train patient IDs before file read: {sorted(unknown)}")


def load_train_archive(cache_dir: Path, patient_id: str, *, train_ids, val_ids, test_ids) -> dict[str, Any]:
    """Load one train NPZ only after ID gate; returns full label mask (not myoma-only)."""
    reject_non_train_ids([patient_id], train_ids, val_ids, test_ids)
    path = Path(cache_dir) / f"{patient_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        image = np.asarray(data["image"])
        mask = np.asarray(data["mask"])
        voxel_ml = float(data["voxel_ml"]) if "voxel_ml" in data.files else float("nan")
    return {
        "id": patient_id,
        "path": str(path),
        "image": image,
        "mask": mask,
        "voxel_ml": voxel_ml,
    }


def list_myoma_components_2d(
    label_volume: np.ndarray,
    *,
    min_area: int = MIN_COMPONENT_AREA,
    max_area: int = MAX_COMPONENT_AREA,
) -> list[dict[str, Any]]:
    """Face-connected 2D myoma components within area bounds, sorted by (area, slice, id)."""
    labels = np.asarray(label_volume)
    comps: list[dict[str, Any]] = []
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)  # 4-connected
    for z in range(labels.shape[0]):
        myoma = labels[z] == MYOMA
        if not myoma.any():
            continue
        labeled, n = ndimage.label(myoma, structure=structure)
        for cid in range(1, n + 1):
            support = labeled == cid
            area = int(support.sum())
            if area < min_area or area > max_area:
                continue
            ys, xs = np.where(support)
            comps.append(
                {
                    "slice_index": int(z),
                    "component_id": int(cid),
                    "area": area,
                    "support": support,
                    "ys": ys.astype(np.int64),
                    "xs": xs.astype(np.int64),
                }
            )
    comps.sort(key=lambda c: (c["area"], c["slice_index"], c["component_id"]))
    return comps


def myoma_clearance_mask(label_slice: np.ndarray, clearance: int = SHAM_MYOMA_CLEARANCE) -> np.ndarray:
    myoma = np.asarray(label_slice) == MYOMA
    if clearance <= 0:
        return myoma
    return ndimage.binary_dilation(myoma, structure=binary_disk(clearance))


def translate_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray | None:
    """Translate without wrap/crop. Returns None if support would leave the image."""
    src = np.asarray(mask, dtype=bool)
    if not src.any():
        return np.zeros_like(src, dtype=bool)
    ys, xs = np.where(src)
    y2 = ys + dy
    x2 = xs + dx
    h, w = src.shape
    if y2.min() < 0 or x2.min() < 0 or y2.max() >= h or x2.max() >= w:
        return None
    out = np.zeros_like(src, dtype=bool)
    out[y2, x2] = True
    if int(out.sum()) != int(src.sum()):
        return None
    return out


def _coords_in_bounds(ys: np.ndarray, xs: np.ndarray, h: int, w: int) -> bool:
    return bool(ys.min() >= 0 and xs.min() >= 0 and ys.max() < h and xs.max() < w)


def _coords_touch_edge(ys: np.ndarray, xs: np.ndarray, h: int, w: int) -> bool:
    return bool((ys == 0).any() or (ys == h - 1).any() or (xs == 0).any() or (xs == w - 1).any())


def sham_coords_ok(
    ys: np.ndarray,
    xs: np.ndarray,
    *,
    wall: np.ndarray,
    forbidden: np.ndarray,
) -> bool:
    """True iff every translated support pixel is uterine wall and outside myoma clearance."""
    if ys.size == 0:
        return False
    if not bool(wall[ys, xs].all()):
        return False
    if bool(forbidden[ys, xs].any()):
        return False
    return True


def find_sham_translations(
    edit_mask: np.ndarray,
    label_slice: np.ndarray,
    *,
    n_shams: int = N_SHAMS,
    seed: int = QC_SEED,
    clearance: int = SHAM_MYOMA_CLEARANCE,
    patient_salt: str = "",
    require_sham_ring: bool = True,
) -> list[dict[str, Any]]:
    """Deterministically choose n distinct same-shape shams wholly in uterine wall.

    Precomputes wall/forbidden maps once. Candidate offsets are checked on support
    coordinates only; full boolean masks are built only for accepted candidates.
    Each accepted sham must also have a valid uterine-wall ring for edits.
    """
    edit = np.asarray(edit_mask, dtype=bool)
    labels = np.asarray(label_slice)
    h, w = edit.shape
    wall = labels == UTERINE_WALL
    forbidden = myoma_clearance_mask(labels, clearance)
    src_ys, src_xs = np.where(edit)
    if src_ys.size == 0:
        raise RuntimeError("empty edit mask cannot place shams")
    # Enumerate dy/dx relative to original; constrain by bbox fit then verify exact coords.
    dy_min, dy_max = -int(src_ys.min()), h - 1 - int(src_ys.max())
    dx_min, dx_max = -int(src_xs.min()), w - 1 - int(src_xs.max())
    offsets = [
        (dy, dx)
        for dy in range(dy_min, dy_max + 1)
        for dx in range(dx_min, dx_max + 1)
        if not (dy == 0 and dx == 0)
    ]
    rng = np.random.default_rng(np.random.SeedSequence([seed, _stable_u32(patient_salt)]))
    order = rng.permutation(len(offsets))
    chosen: list[dict[str, Any]] = []
    occupied = np.zeros_like(edit, dtype=bool)
    for idx in order:
        dy, dx = offsets[int(idx)]
        ys = src_ys + dy
        xs = src_xs + dx
        if not _coords_in_bounds(ys, xs, h, w):
            continue
        if ys.size != src_ys.size:
            continue
        if _coords_touch_edge(ys, xs, h, w):
            continue
        if not sham_coords_ok(ys, xs, wall=wall, forbidden=forbidden):
            continue
        if bool(occupied[ys, xs].any()):
            continue
        sham = np.zeros_like(edit, dtype=bool)
        sham[ys, xs] = True
        if int(sham.sum()) != int(edit.sum()):
            continue
        if np.array_equal(sham, edit):
            continue
        if require_sham_ring:
            try:
                uterine_wall_ring(sham, labels, ring_radius=RING_RADIUS)
            except RuntimeError:
                continue
        chosen.append({"dy": int(dy), "dx": int(dx), "support": sham, "area": int(sham.sum())})
        occupied[ys, xs] = True
        if len(chosen) >= n_shams:
            break
    if len(chosen) < n_shams:
        raise RuntimeError(f"found only {len(chosen)} sham sites; need {n_shams}")
    return chosen


def component_eligible_for_edits(
    support: np.ndarray,
    label_slice: np.ndarray,
    *,
    seed: int = QC_SEED,
    patient_salt: str = "",
) -> tuple[bool, str, list[dict[str, Any]] | None]:
    """Require wall ring + three ring-valid sham translations; never substitute background."""
    if touches_image_edge(support):
        return False, "edit_touches_image_edge", None
    try:
        uterine_wall_ring(support, label_slice, ring_radius=RING_RADIUS)
    except RuntimeError as exc:
        return False, f"ring_ineligible:{exc}", None
    try:
        shams = find_sham_translations(
            support, label_slice, seed=seed, patient_salt=patient_salt, require_sham_ring=True
        )
    except RuntimeError as exc:
        return False, f"sham_ineligible:{exc}", None
    return True, "ok", shams


def select_first_eligible_component(
    comps: list[dict[str, Any]],
    label_volume: np.ndarray,
    *,
    seed: int = QC_SEED,
    patient_salt: str = "",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Try components in sorted (area, slice, id) order; return first eligible + rejection log."""
    rejections: list[dict[str, Any]] = []
    for comp in comps:
        z = comp["slice_index"]
        ok, reason, shams = component_eligible_for_edits(
            comp["support"],
            label_volume[z],
            seed=seed,
            patient_salt=f"{patient_salt}|z{z}|c{comp['component_id']}",
        )
        entry = {
            "slice_index": z,
            "component_id": comp["component_id"],
            "area": comp["area"],
            "eligible": ok,
            "reason": reason,
        }
        if not ok:
            rejections.append(entry)
            continue
        return {
            **entry,
            "support": comp["support"],
            "shams": shams,
        }, rejections
    return None, rejections


def select_qc_cases(
    cache_dir: Path,
    *,
    max_inspect: int = MAX_INSPECT,
    max_eligible: int = MAX_ELIGIBLE,
    min_eligible: int = MIN_ELIGIBLE,
    seed: int = QC_SEED,
    fold: int = 0,
) -> dict[str, Any]:
    """Inspect first max_inspect sorted train IDs; stop at max_eligible eligible patients."""
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    train_ids, val_ids, test_ids, sh = assert_split_gate(meta, fold=fold)
    inspect_ids = sorted(train_ids)[:max_inspect]
    considered = []
    selected = []
    for pid in inspect_ids:
        if len(selected) >= max_eligible:
            break
        record: dict[str, Any] = {"id": pid, "eligible": False, "reason": None}
        try:
            reject_non_train_ids([pid], train_ids, val_ids, test_ids)
            arch = load_train_archive(cache_dir, pid, train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)
            comps = list_myoma_components_2d(arch["mask"])
            if not comps:
                record["reason"] = "no_component_in_area_bounds"
                considered.append(record)
                continue
            chosen, rejections = select_first_eligible_component(
                comps, arch["mask"], seed=seed, patient_salt=pid
            )
            record["n_candidate_components"] = len(comps)
            record["component_rejections"] = rejections
            if chosen is None:
                record["reason"] = "no_eligible_component"
                considered.append(record)
                continue
            record.update(
                {
                    "slice_index": chosen["slice_index"],
                    "component_id": chosen["component_id"],
                    "area": chosen["area"],
                    "eligible": True,
                    "reason": "selected",
                    "shams": [{"dy": s["dy"], "dx": s["dx"], "area": s["area"]} for s in chosen["shams"]],
                    "image_shape": list(arch["image"].shape),
                }
            )
            selected.append(
                {
                    **record,
                    "support": chosen["support"],
                    "sham_supports": [s["support"] for s in chosen["shams"]],
                    "slice_image": np.asarray(arch["image"][chosen["slice_index"]], dtype=np.float32),
                    "slice_labels": np.asarray(arch["mask"][chosen["slice_index"]]),
                }
            )
            considered.append({k: v for k, v in record.items()})
        except Exception as exc:  # noqa: BLE001 — log exclusion, continue selection
            record["reason"] = f"error:{exc}"
            considered.append(record)
    n_eligible = len(selected)
    return {
        "split_hash": sh,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "inspect_ids": inspect_ids,
        "max_inspect": max_inspect,
        "max_eligible": max_eligible,
        "min_eligible": min_eligible,
        "n_eligible": n_eligible,
        "feasible": n_eligible >= min_eligible,
        "feasibility_failure": n_eligible < min_eligible,
        "considered": considered,
        "selected": selected,
        "meta_file": str(cache_dir / META_FILE),
        "seed": seed,
        "note": "convenience QC subset; not representative/clinical small lesions",
    }
