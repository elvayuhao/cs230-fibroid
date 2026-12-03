"""TRAIN-only same-image wall-texture transplant feasibility primitive.

Copies real annotated wall texture, never invents a healthy-tissue reference.
Donor selection uses image/annotation context only, not model scores. Both lesion
and translated sham supports must pass the same rules before energy matching.
This module cannot authorize protected suppression or establish causal validity.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from fibroid.qc_edits import binary_disk, mean_abs_boundary_jump


class IneligibleTextureEdit(ValueError):
    """A planned support lacks a sufficiently controlled donor; do not fallback."""


def texture_transplant(image, labels, support, *, ring_radius=5, clearance=3, min_ring=8):
    image, labels, support = np.asarray(image), np.asarray(labels), np.asarray(support)
    if (image.ndim != 2 or image.dtype != np.float32 or labels.shape != image.shape
            or support.shape != image.shape or support.dtype != np.bool_
            or not np.isfinite(image).all() or not np.isfinite(labels).all()
            or not set(np.unique(labels)).issubset(range(5))):
        raise ValueError("finite float32 image, UMD labels and bool support on identical 2D grid required")
    for name, value, minimum in (("ring_radius", ring_radius, 1), ("clearance", clearance, 0), ("min_ring", min_ring, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"invalid {name}")
    if not support.any() or support[0].any() or support[-1].any() or support[:, 0].any() or support[:, -1].any():
        raise IneligibleTextureEdit("empty or image-edge support")
    if not np.all(np.isin(labels[support], [1, 3])):
        raise IneligibleTextureEdit("support must be annotated wall or myoma")
    ring = ndimage.binary_dilation(support, structure=binary_disk(ring_radius)) & ~support & (labels == 1)
    if int(ring.sum()) < min_ring:
        raise IneligibleTextureEdit("insufficient annotated-wall context ring")
    allowed = labels == 1
    forbidden = ndimage.binary_dilation(labels == 3, structure=binary_disk(clearance))
    allowed &= ~forbidden
    sy, sx = np.where(support); ry, rx = np.where(ring)
    y0, x0 = min(sy.min(), ry.min()), min(sx.min(), rx.min())
    sy, sx, ry, rx = sy-y0, sx-x0, ry-y0, rx-x0
    height, width = max(sy.max(), ry.max())+1, max(sx.max(), rx.max())+1
    cy, cx = np.indices((image.shape[0]-height+1, image.shape[1]-width+1))
    candidates = np.stack((cy.ravel(), cx.ravel()), axis=1)
    survivors = []
    target_context = image[ring].astype(np.float64)
    # Bounded chunks avoid allocating all candidate x pixel tensors at once.
    for chunk in np.array_split(candidates, max(1, (len(candidates)+1023)//1024)):
        yy, xx = chunk[:, 0, None], chunk[:, 1, None]
        valid = (allowed[yy+sy, xx+sx].all(1) & allowed[yy+ry, xx+rx].all(1)
                 & ~support[yy+sy, xx+sx].any(1) & ~support[yy+ry, xx+rx].any(1))
        chunk = chunk[valid]
        if not len(chunk):
            continue
        context = image[chunk[:, 0, None]+ry, chunk[:, 1, None]+rx].astype(np.float64)
        score = np.abs(context-target_context).mean(1)
        for (y, x), error in zip(chunk, score):
            survivors.append((float(error), int((y-y0)**2+(x-x0)**2), int(y), int(x)))
    if not survivors:
        raise IneligibleTextureEdit("no nonoverlapping wall-only context-matched donor with lesion clearance")
    error, distance, dy0, dx0 = min(survivors)
    donor_y, donor_x = dy0+sy, dx0+sx
    edited = image.copy()
    edited[support] = image[donor_y, donor_x]
    if not np.array_equal(edited[~support], image[~support]):
        raise RuntimeError("non-support pixels changed")
    return edited, {
        "method": "same_image_wall_texture_translation_v1",
        "dy": int(dy0-y0), "dx": int(dx0-x0), "candidate_count": len(survivors),
        "context_mae": error, "distance_squared": distance,
        "support_area": int(support.sum()), "ring_pixels": int(ring.sum()),
        "ring_radius": ring_radius, "lesion_clearance": clearance, "min_ring": min_ring,
        "boundary_before": mean_abs_boundary_jump(image, support),
        "boundary_after": mean_abs_boundary_jump(edited, support),
        "donor_verified_healthy": False, "model_guided_selection": False,
        "warning": "Annotated wall texture transplant; not verified healthy tissue or causal lesion removal",
    }
