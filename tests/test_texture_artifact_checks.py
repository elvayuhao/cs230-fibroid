import numpy as np
import pytest
from campaigns.elva_20261127.counterfactual_texture import texture_transplant
from campaigns.elva_20261127.audit_texture_diagnostic import verify_edit


@pytest.mark.parametrize("corruption", [None, "outside", "donor", "energy", "labels", "nan"])
def test_independent_pixel_reconstruction_rejects_corruption(corruption):
    original = np.random.default_rng(7).normal(size=(48, 48)).astype(np.float32)
    labels = np.ones((48, 48), dtype=np.uint8)
    mask = np.zeros_like(labels, dtype=bool); mask[20:24, 20:24] = True; labels[mask] = 3
    transplant, decision = texture_transplant(original, labels, mask)
    delta = transplant.astype(float)-original
    energy = float(np.sqrt(np.mean(delta[mask]**2)))
    target = energy/2; edited = (original.astype(float)+delta/2).astype(np.float32)
    if corruption == "outside": edited[0, 0] += 1
    if corruption == "donor": transplant[mask] += .1
    if corruption == "energy": target = energy*2
    if corruption == "labels": labels[:] = 3
    if corruption == "nan": edited[mask] = np.nan
    if corruption:
        with pytest.raises((RuntimeError, AssertionError)):
            verify_edit(original, labels, mask, transplant, edited, decision, target)
    else:
        assert verify_edit(original, labels, mask, transplant, edited, decision, target) == pytest.approx(target, rel=1e-5)
