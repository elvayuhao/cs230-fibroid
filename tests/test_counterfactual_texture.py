import numpy as np
import pytest
from scipy import ndimage

from campaigns.elva_20261127.counterfactual_texture import texture_transplant, IneligibleTextureEdit
from fibroid.qc_edits import binary_disk
from fibroid.qc_energy_match import verify_perturbation_bundle, match_bundle_at_dose, assert_matched_rms, ROLE_NAMES, DOSES


def fixture():
    image = np.random.default_rng(71).normal(.3, .05, (64, 64)).astype(np.float32)
    labels = np.ones((64, 64), dtype=np.uint8)
    masks = {}
    for role, (y, x) in zip(ROLE_NAMES, ((10, 10), (10, 40), (40, 10), (40, 40))):
        mask = np.zeros((64, 64), dtype=bool); mask[y:y+4, x:x+4] = True
        masks[role] = mask
    labels[masks["lesion"]] = 3; image[masks["lesion"]] += .5
    return image, labels, masks


def test_actual_texture_exterior_donor_clearance_and_determinism():
    image, labels, masks = fixture(); original = image.copy()
    for support in masks.values():
        edited, row = texture_transplant(image, labels, support)
        again, repeat = texture_transplant(image, labels, support)
        assert row == repeat; np.testing.assert_array_equal(edited, again)
        yy, xx = np.where(support); yy += row["dy"]; xx += row["dx"]
        assert np.all(labels[yy, xx] == 1)
        assert not ndimage.binary_dilation(labels == 3, structure=binary_disk(3))[yy, xx].any()
        assert not support[yy, xx].any()
        np.testing.assert_array_equal(edited[support], image[yy, xx])
        np.testing.assert_array_equal(edited[~support], image[~support])
        assert row["candidate_count"] > 0 and not row["donor_verified_healthy"]
    np.testing.assert_array_equal(image, original)


def test_all_roles_energy_matched_no_amplification():
    image, labels, masks = fixture()
    edits = {role: texture_transplant(image, labels, m)[0] for role, m in masks.items()}
    bundle = verify_perturbation_bundle(image, edits, masks)
    assert not bundle["uninformative"]
    for dose in DOSES:
        matched = match_bundle_at_dose(image, bundle["deltas"], masks, bundle["energies"], bundle["e_star"], dose)
        assert_matched_rms(matched["measured_rms"], target_rms=dose*bundle["e_star"])
        assert all(0 < row["scale"] <= 1 for row in matched["stats"].values())


def test_no_donor_no_fallback_to_background_or_lesion():
    image, labels, masks = fixture(); labels[:] = 0
    support = masks["lesion"]; labels[support] = 3
    with pytest.raises(IneligibleTextureEdit, match="insufficient"):
        texture_transplant(image, labels, support)
    labels[ndimage.binary_dilation(support, iterations=1) & ~support] = 1
    with pytest.raises(IneligibleTextureEdit, match="no nonoverlapping"):
        texture_transplant(image, labels, support)


@pytest.mark.parametrize("bad", ["nan", "dtype", "labels", "support", "empty", "edge", "background"])
def test_invalid_inputs_refused(bad):
    image, labels, masks = fixture(); support = masks["lesion"].copy()
    if bad == "nan": image[0, 0] = np.nan
    if bad == "dtype": image = image.astype(np.float64)
    if bad == "labels": labels[0, 0] = 9
    if bad == "support": support = support.astype(np.uint8)
    if bad == "empty": support[:] = False
    if bad == "edge": support[0, 1] = True
    if bad == "background": labels[support] = 0
    with pytest.raises(ValueError):
        texture_transplant(image, labels, support)
