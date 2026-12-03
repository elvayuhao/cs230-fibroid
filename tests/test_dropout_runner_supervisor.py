"""Supervisor rejection regressions for the unfinished Cursor-owned runner.

Metadata/synthetic tests only; no real patients, network, GPU or launch.
These are intentionally independent of Cursor's leased test file.
"""
import copy

import pytest
import torch

from campaigns.elva_20261127 import dropout_runner as d
from fibroid.model import UNet
from fibroid.train_rsc5 import W0_EXPECTED_SHA256


SOURCE = "4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540"


def production_metadata():
    # This is only config metadata, never evidence that actual W0/cache exist.
    return dict(arm="control", fold=0, seed=0, matched_dropout_seed=0,
                additional_epochs=12, steps_per_epoch=291,
                batch_size=16, model_channels=[32, 64, 128, 256],
                lr=1e-4, weight_decay=1e-4, threshold=.5,
                slices=1, frozen_bn_running_stats=True, bn_affine_trainable=True,
                auxiliary_weight=0., test_pixels_loaded=0, sampling="slice_uniform_replacement",
                augmentation="paired-center-v2", w0_sha256=W0_EXPECTED_SHA256,
                source_sha256=SOURCE)


@pytest.mark.parametrize("key,value", [
    ("fold", 1), ("seed", 8), ("matched_dropout_seed", 9),
    ("threshold", .8), ("auxiliary_weight", .2),
    ("sampling", "lesion_balanced"), ("augmentation", "unreviewed"),
    ("source_sha256", "f" * 64),
])
def test_production_builder_rejects_wrong_fixed_protocol(key, value):
    base = production_metadata()
    base[key] = value
    with pytest.raises((ValueError, RuntimeError)):
        d.build_dropout_config(base, arm="control", fixture_mode="production")


def test_bad_parent_preflight_does_not_create_study_root(tmp_path):
    torch.set_num_threads(2)
    state = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    split = {"train": ["train"], "validation": ["val"], "test_not_loaded": ["test"]}
    overrides = dict(train_ids=["train"], validation_ids=["val"],
                     test_not_loaded=["test"], model_channels=[2, 4],
                     lr=1e-3, weight_decay=1e-4, additional_epochs=2, steps_per_epoch=2,
                         batch_size=2, seed=0, threshold=.5,
                         split_hash=d.p.validate_split(split),
                     initialization_sha256=d.parameter_digest(state))
    root = tmp_path / "must_not_exist"
    with pytest.raises((ValueError, RuntimeError)):
        d.run_dropout_pair(root, train_cases=[{"id": "train"}],
                           val_cases=[{"id": "val"}], w0_state=state,
                           parent_control_config={"arm": "control", "seed": 0,
                                                  "additional_epochs": 2},
                           parent_streams={}, fixture_mode="synthetic",
                           synthetic_overrides=overrides,
                           split=split)
    assert not root.exists(), "Full parent preflight must precede study mkdir"


def test_unmodified_production_metadata_can_be_built():
    cfg = d.build_dropout_config(production_metadata(), arm="control", fixture_mode="production")
    assert cfg["additional_epochs"] == 12
    assert "epochs" not in cfg


def test_production_batch_geometry_is_256_not_arbitrary():
    cfg = production_metadata()
    cfg["fixture_mode"] = "production"
    with pytest.raises((ValueError, RuntimeError)):
        d.assert_batch_geometry(torch.zeros(16, 1, 16, 16),
                                torch.zeros(16, 2, 16, 16), cfg)


def test_production_exposure_field_must_be_explicit_not_defaulted():
    cfg = production_metadata()
    cfg.pop("test_pixels_loaded")
    with pytest.raises((ValueError, RuntimeError)):
        d.build_dropout_config(cfg, arm="control", fixture_mode="production")


@pytest.mark.parametrize("kind", ["image_dtype", "label_value", "myoma_mismatch", "voxel_size"])
def test_actual_production_case_values_not_only_shape(kind):
    cfg = {**production_metadata(), "fixture_mode": "production"}
    case = dict(id="synthetic", image=torch.zeros(1, 256, 256),
                labels=torch.zeros(1, 256, 256, dtype=torch.uint8),
                myoma=torch.zeros(1, 256, 256, dtype=torch.bool), voxel_ml=.01)
    if kind == "image_dtype": case["image"] = case["image"].to(torch.int16)
    if kind == "label_value": case["labels"][0, 0, 0] = 7
    if kind == "myoma_mismatch": case["myoma"][0, 0, 0] = True
    if kind == "voxel_size": case["voxel_ml"] = float("nan")
    with pytest.raises((ValueError, RuntimeError)):
        d.assert_case_geometry([case], cfg, label="validation")


def test_production_preserves_existing_cache_label_inventory_including_four():
    # The frozen p.load_verified_data explicitly permits range(5); do not narrow
    # accepted anatomy labels while adding a regularizer-only comparison.
    cfg = {**production_metadata(), "fixture_mode": "production"}
    labels = torch.zeros(1, 256, 256, dtype=torch.uint8)
    labels[0, 0, :5] = torch.arange(5, dtype=torch.uint8)
    case = dict(id="synthetic", image=torch.zeros(1, 256, 256, dtype=torch.float16),
                labels=labels, myoma=labels == 3, voxel_ml=.01)
    d.assert_case_geometry([case], cfg, label="validation")
