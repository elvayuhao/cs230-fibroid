"""Config hash must capture AMP, aug, schedule, dirty/source, data, W0 digest."""

from pathlib import Path

import torch

from fibroid.experiment import (
    dirty_diff_hash,
    experiment_config,
    experiment_id,
    file_sha256,
    stable_hash,
)


def test_config_hash_changes_with_amp_and_aug_and_schedule(tmp_path):
    w0 = tmp_path / "w0.pt"
    torch.save({"model": {}}, w0)
    base = dict(
        method="standard",
        slices=1,
        fold=0,
        seed=0,
        epochs=10,
        batch_size=16,
        lr=1e-3,
        weight_decay=1e-4,
        suppress="none",
        suppress_ratio=0.25,
        suppress_schedule={"type": "constant"},
        warm_start=str(w0),
        warm_start_sha256=file_sha256(w0),
        additional_epochs=10,
        exclude_irregular=False,
        dropblock_keep_prob=0.9,
        dropblock_size=7,
        skip_drop_prob=0.25,
        dropout_p=0.1,
        run_type="train",
        split_ids_hash="splitA",
        folds_hash="foldsA",
        dataset_hash="dataA",
        amp=False,
        no_augment=False,
        source_commit="abc",
        training_commit="def",
        dirty_hash="dirty0",
    )
    a = experiment_config(**base)
    b = experiment_config(**{**base, "amp": True})
    c = experiment_config(**{**base, "no_augment": True})
    d = experiment_config(**{**base, "suppress_schedule": {"type": "warmup", "warmup_epochs": 2}})
    e = experiment_config(**{**base, "dirty_hash": "dirty1"})
    f = experiment_config(**{**base, "dataset_hash": "dataB"})
    g = experiment_config(**{**base, "folds_hash": "foldsB"})
    # Different W0 bytes
    w1 = tmp_path / "w1.pt"
    torch.save({"model": {"x": 1}}, w1)
    h = experiment_config(**{**base, "warm_start": str(w1), "warm_start_sha256": file_sha256(w1)})

    ids = [experiment_id(x) for x in (a, b, c, d, e, f, g, h)]
    assert len(set(ids)) == len(ids)
    assert "amp" in a and a["warm_start_sha256"] == file_sha256(w0)
    assert dirty_diff_hash()  # smoke: callable in this repo


def test_file_sha256_stable(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello")
    assert file_sha256(p) == file_sha256(p)
    assert file_sha256(p) != file_sha256(None)
