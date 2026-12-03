"""Supervisor-owned synthetic adversarial data-preflight checks; no cloud."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_data as d


@pytest.fixture
def fixture(tmp_path):
    return d.build_synthetic_mean_teacher_baseline(tmp_path / 'fixture')


@pytest.mark.parametrize('which', ['evidence', 'cache', 'inventory'])
def test_production_rejects_alias_before_preflight(fixture, tmp_path, monkeypatch, which):
    paths = {'evidence': fixture['evidence_root'], 'cache': fixture['cache_root'],
             'inventory': fixture['parent_inventory_path']}
    alias = tmp_path / ('alias_' + which)
    alias.symlink_to(paths[which], target_is_directory=paths[which].is_dir())
    paths[which] = alias
    monkeypatch.setattr(d, 'PRODUCTION_EVIDENCE_ROOT', paths['evidence'])
    monkeypatch.setattr(d, 'PRODUCTION_CACHE_ROOT', paths['cache'])
    monkeypatch.setattr(d, 'PRODUCTION_PARENT_INVENTORY', paths['inventory'])
    def forbidden(*a, **kw):
        raise AssertionError('Alias reached lower-level loader')
    monkeypatch.setattr(d, 'mean_teacher_data_preflight', forbidden)
    with pytest.raises((RuntimeError, ValueError)):
        d.production_mean_teacher_data_preflight()


def test_within_root_symlink_rejected_before_hash_or_decode(fixture, monkeypatch):
    root = fixture['cache_root']
    first, second = fixture['labeled_ids'][:2]
    path = root / f'{first}.npz'
    path.unlink(); path.symlink_to(root / f'{second}.npz')
    # A path alias must fail independently of whether bytes happen to match.
    with pytest.raises((RuntimeError, ValueError)):
        d._safe_cache_path(root.resolve(), first)


def test_late_missing_unused_path_refused_before_any_patient_decode(fixture, monkeypatch):
    missing = fixture['cache_root'] / f"{fixture['unused_ids'][-1]}.npz"
    missing.unlink()
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(str(args[0]))
        raise AssertionError('Patient decoded before complete path preflight')
    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError)):
        d.mean_teacher_data_preflight_synthetic(fixture)
    assert not calls


def test_architecture_probe_preserves_rng(fixture):
    torch.manual_seed(9181)
    before = torch.get_rng_state().clone()
    bindings = fixture['bindings']
    d.load_random_initialization(
        fixture['evidence_root'] / 'results/random_initialization.pt',
        expected_file_sha=bindings['file_sha256']['results/random_initialization.pt'],
        expected_tensor_sha=bindings['model_tensor_sha256'], model_channels=[2, 4])
    assert torch.equal(before, torch.get_rng_state())


def test_all_unused_access_proof_contains_path_and_two_hashes(fixture):
    result = d.mean_teacher_data_preflight_synthetic(fixture)
    rows = [row for row in result['access_proof']['records']
            if row['role'] == 'unused_train_image_only']
    assert len(rows) == 153
    for row in rows:
        assert Path(row['path']) == fixture['cache_root'] / (row['patient'] + '.npz')
        assert row['archive_sha256_before'] == row['archive_sha256_after']
        assert row['decoded_keys'] == ['image']


def test_invalid_labeled_role_rejected_before_decode(fixture, monkeypatch):
    import json
    payload = json.loads(fixture['parent_inventory_path'].read_text())
    inv = {row['patient']: row for row in payload['files']}
    def forbidden(*args, **kwargs):
        raise AssertionError('Invalid role reached patient decode')
    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises((RuntimeError, ValueError)):
        d.load_labeled_cases_strict(fixture['cache_root'], fixture['split']['validation'],
                                    inv, role='typo', access_log=[])
