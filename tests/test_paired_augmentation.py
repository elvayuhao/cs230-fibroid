"""V2 augmentation checks, independent of active v1 code and real patient data."""
import copy
import random

import numpy as np
import pytest
import torch

from fibroid.paired_augmentation import (paired_augment, assert_matched_center,
    tensor_digest, require_pinned_remote_cpu)


def fixture():
    g = torch.Generator().manual_seed(64)
    x = torch.randn(3, 5, 32, 32, generator=g)
    y = torch.zeros(3, 3, 32, 32)
    y[:, :, 9:15, 8:13] = 1
    return x, y


@pytest.mark.parametrize("seed", [0, 10000, 10001, 120290])
def test_exact_center_and_shared_relative_channel_pairing(seed):
    x, y = fixture()
    single, sy, a = paired_augment(x[:, 2:3], y, seed)
    three, ty, b = paired_augment(x[:, 1:4], y, seed)
    five, fy, c = paired_augment(x, y, seed)
    assert torch.equal(single, three[:, 1:2])
    assert torch.equal(three, five[:, 1:4])
    assert torch.equal(sy, ty) and torch.equal(ty, fy)
    assert torch.equal(sy[:, 0], sy[:, 1])
    assert_matched_center(a, b); assert_matched_center(a, c)
    assert a['full_augmented_input'] != c['full_augmented_input']
    assert c['relative_noise']['-1'] != c['relative_noise']['0']


def test_rng_isolation_no_input_mutation_and_logging_consumption():
    x, y = fixture(); orig_x, orig_y = x.clone(), y.clone()
    torch_before = torch.get_rng_state().clone()
    numpy_before = copy.deepcopy(np.random.get_state()); python_before = random.getstate()
    a, ay, ae = paired_augment(x, y, 9)
    assert torch.equal(torch_before, torch.get_rng_state())
    assert np.array_equal(numpy_before[1], np.random.get_state()[1])
    assert python_before == random.getstate()
    torch.randn(317); np.random.rand(13); random.random()
    b, by, be = paired_augment(x, y, 9)
    assert torch.equal(a, b) and torch.equal(ay, by) and ae == be
    assert torch.equal(x, orig_x) and torch.equal(y, orig_y)
    c, _, ce = paired_augment(x, y, 10)
    assert not torch.equal(a, c) and ae['center_noise'] != ce['center_noise']


def test_strict_pairing_checker_reports_first_difference():
    x, y = fixture(); _, _, record = paired_augment(x, y, 2)
    for key in ['raw_center', 'theta', 'center_noise', 'augmented_targets']:
        altered = copy.deepcopy(record); altered[key] = 'changed'
        with pytest.raises(AssertionError, match=key):
            assert_matched_center(record, altered)
    with pytest.raises(AssertionError, match='version'):
        assert_matched_center(record, {})


@pytest.mark.parametrize('failure', ['dtype', 'nan', 'channels', 'geometry', 'range'])
def test_invalid_inputs_fail_closed(failure):
    x, y = fixture()
    if failure == 'dtype': x = x.double()
    if failure == 'nan': x[0, 0, 0, 0] = float('nan')
    if failure == 'channels': x = x[:, :2]
    if failure == 'geometry': y = y[:, :, :16]
    if failure == 'range': y[0, 0, 0, 0] = 2
    with pytest.raises(ValueError): paired_augment(x, y, 0)


def test_tensor_digest_covers_shape_and_dtype():
    a = torch.zeros(2, 2)
    assert tensor_digest(a) != tensor_digest(a.reshape(1, 4))
    assert tensor_digest(a) != tensor_digest(a.double())


def test_remote_contract_fails_without_verified_dispatch(monkeypatch):
    import fibroid.paired_augmentation as p
    good = dict(machine='x86_64', capability_override='default', cpu_capability='NO AVX', torch_threads=4)
    monkeypatch.setattr(p, 'numerical_environment', lambda: good)
    assert require_pinned_remote_cpu() == good
    for key, value in [('machine','arm64'), ('capability_override',None),
                       ('cpu_capability','AVX2'), ('torch_threads',1)]:
        bad = {**good, key:value}
        monkeypatch.setattr(p, 'numerical_environment', lambda: bad)
        with pytest.raises(RuntimeError, match='CPU contract'):
            require_pinned_remote_cpu()
