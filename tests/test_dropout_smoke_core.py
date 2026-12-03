"""Real tiny CPU kernel tests, no MRI, network, cloud or launch approval."""
import copy
import json

import pytest
import torch

from campaigns.elva_20261127 import dropout_smoke_core as s
from campaigns.elva_20261127 import dropout_runner as r
from tests.test_dropout_runner import _fixture


@pytest.fixture
def fx(tmp_path):
    data = _fixture(tmp_path / 'fixture')
    data['configs'] = {arm: r.build_dropout_config(data['parent'], arm=arm,
        fixture_mode='synthetic', synthetic_overrides=data['overrides']) for arm in r.ARMS}
    return data


def run(root, fx, **changes):
    args = dict(train=fx['train'], val=fx['val'], initial=fx['initial'],
        configs=fx['configs'], parent_streams=fx['streams'], split=fx['split'],
        mode='synthetic', updates=2, device='cpu')
    args.update(changes)
    return s.profile_pair(root, **args)


def test_actual_paired_update_export_replay_and_reinference(tmp_path, fx):
    before = r.capture_full_rng()
    digest = r.parameter_digest(fx['initial'])
    result = run(tmp_path / 'profile', fx)
    assert result['mode'] == 'synthetic' and result['launch_approval'] is False
    assert result['network'] is False and result['smoke_weights_reused'] is False
    assert result['missing_worker_measurements']
    assert r.parameter_digest(fx['initial']) == digest
    assert torch.equal(before['torch'], r.capture_full_rng()['torch'])
    for arm, row in result['arms'].items():
        assert row['measured_updates'] == 2
        assert row['checkpoint_inspection']['optimizer_steps_per_parameter'] == 2
        assert row['output_audit']['maximum_reinference_error'] == 0
        assert row['output_audit']['decoded_montages'] == 2
        assert row['output_audit']['probability_volumes'] == 1
        assert row['update_seconds'] == max(row['update_observations_seconds']) > 0
        assert not (tmp_path / 'profile' / arm / 'best.pt').exists()
        assert not (tmp_path / 'profile' / arm / 'last.pt').exists()
        ck = torch.load(tmp_path / 'profile' / arm / 'smoke.pt', weights_only=False)
        assert ck['config']['fixture_mode'] == 'resource_smoke'
        assert ck['config']['execution'] == s.SMOKE_EXECUTION
        assert ck['config']['smoke_weights_reused'] is False
    assert fx['sentinel'].read_bytes() == b'TEST PIXELS MUST NEVER BE OPENED'


@pytest.mark.parametrize('changes', [
    {'updates': 0}, {'updates': 3}, {'updates': True},
    {'mode': 'production'}, {'mode': 'real_data'},
])
def test_bad_mode_budget_rejected_before_output(tmp_path, fx, changes):
    root = tmp_path / 'bad'
    with pytest.raises((ValueError, RuntimeError)):
        run(root, fx, **changes)
    assert not root.exists()


def test_no_overwrite(tmp_path, fx):
    root = tmp_path / 'old'
    root.mkdir()
    (root / 'preserve').write_text('user')
    with pytest.raises(ValueError, match='overwrite'):
        run(root, fx)
    assert (root / 'preserve').read_text() == 'user'


def test_unmatched_config_before_output(tmp_path, fx):
    cfg = copy.deepcopy(fx['configs'])
    cfg['ordinary_dropout']['lr'] *= 2
    with pytest.raises(ValueError, match='Unmatched'):
        run(tmp_path / 'bad', fx, configs=cfg)
    assert not (tmp_path / 'bad').exists()


def test_parent_corruption_preserved_as_failure(tmp_path, fx):
    streams = copy.deepcopy(fx['streams'])
    streams['1'][0]['gate_hash'] = 'corrupt'
    with pytest.raises(RuntimeError, match='stream mismatch'):
        run(tmp_path / 'bad', fx, parent_streams=streams)
    assert (tmp_path / 'bad' / 'FAILED.json').exists()
    assert not (tmp_path / 'bad' / 'KERNEL_PROFILE.json').exists()


def test_split_contamination_rejected_before_output(tmp_path, fx):
    split = copy.deepcopy(fx['split'])
    split['test_not_loaded'] = split['train']
    with pytest.raises((ValueError, RuntimeError)):
        run(tmp_path / 'bad', fx, split=split)
    assert not (tmp_path / 'bad').exists()


def test_saved_probability_corruption_rejected(tmp_path, fx, monkeypatch):
    export = s.export_qualitative
    def corrupt(out, val, report, phase):
        import numpy as np
        result = export(out, val, report, phase)
        np.savez_compressed(out / 'qualitative' / 'final' / 'val.npz',
                            probability=np.zeros((2, 16, 16), dtype=np.float32))
        return result
    monkeypatch.setattr(s, 'export_qualitative', corrupt)
    with pytest.raises(ValueError, match='probability changed'):
        run(tmp_path / 'bad', fx)
    assert json.loads((tmp_path / 'bad' / 'FAILED.json').read_text())['launch_approval'] is False


def test_no_optimizer_in_independent_replay(tmp_path, fx, monkeypatch):
    # The mask replay consumes input records but never constructs an optimizer.
    from campaigns.elva_20261127.matched_dropout import keyed_mask
    cfg = fx['configs']['control']
    images, _, record = next(s.p.batches(fx['train'], 1, 2, 1, 0, 2))
    rows = []
    for layer, shape in s.mask_audit.expected_relu_geometry(cfg['model_channels'], images.shape):
        _, row = keyed_mask(shape, p=0., seed=0, epoch=1, step=0, layer=layer)
        rows.append(row)
    saved = r.common_record(record)
    saved['dropout_mask_records'] = rows
    def forbidden(*args, **kwargs):
        raise AssertionError('optimizer construction in audit')
    monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    assert s.independent_replay(fx['train'], cfg, fx['streams'], [saved]) == 1
