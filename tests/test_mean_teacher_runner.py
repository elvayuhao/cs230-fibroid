"""Synthetic local tests for mean_teacher_runner. No real patients, W&B or Modal."""
import copy
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import efficiency_runner as eff
from campaigns.elva_20261127 import mean_teacher_core as mt
from campaigns.elva_20261127 import mean_teacher_runner as mtr
from fibroid.model import UNet


class BusySink(mtr.NullSink):
    def log(self, row):
        # Logging may consume Torch/NumPy/Python RNG; runner must isolate it.
        torch.rand(8)
        np.random.random(8)
        random.random()


def _snapshot(root):
    return {p: p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}


def _case(pid, seed, depth=2, size=16):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(depth, size, size, generator=g)
    labels = torch.zeros(depth, size, size, dtype=torch.uint8)
    labels[:, 5:10, 6:11] = 3
    return {
        'id': pid,
        'image': image,
        'labels': labels,
        'myoma': labels == 3,
        'voxel_ml': 0.01,
    }


def _unlabeled_only(case):
    return {'id': case['id'], 'image': case['image'].clone()}


def fixture(arm='mean_teacher', consistency_max_weight=1.0):
    torch.manual_seed(91)
    train = [_case('train', 1)]
    val = [_case('val', 2)]
    unused = [_case('unused', 3)]
    unlabeled = [_unlabeled_only(unused[0])]
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    cfg = {
        'arm': arm,
        'train_ids': ['train'],
        'validation_ids': ['val'],
        'test_not_loaded': ['test'],
        'unused_training_ids': ['unused'],
        'pretrained': False,
        'initialization': 'random',
        'initialization_sha256': mtr.parameter_digest(initial),
        'seed': 0,
        'model_channels': [2, 4],
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'epochs': 2,
        'batch_size': 2,
        'steps_per_epoch': 2,
        'consistency_max_weight': consistency_max_weight,
        'consistency_ramp_epochs': 3,
        'confidence': 0.8,
        'ema_decay': 0.999,
        'noise_std': 0.03,
        'threshold': 0.5,
        'primary_endpoint': 'final_student',
        'bn_mode': mtr.PRODUCTION_DEFAULTS['bn_mode'],
    }
    return train, val, unlabeled, initial, cfg


def test_consistency_weight_ramp_before_update():
    steps = 291
    assert mtr.consistency_weight(0, steps) == 0.0
    assert mtr.consistency_weight(1, steps) == pytest.approx(1 / (3 * steps))
    assert mtr.consistency_weight(3 * steps, steps) == 1.0
    assert mtr.consistency_weight(3 * steps + 10, steps) == 1.0
    assert mtr.consistency_weight(3, 2, max_weight=0.5, ramp_epochs=3) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        mtr.consistency_weight(-1, steps)


def test_actual_optimizer_backprop_mean_teacher(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    out = tmp_path / 'mt'
    result = mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink)
    assert result['status'] == 'complete'
    assert result['completed_updates'] == 4
    assert result['test_pixels_loaded'] == 0
    assert result['primary_endpoint'] == 'final_student'
    assert result['compute_disclosure']['unlabeled_student_forwards'] == 4
    assert result['compute_disclosure']['unlabeled_teacher_forwards'] == 4
    last = torch.load(out / 'last.pt', weights_only=False)
    assert last['completed_updates'] == 4
    assert last['teacher'] is not None
    assert 'python' in last['rng']
    assert last['student']['encoders.0.1.num_batches_tracked'] == 4
    assert (out / 'qualitative/final').is_dir()
    assert (out / 'qualitative/best').is_dir()
    assert len(json.loads((out / 'qualitative_best.json').read_text())['rows']) == 2
    streams = json.loads((out / 'streams/unlabeled_epoch_01.json').read_text())
    assert streams[0]['unlabeled_path_active'] is True
    assert 'student_view_fingerprint' in streams[0]
    assert 'teacher_view_fingerprint' in streams[0]
    assert 'common_geometry_fingerprint' in streams[0]
    assert 'teacher_probability_fingerprint' in streams[0]
    assert streams[0]['student_view_fingerprint'] != streams[0]['raw_image_fingerprint']
    hist = json.loads((out / 'history.json').read_text())
    assert all(row['extra_forwards_disclosed']['unlabeled_teacher'] == 2 for row in hist)


def test_zero_weight_parity_with_efficiency_runner(tmp_path):
    train, val, unlabeled, initial, cfg = fixture(
        arm='mean_teacher', consistency_max_weight=0.0)
    eff_cfg = {
        'train_ids': cfg['train_ids'],
        'validation_ids': cfg['validation_ids'],
        'test_not_loaded': cfg['test_not_loaded'],
        'unused_training_ids': cfg['unused_training_ids'],
        'pretrained': False,
        'initialization': 'random',
        'initialization_sha256': cfg['initialization_sha256'],
        'seed': 0,
        'model_channels': [2, 4],
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'epochs': 2,
        'batch_size': 2,
        'steps_per_epoch': 2,
    }

    class EffSink:
        def __init__(self, out, cfg): pass
        def log(self, row):
            torch.rand(8); np.random.random(8); random.random()
        def finish(self, *a): pass
        def fail(self): pass

    eff.train_arm(train, val, initial, tmp_path / 'eff', eff_cfg, sink_factory=EffSink)
    summary = mtr.train_arm(
        train, val, unlabeled, initial, tmp_path / 'mt0', cfg, sink_factory=BusySink)
    assert summary['compute_disclosure']['unlabeled_student_forwards'] == 0
    assert summary['compute_disclosure']['unlabeled_teacher_forwards'] == 0
    a = torch.load(tmp_path / 'eff/last.pt', weights_only=False)
    b = torch.load(tmp_path / 'mt0/last.pt', weights_only=False)
    assert mtr.parameter_digest(a['model']) == mtr.parameter_digest(b['student'])
    assert a['model']['encoders.0.1.num_batches_tracked'] == b['student']['encoders.0.1.num_batches_tracked']
    assert torch.equal(a['model']['encoders.0.1.running_mean'], b['student']['encoders.0.1.running_mean'])
    assert torch.equal(a['model']['encoders.0.1.running_var'], b['student']['encoders.0.1.running_var'])
    for key, row in a['optimizer']['state'].items():
        for field, value in row.items():
            assert torch.equal(value, b['optimizer']['state'][key][field])
    for epoch in (1, 2):
        assert (json.loads((tmp_path / f'eff/streams/epoch_{epoch:02d}.json').read_text())
                == json.loads((tmp_path / f'mt0/streams/epoch_{epoch:02d}.json').read_text()))


def test_labeled_stream_match_across_arms(tmp_path):
    train, val, unlabeled, initial, cfg_mt = fixture(arm='mean_teacher', consistency_max_weight=1.0)
    cfg_ctrl = copy.deepcopy(cfg_mt)
    cfg_ctrl['arm'] = 'supervised_control'
    cfg_ctrl['consistency_max_weight'] = 0.0
    mtr.train_arm(train, val, unlabeled, initial, tmp_path / 'mt', cfg_mt, sink_factory=BusySink)
    ctrl = mtr.train_arm(
        train, val, unlabeled, initial, tmp_path / 'ctrl', cfg_ctrl, sink_factory=BusySink)
    for epoch in (1, 2):
        assert (json.loads((tmp_path / f'mt/streams/epoch_{epoch:02d}.json').read_text())
                == json.loads((tmp_path / f'ctrl/streams/epoch_{epoch:02d}.json').read_text()))
    hist = json.loads((tmp_path / 'ctrl/history.json').read_text())
    assert all(row['train/collapse_events'] == 0 for row in hist)
    assert all(row['train/unlabeled_path_active'] is False for row in hist)
    assert ctrl['compute_disclosure']['unlabeled_student_forwards'] == 0
    assert not any((tmp_path / 'ctrl').glob('collapse_epoch_*.json'))


def test_ema_buffers_and_no_teacher_gradients(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    cfg['epochs'] = 1
    out = tmp_path / 'ema'
    mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink)
    last = torch.load(out / 'last.pt', weights_only=False)
    student = UNet(1, channels=(2, 4))
    teacher = mt.make_teacher(student)
    student.load_state_dict(last['student'])
    teacher.load_state_dict(last['teacher'])
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    for key, value in student.state_dict().items():
        if 'running_' in key or 'num_batches_tracked' in key:
            assert torch.equal(value, teacher.state_dict()[key])
    assert student.state_dict()['encoders.0.1.num_batches_tracked'] == 2


def test_unlabeled_image_only_rejects_heldout_overlap_unknown(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    bad = [{'id': 'test', 'image': unlabeled[0]['image']}]
    with pytest.raises(RuntimeError, match='before pixel access|leakage|Rejected'):
        list(mtr.unlabeled_batches(bad, 2, 1, 0, 1, cfg['unused_training_ids']))
    with pytest.raises(RuntimeError, match='before pixel access|Rejected'):
        list(mtr.unlabeled_batches(
            [{'id': 'unknown', 'image': unlabeled[0]['image']}],
            2, 1, 0, 1, cfg['unused_training_ids']))
    labeled_as_unused = [_unlabeled_only(train[0])]
    cfg_overlap = copy.deepcopy(cfg)
    cfg_overlap['unused_training_ids'] = ['train']
    with pytest.raises(RuntimeError):
        mtr.train_arm(train, val, labeled_as_unused, initial, tmp_path / 'overlap',
                      cfg_overlap, sink_factory=BusySink)
    assert not (tmp_path / 'overlap').exists()
    dirty = [{'id': 'unused', 'image': unlabeled[0]['image'], 'labels': train[0]['labels']}]
    with pytest.raises(RuntimeError, match='forbidden'):
        mtr.train_arm(train, val, dirty, initial, tmp_path / 'dirty', cfg, sink_factory=BusySink)
    assert not (tmp_path / 'dirty').exists()


def test_shared_geometry_deterministic_sampling_and_logger_rng_isolation(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    batches_a = list(mtr.unlabeled_batches(unlabeled, 2, 1, 0, 2, cfg['unused_training_ids']))
    batches_b = list(mtr.unlabeled_batches(unlabeled, 2, 1, 0, 2, cfg['unused_training_ids']))
    assert all(torch.equal(a[0], b[0]) for a, b in zip(batches_a, batches_b))
    x = batches_a[0][0]
    before_global = torch.get_rng_state().clone()
    s, t, spatial = mt.paired_unlabeled_views(x, seed=123, noise_std=0.0)
    assert torch.equal(before_global, torch.get_rng_state())
    assert not torch.equal(s, t)
    for i in range(len(x)):
        assert torch.equal(s[i].flatten().argsort(), spatial[i].flatten().argsort())

    class Quiet(mtr.NullSink):
        def log(self, row):
            pass

    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(12345)
    caller = mtr.capture_full_rng()
    mtr.train_arm(train, val, unlabeled, initial, tmp_path / 'busy', cfg, sink_factory=BusySink)
    after_busy = mtr.capture_full_rng()
    assert torch.equal(caller['torch'], after_busy['torch'])
    assert caller['python'] == after_busy['python']
    assert caller['numpy'][1].tolist() == after_busy['numpy'][1].tolist()

    mtr.train_arm(train, val, unlabeled, initial, tmp_path / 'quiet', cfg, sink_factory=Quiet)
    a = torch.load(tmp_path / 'busy/last.pt', weights_only=False)
    b = torch.load(tmp_path / 'quiet/last.pt', weights_only=False)
    assert mtr.parameter_digest(a['student']) == mtr.parameter_digest(b['student'])
    assert mtr.parameter_digest(a['teacher']) == mtr.parameter_digest(b['teacher'])
    for epoch in (1, 2):
        assert (json.loads((tmp_path / f'busy/streams/epoch_{epoch:02d}.json').read_text())
                == json.loads((tmp_path / f'quiet/streams/epoch_{epoch:02d}.json').read_text()))
        assert (json.loads((tmp_path / f'busy/streams/unlabeled_epoch_{epoch:02d}.json').read_text())
                == json.loads((tmp_path / f'quiet/streams/unlabeled_epoch_{epoch:02d}.json').read_text()))


def test_empty_confidence_nan_and_collapse_reporting(tmp_path, monkeypatch):
    student = torch.zeros(2, 1, 4, 4, requires_grad=True)
    teacher = torch.full_like(student, 0.5)
    loss, diag = mt.consistency_loss(student, teacher, confidence=0.8)
    assert float(loss) == 0.0 and diag['accepted_fraction'] == 0.0
    assert mtr._collapse_flags(diag, 1.0, unlabeled_path_active=True) == ['empty_confident_set']
    assert mtr._collapse_flags(diag, 1.0, unlabeled_path_active=False) == []
    collapsed = {
        'accepted_fraction': 0.0,
        'teacher_foreground_fraction': 0.0,
        'accepted_foreground_pixels': 0,
        'accepted_background_pixels': 0,
    }
    assert mtr._collapse_flags(collapsed, 1.0, unlabeled_path_active=True) == [
        'empty_confident_set', 'teacher_foreground_collapse']

    train, val, unlabeled, initial, cfg = fixture()
    cfg['epochs'] = 1

    def forced_empty(student_logits, teacher_probabilities, *, confidence=0.8):
        zero = (student_logits.sigmoid() * 0).sum()
        diagnostics = {
            'accepted_fraction': 0.0,
            'teacher_foreground_fraction': 0.0,
            'accepted_foreground_pixels': 0,
            'accepted_background_pixels': 0,
        }
        return zero, diagnostics

    monkeypatch.setattr(mtr.mt, 'consistency_loss', forced_empty)
    out = tmp_path / 'collapse'
    mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink)
    hist = json.loads((out / 'history.json').read_text())
    assert hist[0]['train/collapse_events'] >= 1
    assert (out / 'collapse_epoch_01.json').is_file()

    bad = [{'id': 'unused', 'image': unlabeled[0]['image'].clone()}]
    bad[0]['image'][0, 0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        list(mtr.unlabeled_batches(bad, 2, 1, 0, 1, ['unused']))


def test_uninterrupted_vs_resume_parity(tmp_path):
    train, val, unlabeled, initial, cfg = fixture(arm='mean_teacher')
    full = tmp_path / 'full'
    mtr.train_arm(train, val, unlabeled, initial, full, cfg, sink_factory=BusySink)
    paused = tmp_path / 'paused'
    mtr.train_arm(train, val, unlabeled, initial, paused, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    assert (paused / 'PAUSED.json').is_file()
    assert not (paused / 'COMPLETE.json').exists()
    mtr.train_arm(train, val, unlabeled, initial, paused, cfg, sink_factory=BusySink,
                  resume_from=paused / 'last.pt')
    full_last = torch.load(full / 'last.pt', weights_only=False)
    resumed = torch.load(paused / 'last.pt', weights_only=False)
    assert mtr.parameter_digest(full_last['student']) == mtr.parameter_digest(resumed['student'])
    assert mtr.parameter_digest(full_last['teacher']) == mtr.parameter_digest(resumed['teacher'])
    for key, row in full_last['optimizer']['state'].items():
        for field, value in row.items():
            assert torch.equal(value, resumed['optimizer']['state'][key][field])
    # Deep-copy restore must not alias checkpoint tensors (use an incomplete root).
    mid = tmp_path / 'mid'
    mtr.train_arm(train, val, unlabeled, initial, mid, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    student = UNet(1, channels=(2, 4))
    teacher = mt.make_teacher(student)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    ck, _manifest = mtr.restore_checkpoint(mid / 'last.pt', student, teacher, opt, cfg)
    opt_state = opt.state_dict()
    file_state = torch.load(mid / 'last.pt', weights_only=False)['optimizer']
    key = next(iter(file_state['state']))
    opt_state['state'][key]['exp_avg'].add_(123)
    assert not torch.equal(opt_state['state'][key]['exp_avg'],
                           file_state['state'][key]['exp_avg'])
    for epoch in (1, 2):
        assert (json.loads((full / f'streams/epoch_{epoch:02d}.json').read_text())
                == json.loads((paused / f'streams/epoch_{epoch:02d}.json').read_text()))
        assert (json.loads((full / f'streams/unlabeled_epoch_{epoch:02d}.json').read_text())
                == json.loads((paused / f'streams/unlabeled_epoch_{epoch:02d}.json').read_text()))
    assert ck['completed_updates'] == 2
    assert (paused / 'resume_manifest.json').is_file()
    assert json.loads((paused / 'TRAINING_COMPLETE.json').read_text()
                      )['compute_disclosure']['labeled_student_forwards'] == 4


def test_complete_resume_and_missing_artifacts_preserve_bytes(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    complete = tmp_path / 'complete'
    mtr.train_arm(train, val, unlabeled, initial, complete, cfg, sink_factory=BusySink)
    before = _snapshot(complete)
    with pytest.raises(RuntimeError, match='completed|already complete'):
        mtr.train_arm(train, val, unlabeled, initial, complete, cfg, sink_factory=BusySink,
                      resume_from=complete / 'last.pt')
    assert _snapshot(complete) == before
    assert not any(p.name.startswith('FAILED') for p in complete.iterdir())

    paused = tmp_path / 'paused'
    mtr.train_arm(train, val, unlabeled, initial, paused, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    # Missing best
    target = tmp_path / 'missing_best'
    for src in paused.rglob('*'):
        if src.is_file():
            dst = target / src.relative_to(paused)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    (target / 'best.pt').unlink()
    before = _snapshot(target)
    with pytest.raises(RuntimeError, match='best'):
        mtr.train_arm(train, val, unlabeled, initial, target, cfg, sink_factory=BusySink,
                      resume_from=target / 'last.pt')
    assert _snapshot(target) == before

    # Missing history
    target = tmp_path / 'missing_history'
    for src in paused.rglob('*'):
        if src.is_file():
            dst = target / src.relative_to(paused)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    (target / 'history.json').unlink()
    before = _snapshot(target)
    with pytest.raises(RuntimeError, match='history'):
        mtr.train_arm(train, val, unlabeled, initial, target, cfg, sink_factory=BusySink,
                      resume_from=target / 'last.pt')
    assert _snapshot(target) == before


def test_malformed_teacher_optimizer_update_counts_preserve_bytes(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    paused = tmp_path / 'paused'
    mtr.train_arm(train, val, unlabeled, initial, paused, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)

    def clone_paused(name):
        root = tmp_path / name
        for src in paused.rglob('*'):
            if src.is_file():
                dst = root / src.relative_to(paused)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
        return root

    # Wrong completed_updates
    bad_updates = clone_paused('bad_updates')
    ckpt = torch.load(bad_updates / 'last.pt', weights_only=False)
    ckpt['completed_updates'] = 999
    torch.save(ckpt, bad_updates / 'last.pt')
    before = _snapshot(bad_updates)
    with pytest.raises(RuntimeError, match='completed_updates|provenance'):
        mtr.train_arm(train, val, unlabeled, initial, bad_updates, cfg, sink_factory=BusySink,
                      resume_from=bad_updates / 'last.pt')
    assert _snapshot(bad_updates) == before

    # Malformed teacher
    bad_teacher = clone_paused('bad_teacher')
    ckpt = torch.load(bad_teacher / 'last.pt', weights_only=False)
    key = next(k for k in ckpt['teacher'] if torch.is_floating_point(ckpt['teacher'][k]))
    ckpt['teacher'][key] = ckpt['teacher'][key] + float('nan')
    torch.save(ckpt, bad_teacher / 'last.pt')
    before = _snapshot(bad_teacher)
    with pytest.raises(RuntimeError, match='teacher|nonfinite'):
        mtr.train_arm(train, val, unlabeled, initial, bad_teacher, cfg, sink_factory=BusySink,
                      resume_from=bad_teacher / 'last.pt')
    assert _snapshot(bad_teacher) == before

    # Malformed optimizer step
    bad_opt = clone_paused('bad_opt')
    ckpt = torch.load(bad_opt / 'last.pt', weights_only=False)
    for row in ckpt['optimizer']['state'].values():
        if 'step' in row:
            row['step'] = torch.tensor(0)
            break
    torch.save(ckpt, bad_opt / 'last.pt')
    before = _snapshot(bad_opt)
    with pytest.raises(RuntimeError, match='optimizer step'):
        mtr.train_arm(train, val, unlabeled, initial, bad_opt, cfg, sink_factory=BusySink,
                      resume_from=bad_opt / 'last.pt')
    assert _snapshot(bad_opt) == before

    # Refuse resume from best.pt
    from_best = clone_paused('from_best')
    before = _snapshot(from_best)
    with pytest.raises(RuntimeError, match='last_only'):
        mtr.train_arm(train, val, unlabeled, initial, from_best, cfg, sink_factory=BusySink,
                      resume_from=from_best / 'best.pt')
    assert _snapshot(from_best) == before


@pytest.mark.parametrize('fault', ['duplicate', 'missing', 'malformed_config', 'bad_stream'])
def test_duplicate_and_bad_resume_preserve_bytes(tmp_path, fault):
    train, val, unlabeled, initial, cfg = fixture()
    out = tmp_path / 'arm'
    mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    before = _snapshot(out)
    if fault == 'duplicate':
        with pytest.raises(RuntimeError, match='overwrite|implicit resume'):
            mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink)
    elif fault == 'missing':
        with pytest.raises(RuntimeError):
            mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                          resume_from=out / 'does_not_exist.pt')
    elif fault == 'malformed_config':
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg['lr'] = 9.9
        with pytest.raises(RuntimeError, match='config'):
            mtr.train_arm(train, val, unlabeled, initial, out, bad_cfg, sink_factory=BusySink,
                          resume_from=out / 'last.pt')
    else:
        stream = out / 'streams' / 'epoch_01.json'
        stream.write_text('[]')
        with pytest.raises(RuntimeError, match='stream'):
            mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                          resume_from=out / 'last.pt')
    after = _snapshot(out)
    if fault == 'bad_stream':
        assert after.keys() == before.keys()
        for path, blob in before.items():
            if path.name == 'epoch_01.json':
                continue
            assert after[path] == blob
    else:
        assert after == before


@pytest.mark.parametrize('fault', ['pretrained', 'unused', 'validation', 'init', 'test_overlap',
                                   'bad_lr', 'bad_confidence', 'missing_key'])
def test_leakage_and_config_fail_before_output(tmp_path, fault):
    train, val, unlabeled, initial, cfg = fixture()
    if fault == 'pretrained':
        cfg['pretrained'] = True
    elif fault == 'unused':
        cfg['unused_training_ids'] = ['train']
        unlabeled = [_unlabeled_only(train[0])]
    elif fault == 'validation':
        cfg['validation_ids'] = ['train']
    elif fault == 'init':
        cfg['initialization_sha256'] = 'wrong'
    elif fault == 'test_overlap':
        cfg['test_not_loaded'] = ['unused']
    elif fault == 'bad_lr':
        cfg['lr'] = 0.0
    elif fault == 'bad_confidence':
        cfg['confidence'] = 0.1
    elif fault == 'missing_key':
        del cfg['ema_decay']
    with pytest.raises((RuntimeError, ValueError)):
        mtr.train_arm(train, val, unlabeled, initial, tmp_path / 'arm', cfg, sink_factory=BusySink)
    assert not (tmp_path / 'arm').exists()


def test_best_and_final_qualitative_coverage(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    val = val + [_case('val2', 22)]
    cfg['validation_ids'] = ['val', 'val2']
    out = tmp_path / 'qual'
    result = mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink)
    best_rows = json.loads((out / 'qualitative_best.json').read_text())['rows']
    final_rows = json.loads((out / 'qualitative_final.json').read_text())['rows']
    assert len(best_rows) == 4 and len(final_rows) == 4
    assert {r['patient'] for r in best_rows} == {'val', 'val2'}
    assert (out / 'best_metrics.json').is_file()
    assert (out / 'final_metrics.json').is_file()
    assert result['qualitative_slices'] == 4


def test_deep_optimizer_state_not_aliased():
    model = UNet(1, channels=(2, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    loss = model(torch.randn(2, 1, 16, 16)).square().mean()
    loss.backward()
    opt.step()
    original = opt.state_dict()
    cloned = mtr.deep_optimizer_state(original)
    key = next(iter(original['state']))
    cloned['state'][key]['exp_avg'].add_(1.0)
    assert not torch.equal(cloned['state'][key]['exp_avg'], original['state'][key]['exp_avg'])


def test_failing_logger_restores_all_rng(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    cfg['epochs'] = 1

    class Boom(mtr.NullSink):
        def log(self, row):
            torch.rand(4)
            np.random.random(4)
            random.random()
            raise RuntimeError('logger boom')

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    before = mtr.capture_full_rng()
    with pytest.raises(RuntimeError, match='logger boom'):
        mtr.train_arm(train, val, unlabeled, initial, tmp_path / 'boom', cfg, sink_factory=Boom)
    after = mtr.capture_full_rng()
    assert torch.equal(before['torch'], after['torch'])
    assert before['python'] == after['python']
    assert before['numpy'][1].tolist() == after['numpy'][1].tolist()


def test_resume_rejects_wrong_manifest_forward_totals_before_mutation(tmp_path):
    train, val, unlabeled, initial, cfg = fixture()
    out = tmp_path / 'arm'
    mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    path = out / 'resume_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['forward_totals']['unlabeled_teacher'] = 0
    manifest['epochs']['1']['forward_totals']['unlabeled_teacher'] = 0
    path.write_text(json.dumps(manifest))
    before = _snapshot(out)
    with pytest.raises(RuntimeError, match='forward_totals'):
        mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                      resume_from=out / 'last.pt')
    assert _snapshot(out) == before


def test_recompute_forward_totals_zero_weight_control_semantics(tmp_path):
    train, val, unlabeled, initial, cfg = fixture(
        arm='supervised_control', consistency_max_weight=0.0)
    out = tmp_path / 'ctrl'
    mtr.train_arm(train, val, unlabeled, initial, out, cfg, sink_factory=BusySink,
                  stop_after_epoch=1)
    history = json.loads((out / 'history.json').read_text())
    totals, per = mtr.recompute_forward_totals_from_validated_history(
        history, out, cfg, 1)
    assert totals == {'labeled_student': 2, 'unlabeled_student': 0, 'unlabeled_teacher': 0}
    assert per[1] == totals
    assert history[0]['train/unlabeled_path_active'] is False


def _production_shaped_cfg(arm, consistency_max_weight, initial):
    cfg = {
        **copy.deepcopy(mtr.PRODUCTION_DEFAULTS),
        'arm': arm,
        'consistency_max_weight': consistency_max_weight,
        'initialization_sha256': mtr.parameter_digest(initial),
        'enforce_production_identity': True,
        'enforce_production_counts': True,
        'train_ids': [f'train_{i}' for i in range(51)],
        'unused_training_ids': [f'unused_{i}' for i in range(153)],
        'validation_ids': [f'val_{i}' for i in range(36)],
        'test_not_loaded': [f'test_{i}' for i in range(60)],
    }
    return cfg


def test_production_control_requires_zero_consistency_weight():
    assert mtr.production_consistency_max_weight('supervised_control') == 0.0
    assert mtr.production_consistency_max_weight('mean_teacher') == 1.0
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(32, 64, 128, 256)).state_dict())
    ok = _production_shaped_cfg('supervised_control', 0.0, initial)
    mtr.validate_protocol_config(ok, initial)
    bad = _production_shaped_cfg('supervised_control', 1.0, initial)
    with pytest.raises(RuntimeError, match='consistency_max_weight'):
        mtr.validate_protocol_config(bad, initial)


def test_production_mean_teacher_requires_unit_consistency_weight():
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(32, 64, 128, 256)).state_dict())
    ok = _production_shaped_cfg('mean_teacher', 1.0, initial)
    mtr.validate_protocol_config(ok, initial)
    bad = _production_shaped_cfg('mean_teacher', 0.0, initial)
    with pytest.raises(RuntimeError, match='consistency_max_weight'):
        mtr.validate_protocol_config(bad, initial)


@pytest.mark.parametrize('key,value', [
    ('lr', 0.1), ('weight_decay', 0.0), ('batch_size', 8), ('epochs', 11),
    ('steps_per_epoch', 10), ('seed', 7), ('consistency_ramp_epochs', 1),
    ('confidence', 0.9), ('ema_decay', 0.9), ('noise_std', 0.5),
    ('threshold', 0.9), ('bn_mode', 'eval only'),
])
def test_production_identity_still_rejects_shared_default_drift(key, value):
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(32, 64, 128, 256)).state_dict())
    cfg = _production_shaped_cfg('supervised_control', 0.0, initial)
    cfg[key] = value
    with pytest.raises(RuntimeError, match='Production identity mismatch'):
        mtr.validate_protocol_config(cfg, initial)


def test_production_identity_still_rejects_channels_and_init_protocol():
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(32, 64, 128, 256)).state_dict())
    cfg = _production_shaped_cfg('supervised_control', 0.0, initial)
    cfg['pretrained'] = True
    with pytest.raises(RuntimeError, match='Initialization protocol mismatch'):
        mtr.validate_protocol_config(cfg, initial)
    cfg = _production_shaped_cfg('supervised_control', 0.0, initial)
    cfg['initialization'] = 'pretrained'
    with pytest.raises(RuntimeError, match='Initialization protocol mismatch'):
        mtr.validate_protocol_config(cfg, initial)
    cfg = _production_shaped_cfg('supervised_control', 0.0, initial)
    cfg['primary_endpoint'] = 'best_student'
    with pytest.raises(RuntimeError, match='Primary endpoint must be final_student'):
        mtr.validate_protocol_config(cfg, initial)
    cfg = _production_shaped_cfg('supervised_control', 0.0, initial)
    cfg['model_channels'] = [16, 32, 64, 128]
    with pytest.raises(RuntimeError, match='Invalid initial tensor schema'):
        mtr.validate_protocol_config(cfg, initial)
    # Matching tiny channels still fails production identity once schema aligns.
    tiny = copy.deepcopy(UNet(1, channels=(16, 32, 64, 128)).state_dict())
    cfg = _production_shaped_cfg('supervised_control', 0.0, tiny)
    cfg['model_channels'] = [16, 32, 64, 128]
    with pytest.raises(RuntimeError, match='Production identity mismatch: model_channels'):
        mtr.validate_protocol_config(cfg, tiny)


def test_train_arm_validates_protocol_before_output_mkdir():
    import inspect
    source = inspect.getsource(mtr.train_arm)
    assert source.index('validate_protocol_config') < source.index('out.mkdir')
    assert source.index('check_membership') < source.index('out.mkdir')
