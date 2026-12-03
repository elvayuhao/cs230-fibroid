"""End-to-end tiny two-arm artifacts checked independently of runner assertions.

These tests are not the full production artifact auditor or a resource profile.
"""
import copy
import json

import numpy as np
from PIL import Image
import torch

from campaigns.elva_20261127 import dropout_runner as d
from campaigns.elva_20261127.dropout_checkpoint_audit import inspect_checkpoint
from campaigns.elva_20261127.dropout_mask_audit import verify_batch_masks
from fibroid import paired_continuation as p
from fibroid.model import UNet
from fibroid.train import predict_volume
from fibroid.validation_report import patient_record, training_size_cutoff


def test_real_two_arm_saved_checkpoints_masks_and_every_prediction(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    def case(pid, seed):
        generator = torch.Generator().manual_seed(seed)
        image = torch.randn(2, 16, 16, generator=generator)
        labels = torch.zeros((2, 16, 16), dtype=torch.uint8)
        labels[:, 4:10, 6:12] = 3
        return dict(id=pid, image=image, labels=labels, myoma=labels == 3, voxel_ml=.01)
    train, val = [case('tr', 1)], [case('va', 2)]
    split = dict(train=['tr'], validation=['va'], test_not_loaded=['unopened'])
    w0 = tmp_path / 'synthetic_w0.pt'; torch.save({'model': initial}, w0)
    base = p.make_config('control', split, {'inventory_sha256': 'synthetic'}, w0,
                         epochs=2, batch_size=2, steps=2, channels=(2, 4), source_commit='synthetic')
    overrides = {'initialization_sha256': d.parameter_digest(initial)}
    cfg = d.build_dropout_config(base, arm='control', fixture_mode='synthetic', synthetic_overrides=overrides)
    streams = d.build_parent_streams_from_cases(train, cfg)
    root = tmp_path / 'study'
    d.run_dropout_pair(root, train_cases=train, val_cases=val, parent_control_config=base,
                       parent_streams=streams, split=split, fixture_mode='synthetic',
                       synthetic_overrides=overrides, w0_state=initial)
    read = lambda path: json.loads(path.read_text())
    cutoff = training_size_cutoff(train)
    checked = {'checkpoints': 0, 'batch_masks': 0, 'volumes': 0, 'montages': 0}
    for arm in ('control', 'ordinary_dropout'):
        folder = root / arm
        cfg = read(folder / 'config.json'); done = read(folder / 'COMPLETE.json')
        trusted_cfg = d.build_dropout_config(base, arm=arm, fixture_mode='synthetic', synthetic_overrides=overrides)
        assert cfg == trusted_cfg
        actual_streams = {}
        for epoch in (1, 2):
            rows = read(folder / 'streams' / f'epoch_{epoch:02d}.json')
            actual_streams[epoch] = rows
            replay = list(p.batches(train, 1, 2, epoch, 0, 2))
            for step, (saved, (inputs, _targets, expected)) in enumerate(zip(rows, replay)):
                for key in expected: assert saved[key] == expected[key]
                verify_batch_masks(saved['dropout_mask_records'], arm=arm, seed=0,
                    epoch=epoch, step=step, model_channels=(2, 4), input_shape=tuple(inputs.shape))
                checked['batch_masks'] += 1
        for phase, name in (('best', 'best'), ('final', 'last')):
            epoch = done['best_epoch'] if phase == 'best' else 2
            payload = torch.load(folder / f'{name}.pt', map_location='cpu', weights_only=False)
            inspect_checkpoint(payload, initial_state=initial, expected_config=trusted_cfg,
                expected_epoch=epoch, expected_best_epoch=done['best_epoch'],
                expected_best_dice=done['best_student_dice'],
                expected_stream_sha256=p.json_sha(actual_streams[epoch]) if epoch else None)
            checked['checkpoints'] += 1
            model = UNet(1, channels=(2, 4)); model.load_state_dict(payload['model'])
            metrics = read(folder / f'{phase}_metrics.json')
            qual = read(folder / f'qualitative_{phase}.json')
            assert [(r['patient'], r['slice']) for r in qual['rows']] == [('va', 0), ('va', 1)]
            fresh = predict_volume(model, val[0], 1, torch.device('cpu'))
            with np.load(folder / 'qualitative' / phase / 'va.npz', allow_pickle=False) as values:
                saved = values['probability']
            assert np.array_equal(fresh, saved)
            rec = patient_record('va', saved, val[0]['myoma'].numpy(), cutoff)
            for key, value in rec.items(): assert value == metrics['patients'][0][key]
            checked['volumes'] += 1
            for row in qual['rows']:
                image_path = folder / row['image']
                with Image.open(image_path) as image:
                    assert image.size == (64, 16)
                    image.verify()
                pred, truth = saved[row['slice']] >= .5, val[0]['myoma'][row['slice']].numpy()
                assert row['tp'] == int((pred & truth).sum())
                assert row['fp'] == int((pred & ~truth).sum())
                assert row['fn'] == int((~pred & truth).sum())
                checked['montages'] += 1
    assert checked == dict(checkpoints=4, batch_masks=8, volumes=4, montages=8)
    assert not (root / 'AUDIT_PASSED.json').exists()
