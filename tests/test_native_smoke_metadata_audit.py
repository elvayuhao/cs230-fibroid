import copy
import pytest
from campaigns.elva_20261127 import audit_native_smoke_metadata as a


def fixture():
    q = a.q
    split = {'train': [f'T{i}' for i in range(204)], 'validation': [f'V{i}' for i in range(36)],
             'test_not_loaded': [f'X{i}' for i in range(60)]}
    rows = []
    for role, ids in [('train', split['train']), ('validation', split['validation'])]:
        for pid in ids:
            rows.append({'id': pid, 'split': role, 'shape_zyx': [1, 256, 256],
                'spacing_xyz': [1, 1, 1], 'voxel_ml': .001, 'source_sha256': {'image': 'a'*64, 'mask': 'b'*64},
                'processed': {k: {'path': f'{pid}/{k}.npy', 'bytes': 256*256*w+128, 'sha256': 'c'*64}
                              for k, w in [('image', 4), ('labels', 1)]},
                'labels_present': [0, 3], 'geometry_caution': a.store.GEOMETRY_CAUTION})
    manifest = {'schema': 'native-index-v1', 'patients': rows, 'split': split,
                'split_sha256': q.p.json_sha(split), 'test_pixels_loaded': 0,
                'normalization': q.NORMALIZATION, 'geometry_caution': a.store.GEOMETRY_CAUTION,
                'array_bytes': sum(x['bytes'] for r in rows for x in r['processed'].values())}
    census = a.smoke.workload(manifest)
    streams = {}
    for arm in q.patches.ARMS:
        stream = []
        for step in range(8):
            plan = [{'patient': 'T0', 'size': 256, 'z': 0, 'y': 0, 'x': 0}] * 16
            row = {k: 'a'*64 for k in a.core.SHARED_KEYS}
            row.update(epoch=1, step=step, plan=plan, plan_sha256=q.p.json_sha(plan),
                       augmentation_seed=10000+step, detail_arm=arm, model_input_sha256='b'*64)
            stream.append(row)
        streams[arm] = stream
    timing = {arm: {'optimizer_updates': 8, 'train_seconds': 4., 'initialization_sha256': 'd'*64,
        'stream_sha256': q.p.json_sha(streams[arm]), 'process_peak_rss_bytes': 100000,
        'gpu_peak_allocated_bytes': 100000,
        'validation_cases': [{'patient': pid, 'tiles': 1, 'seconds': .1, 'probability_bytes': 256*256*4}
                             for pid in census['profile_validation_ids']]} for arm in streams}
    review = {'source_files': {'fixture.py': 'a'*64}}
    report = {'status': 'native_resource_smoke_complete', 'execution': a.NAME, 'test_pixels_loaded': 0,
        'review_sha256': 'e'*64, 'source_files_sha256': q.p.json_sha(review['source_files']),
        'cache_manifest_sha256': 'f'*64, 'w0_file_sha256': q.p.W0_EXPECTED_SHA256,
        'split_sha256': q.p.json_sha(split), 'raw_source_check': {'patients': 240, 'raw_files': 480, 'test_pixels_loaded': 0},
        'processed_array_bytes': manifest['array_bytes'], 'geometry_caution': a.store.GEOMETRY_CAUTION,
        'workload': census, 'cache_preparation_seconds': 10., 'small_voxel_cutoff_training_only': 5.,
        'gpu_name': 'NVIDIA A10', 'timing': timing, 'estimate': a.smoke.estimate_bound(timing, census)}
    return report, manifest, census, streams, review, split


def inspect(f):
    report, manifest, census, streams, review, split = f
    return a.evidence_review(report, manifest, census, streams, review,
        review_sha='e'*64, manifest_sha='f'*64, initial_sha='d'*64, split=split)


def test_metadata_scope_is_explicitly_not_model_or_production_acceptance():
    f = fixture()
    assert inspect(f)['status'] == 'resource_metadata_verified_not_production_approval'
    _, manifest, _, _, _, split = f
    complete = {'manifest_sha256': 'f'*64, 'patients': 240, 'test_pixels_loaded': 0}
    assert a.cache_review(manifest, complete, 'f'*64, split)['patients'] == 240


def test_only_sub_nanosecond_summation_roundoff_not_timeout_change_allowed():
    f = fixture()
    f[0]['estimate']['measured_extrapolated_seconds'] += 1e-10
    inspect(f)
    f[0]['estimate']['measured_extrapolated_seconds'] += .01
    with pytest.raises(ValueError, match='estimate'): inspect(f)


@pytest.mark.parametrize('fault', ['partial', 'test', 'hash', 'init', 'updates', 'plan', 'pair',
    'nan', 'ram', 'geometry', 'probability', 'estimate', 'gpu', 'rawcheck'])
def test_resource_evidence_fails_closed(fault):
    f = list(fixture()); r, m, c, streams, review, split = f
    if fault == 'partial': r['status'] = 'running'
    if fault == 'test': r['test_pixels_loaded'] = 1
    if fault == 'hash': r['review_sha256'] = '0'*64
    if fault == 'init': r['timing']['native_detail']['initialization_sha256'] = '0'*64
    if fault == 'updates': r['timing']['native_detail']['optimizer_updates'] = 7
    if fault == 'plan':
        streams['native_detail'][0]['plan'][0]['patient'] = 'X0'
        streams['native_detail'][0]['plan_sha256'] = a.q.p.json_sha(streams['native_detail'][0]['plan'])
    if fault == 'pair': streams['native_detail'][0]['source_native_sha256'] = '0'*64
    if fault == 'nan': r['timing']['native_detail']['train_seconds'] = float('nan')
    if fault == 'ram': r['timing']['native_detail']['process_peak_rss_bytes'] = 16*1024**3
    if fault == 'geometry': c['validation_tiles'] += 1
    if fault == 'probability': r['timing']['native_detail']['validation_cases'][0]['probability_bytes'] += 1
    if fault == 'estimate': r['estimate']['candidate_timeout_seconds'] += 300
    if fault == 'gpu': r['gpu_name'] = 'unreviewed'
    if fault == 'rawcheck': r['raw_source_check']['raw_files'] -= 1
    if fault in ('plan', 'pair'):
        r['timing']['native_detail']['stream_sha256'] = a.q.p.json_sha(streams['native_detail'])
    with pytest.raises((ValueError, AssertionError)): inspect(f)


@pytest.mark.parametrize('fault', ['bytes', 'path', 'source', 'spacing', 'count', 'overlap'])
def test_cache_evidence_fails_closed(fault):
    _, m, _, _, _, split = fixture()
    complete = {'manifest_sha256': 'f'*64, 'patients': 240, 'test_pixels_loaded': 0}
    if fault == 'bytes': m['array_bytes'] += 1
    if fault == 'path': m['patients'][0]['processed']['image']['path'] = '../source.npy'
    if fault == 'source': m['patients'][0]['source_sha256']['mask'] = 'not a hash'
    if fault == 'spacing': m['patients'][0]['voxel_ml'] = 1.
    if fault == 'count': complete['patients'] = 239
    if fault == 'overlap': split['test_not_loaded'][0] = 'T0'
    with pytest.raises((ValueError, RuntimeError)): a.cache_review(m, complete, 'f'*64, split)


def test_settlement_requires_stopped_single_complete_job(monkeypatch):
    monkeypatch.setattr(a.budget, 'validate_authority', lambda _: None)
    ledger = {'entries': [{'job': a.JOB, 'status': 'complete', 'estimated_usd': 1.}],
              'reservations': [{'job': a.JOB, 'status': 'complete', 'open': False, 'reserved_usd': 1.}],
              'estimated_spent_usd': 1., 'remaining_operating_usd': 89.}
    apps = [{'app_id': 'ap-fixture', 'state': 'stopped', 'tasks': '0'}]
    launch = {'app_id': 'ap-fixture'}
    assert a.settlement_review(ledger, apps, launch)['operating_available_usd'] == 89.
    apps[0]['state'] = 'ephemeral (detached)'
    with pytest.raises(ValueError): a.settlement_review(ledger, apps, launch)
    apps[0]['state'] = 'stopped'; ledger['reservations'][0]['open'] = True
    with pytest.raises(ValueError): a.settlement_review(ledger, apps, launch)
    ledger['reservations'][0]['open'] = False; ledger['entries'][0]['status'] = 'failed'
    with pytest.raises(ValueError): a.settlement_review(ledger, apps, launch)
