"""Independent, read-only resource evidence inspection; never launch training.

This checks the small remotely committed records, not remote checkpoint tensors.
Its output is a resource-metadata review, NOT a production/model efficacy audit.
The production preflight must still rehash raw/cache data and original W0, and
the full production auditor must replay inputs and re-infer saved checkpoints.
"""
import argparse
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_store as store
from campaigns.elva_20261127 import native_resource_smoke as smoke
from campaigns.elva_20261127 import native_training_core as core
from campaigns.elva_20261127 import budget_v2 as budget

NAME = 'native_smoke_v3'
JOB = '20261130_' + NAME


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def positive(value, name):
    require(isinstance(value, (float, int)) and math.isfinite(value) and value > 0,
            'Invalid measured ' + name)


def cache_review(manifest, complete, manifest_sha, split):
    q.p.validate_split(split, (204, 36, 60))
    q.manifest_check(manifest, split)
    require(complete == {'manifest_sha256': manifest_sha, 'patients': 240, 'test_pixels_loaded': 0},
            'Incomplete or changed cache completion')
    require(manifest.get('schema') == 'native-index-v1' and
            manifest.get('geometry_caution') == store.GEOMETRY_CAUTION, 'Cache schema/geometry caveat')
    total = 0
    for row in manifest['patients']:
        require(set(row['source_sha256']) == {'image', 'mask'} and
                all(digest(v) for v in row['source_sha256'].values()), 'Raw pair hash inventory')
        require(set(row['processed']) == {'image', 'labels'}, 'Processed pair inventory')
        voxels = math.prod(row['shape_zyx'])
        require(set(row['labels_present']).issubset(range(5)), 'Unexpected native label')
        require(math.isclose(math.prod(row['spacing_xyz']) / 1000, row['voxel_ml'], rel_tol=1e-6),
                'Native spacing/voxel-volume inconsistency')
        for key, width in (('image', 4), ('labels', 1)):
            rec = row['processed'][key]
            require(rec['path'] == row['id'] + '/' + key + '.npy' and digest(rec['sha256']),
                    'Unsafe/invalid processed identity')
            require(isinstance(rec['bytes'], int) and voxels * width < rec['bytes'] <= voxels * width + 2048,
                    'Processed native bytes/dtype inconsistent')
            total += rec['bytes']
    require(total == manifest['array_bytes'] and 0 < total <= smoke.MAX_CACHE_BYTES,
            'Cache byte accounting/bound')
    return {'patients': 240, 'training': 204, 'validation': 36, 'unopened_test': 60,
            'array_bytes': total, 'manifest_sha256': manifest_sha, 'test_pixels_loaded': 0}


def evidence_review(report, manifest, census, streams, review, *, review_sha, manifest_sha,
                    initial_sha, split):
    require(report.get('status') == 'native_resource_smoke_complete' and
            report.get('execution') == NAME and report.get('test_pixels_loaded') == 0,
            'Completed resource smoke required')
    require(report['review_sha256'] == review_sha and
            report['source_files_sha256'] == q.p.json_sha(review['source_files']) and
            report['cache_manifest_sha256'] == manifest_sha and
            report['w0_file_sha256'] == q.p.W0_EXPECTED_SHA256 and
            report['split_sha256'] == q.p.json_sha(split), 'Resource provenance mismatch')
    require(report['raw_source_check'] == {'patients': 240, 'raw_files': 480, 'test_pixels_loaded': 0},
            'Raw rehash coverage incomplete')
    require(report['processed_array_bytes'] == manifest['array_bytes'] and
            report['geometry_caution'] == store.GEOMETRY_CAUTION, 'Cache size/geometry binding')
    # Independent geometry calculation, rather than trusting recorded totals.
    rows = []
    def starts(length):
        last = max(length - 256, 0)
        return sorted(set(list(range(0, last + 1, 128)) + [last]))
    for r in manifest['patients']:
        z, y, x = r['shape_zyx']
        rows.append({'patient': r['id'], 'split': r['split'], 'shape_zyx': [z, y, x],
                     'tiles': z * len(starts(y)) * len(starts(x)), 'voxels': z*y*x})
    val = [r for r in rows if r['split'] == 'validation']
    selected = sorted(val, key=lambda r: (-r['tiles'], -r['voxels'], r['patient']))[:3]
    require(census == report['workload'] and census['patients'] == rows and
            census['profile_validation_ids'] == [r['patient'] for r in selected] and
            census['validation_tiles'] == sum(r['tiles'] for r in val) and
            census['validation_voxels'] == sum(r['voxels'] for r in val) and
            census['validation_probability_bytes'] == 4 * sum(r['voxels'] for r in val),
            'Geometry-selected full-image workload mismatch')
    require(census['validation_probability_bytes'] <= smoke.MAX_PROBABILITY_BYTES,
            'Full validation probability RAM exceeds bound')
    positive(report['cache_preparation_seconds'], 'cache seconds')
    positive(report['small_voxel_cutoff_training_only'], 'TRAIN cutoff')
    require(report.get('gpu_name') in ('NVIDIA A10', 'NVIDIA A10G'), 'Wrong measured GPU')
    require(set(report['timing']) == set(q.patches.ARMS) == set(streams), 'Both timing arms required')
    records = {r['id']: r for r in manifest['patients'] if r['split'] == 'train'}
    reference = None
    for arm in q.patches.ARMS:
        timing, stream = report['timing'][arm], streams[arm]
        require(timing['optimizer_updates'] == 8 and len(stream) == 8, 'Eight completed updates required')
        require(timing['initialization_sha256'] == initial_sha and
                timing['stream_sha256'] == q.p.json_sha(stream), 'Original W0/stream binding')
        for field in ('train_seconds', 'process_peak_rss_bytes', 'gpu_peak_allocated_bytes'):
            positive(timing[field], field)
        require(timing['process_peak_rss_bytes'] < 16 * 1024**3 and
                timing['gpu_peak_allocated_bytes'] < 24 * 1024**3, 'Measured memory exceeds resource')
        cases = timing['validation_cases']
        require(len(cases) == 3, 'All three inference workloads required')
        for actual, expected in zip(cases, selected):
            require(actual['patient'] == expected['patient'] and actual['tiles'] == expected['tiles'] and
                    actual['probability_bytes'] == expected['voxels']*4, 'Inference workload/volume mismatch')
            positive(actual['seconds'], 'full-image inference seconds')
        for step, row in enumerate(stream):
            require(row['step'] == step and row['epoch'] == 1 and row['detail_arm'] == arm and
                    row['augmentation_seed'] == 10000 + step, 'Smoke step/augmentation identity')
            require(len(row['plan']) == 16 and row['plan_sha256'] == q.p.json_sha(row['plan']),
                    'Smoke sixteen-sample plan binding')
            for plan in row['plan']:
                require(plan['patient'] in records, 'Smoke sampled non-TRAIN patient')
                z, y, x = records[plan['patient']]['shape_zyx']
                require(plan['size'] == 256 and 0 <= plan['z'] < z and
                        0 <= plan['y'] < y and 0 <= plan['x'] < x, 'Smoke crop geometry')
            for field in ('source_native_sha256', 'model_input_sha256'):
                require(digest(row[field]), 'Invalid tensor digest')
            if reference is not None:
                core.assert_pair(reference[step], row)
        reference = stream
    recomputed = smoke.estimate_bound(report['timing'], census)
    # JSON sorts dictionary keys, reversing the two summands relative to the
    # original execution order. Permit only floating summation roundoff, never
    # a changed timeout/headroom/budget decision.
    estimate = dict(report['estimate'])
    seconds = estimate.pop('measured_extrapolated_seconds')
    expected = dict(recomputed)
    expected_seconds = expected.pop('measured_extrapolated_seconds')
    require(estimate == expected and math.isclose(seconds, expected_seconds, rel_tol=0., abs_tol=1e-8),
            'Resource estimate changed')
    return {'status': 'resource_metadata_verified_not_production_approval', 'execution': NAME,
            'matched_updates_per_view': 8, 'initialization_sha256': initial_sha,
            'profile_validation_ids': census['profile_validation_ids'], 'estimate': recomputed,
            'timing': report['timing'], 'validation_probability_bytes': census['validation_probability_bytes'],
            'limitations': 'Small JSON and reviewed execution evidence only; smoke checkpoints/arrays are not '
                          'independently replayed locally. No efficacy claim. Rehash raw/cache/original W0 '
                          'before production; production checkpoint/tensor/output audit remains mandatory.'}


def settlement_review(ledger, apps, launch):
    budget.validate_authority(ledger)
    spent, reserved = budget.totals(ledger)
    require(not reserved and not any(r.get('open') for r in ledger['reservations']), 'Unsettled reservation')
    entries = [e for e in ledger['entries'] if e.get('job') == JOB]
    reservations = [r for r in ledger['reservations'] if r.get('job') == JOB]
    require(len(entries) == len(reservations) == 1 and
            entries[0]['status'] == reservations[0]['status'] == 'complete', 'Smoke not settled complete')
    require(abs(spent-ledger['estimated_spent_usd']) < 1e-6 and
            abs(90-spent-ledger['remaining_operating_usd']) < 1e-6, 'Ledger summaries inconsistent')
    own = [a for a in apps if a.get('app_id') == launch['app_id']]
    require(len(own) == 1 and own[0]['state'] == 'stopped' and str(own[0]['tasks']) == '0',
            'Smoke app not stopped')
    require(all(a['state'] == 'stopped' and str(a['tasks']) == '0' for a in apps), 'Another app active')
    return {'settled_usd': spent, 'reserved_usd': reserved, 'operating_available_usd': 90-spent,
            'basis': 'Conservative ledger allocations, not provider invoice'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apps', required=True)
    args = parser.parse_args()
    out = REPO/'campaigns/elva_20261127/run_outputs'; root = out/'remote'/NAME
    require(not any((root/x).exists() for x in ('FAILED.json', 'cache/FAILED.json', 'results/FAILED.json')),
            'Preserved failure prevents resource acceptance')
    review = q.read(root/'review.json'); launch = q.read(out/(NAME+'_launch.json'))
    require(q.patches.file_hash(root/'review.json') == launch['review_sha256'] and
            review == q.read(out/(NAME+'_review.json')), 'Launched review changed')
    q.verify_source_files(REPO, review['source_files'])
    require(q.p.source_digest() == q.TRAINING_SHA, 'Frozen fibroid source changed')
    split_path = out/'remote/paired_repair_v2/results/split_ids.json'
    require(q.patches.file_hash(split_path) == review['split_file_sha256'], 'Original split changed')
    split = q.read(split_path); manifest = q.read(root/'cache/MANIFEST.json')
    sha = q.patches.file_hash(root/'cache/MANIFEST.json')
    cache = cache_review(manifest, q.read(root/'cache/CACHE_COMPLETE.json'), sha, split)
    initial = q.load_initial(REPO/'campaigns/elva_20261116/run_outputs/elva_campaign_20261116/'
                            'immutable_w0/standard_s1_fold0_best.pt')
    streams = {arm: q.read(root/'results/profile'/(arm+'_streams.json')) for arm in q.patches.ARMS}
    result = evidence_review(q.read(root/'results/SMOKE_COMPLETE.json'), manifest,
        q.read(root/'results/WORKLOAD.json'), streams, review, review_sha=launch['review_sha256'],
        manifest_sha=sha, initial_sha=q.parameter_digest(initial), split=split)
    result['cache'] = cache
    result['budget'] = settlement_review(q.read(out/'native_smoke_ledger_latest.json'),
                                        q.read(args.apps), launch)
    result['evidence_sha256'] = {str(p.relative_to(root)): q.patches.file_hash(p)
                                for p in sorted(root.rglob('*.json')) if p.name != 'PARTIAL.json'}
    target = out/(NAME+'_resource_metadata_review.json')
    require(not target.exists(), 'Do not overwrite completed resource review')
    q.p.atomic_write_json(target, result)
    print(__import__('json').dumps(result, indent=2))


if __name__ == '__main__':
    main()
