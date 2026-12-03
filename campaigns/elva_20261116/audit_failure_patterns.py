"""Local read-only analysis of archived validation labels and prediction PNGs.

No inference, fitting, test loading, network calls or source-data modification.
Original GPU detection records supply reported component detection outcomes.
Local PNGs supply pixel overlap; their small cross-device differences are kept
separate from original aggregate experiment scores.
"""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from fibroid.metrics import label_lesions

ROOT = Path(__file__).resolve().parent / 'run_outputs'
BROWSER = ROOT / 'results_browser_20261124'
OUT = ROOT / 'failure_patterns_20261124'
ARMS = ['control', 'random5', 'rsc5']


def grouped(rows, conditions):
    result = {}
    for name, condition in conditions:
        selected = [r for r in rows if condition(r)]
        result[name] = {'n': len(selected), 'detected': {
            a: sum(r['original_detected'][a] for r in selected) for a in ARMS}}
    return result


def main():
    manifest = json.loads((BROWSER / 'full_validation_export.json').read_text())
    assert manifest['split'] == 'validation' and manifest['n_patients'] == 36
    original = {}
    for arm in ARMS:
        paths = list((ROOT / 'stage2_downloads' / arm).glob('*/fold0/validation_diagnostics.json'))
        assert len(paths) == 1
        original[arm] = {p['id']: p for p in json.loads(paths[0].read_text())['best']['patients']}
    rows, patients = [], []
    fp_by_label = {a: np.zeros(5, dtype=np.int64) for a in ARMS}
    parity_mismatches = []
    end_vs_middle = {a: {'end_tp': 0, 'end_gt': 0, 'middle_tp': 0, 'middle_gt': 0} for a in ARMS}
    for patient in manifest['patients']:
        pid = patient['id']
        with np.load(BROWSER / 'validation_cache' / f'{pid}.npz') as cache:
            labels = cache['mask']
        gt = labels == 3
        connected, count = label_lesions(gt)
        predictions = {}
        for arm in ARMS:
            predictions[arm] = np.stack([
                np.asarray(Image.open(BROWSER / 'dist' / sl['prediction'])) > 0
                for sl in patient['models'][arm]['slices']])
            assert predictions[arm].shape == gt.shape
            fp_by_label[arm] += np.bincount(labels[predictions[arm] & ~gt], minlength=5)
            assert len(original[arm][pid]['lesions']) == count
        component_rows = []
        for index, region in enumerate(ndimage.find_objects(connected), start=1):
            component = connected[region] == index
            areas = component.sum((1, 2))
            largest_z = int(areas.argmax())
            coords = np.argwhere(component[largest_z])
            elongation = None
            if len(coords) >= 10:
                eigenvalues = np.linalg.eigvalsh(np.cov(coords.T))
                if eigenvalues[0] > 1e-8:
                    elongation = float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))
            voxels = int(component.sum())
            row = {'patient': pid, 'component': index, 'voxels': voxels,
                   'occupied_slices': int((areas > 0).sum()),
                   'largest_slice_pixels': int(areas.max()),
                   'largest_slice_axis_ratio': elongation,
                   'original_detected': {}, 'local_tp_voxels': {}, 'original_detection_score': {}}
            for arm in ARMS:
                record = original[arm][pid]['lesions'][index - 1]
                assert record['voxels'] == voxels
                pred_region = predictions[arm][region]
                overlap = pred_region & component
                tp = int(overlap.sum())
                row['original_detected'][arm] = bool(record['detected'])
                row['original_detection_score'][arm] = record['score']
                row['local_tp_voxels'][arm] = tp
                if (tp >= np.ceil(.1 * voxels)) != record['detected']:
                    parity_mismatches.append([pid, index, arm])
                if row['occupied_slices'] >= 3:
                    for name, inds in [('end', [0, len(areas) - 1]), ('middle', list(range(1, len(areas) - 1)))]:
                        end_vs_middle[arm][f'{name}_tp'] += int(overlap[inds].sum())
                        end_vs_middle[arm][f'{name}_gt'] += int(component[inds].sum())
            rows.append(row)
            component_rows.append(row)
        patients.append({'id': pid, 'n_components': count,
                         'dice': {a: original[a][pid]['dice'] for a in ARMS},
                         'missed_components': {a: sum(not r['original_detected'][a] for r in component_rows) for a in ARMS}})
    assert len(rows) == 176
    sizes = [('1-24', lambda r: r['voxels'] <= 24.5),
             ('25-100', lambda r: 24.5 < r['voxels'] <= 100),
             ('101-500', lambda r: 100 < r['voxels'] <= 500),
             ('501-2000', lambda r: 500 < r['voxels'] <= 2000),
             ('>2000', lambda r: r['voxels'] > 2000)]
    slice_spans = [('one slice', lambda r: r['occupied_slices'] == 1),
                   ('two slices', lambda r: r['occupied_slices'] == 2),
                   ('3+ slices', lambda r: r['occupied_slices'] >= 3)]
    shapes = [('<1.5', lambda r: r['largest_slice_axis_ratio'] is not None and r['largest_slice_axis_ratio'] < 1.5),
              ('1.5-2', lambda r: r['largest_slice_axis_ratio'] is not None and 1.5 <= r['largest_slice_axis_ratio'] < 2),
              ('>=2', lambda r: r['largest_slice_axis_ratio'] is not None and r['largest_slice_axis_ratio'] >= 2)]
    result = {'scope': '36 validation patients, 824 slices; same three Stage-2 best checkpoints',
              'method': 'Exploratory descriptive analysis; 3D six-connected components, not adjudicated individual fibroids. Detection requires >=10% GT component coverage at threshold .5. Size/shape in resized voxel/pixel coordinates, not millimeters. Shapes use largest cross-section, minimum 10 pixels. No test data loaded.',
              'parity_mismatches_detection': parity_mismatches,
              'by_voxel_size': grouped(rows, sizes), 'by_slice_span': grouped(rows, slice_spans),
              'by_elongation': grouped(rows, shapes),
              'elongation_within_size': {name: grouped([r for r in rows if cond(r)], shapes) for name, cond in sizes},
              'all_arms_miss': sum(not any(r['original_detected'].values()) for r in rows),
              'all_arms_detect': sum(all(r['original_detected'].values()) for r in rows),
              'local_zero_overlap_components': {a: sum(r['local_tp_voxels'][a] == 0 for r in rows) for a in ARMS},
              'zero_dice_patients': {a: [p['id'] for p in patients if p['dice'][a] == 0] for a in ARMS},
              'high_dice_but_misses': {a: [p for p in patients if p['dice'][a] >= .8 and p['missed_components'][a] > 0] for a in ARMS},
              'high_dice_count': {a: sum(p['dice'][a] >= .8 for p in patients) for a in ARMS},
              'fp_voxels_by_reference_label': {a: {name: int(v) for name, v in zip(['background', 'uterine_wall', 'uterine_cavity', 'myoma', 'nabothian_cyst'], counts)} for a, counts in fp_by_label.items()},
              'end_vs_middle_voxel_counts': end_vs_middle, 'patients': patients, 'components': rows}
    OUT.mkdir(exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    summary = {k: v for k, v in result.items() if k not in ['patients', 'components', 'high_dice_but_misses']}
    summary['high_dice_with_miss_count'] = {a: len(p) for a, p in result['high_dice_but_misses'].items()}
    print(json.dumps(summary, indent=2))
    print('Saved:', OUT / 'audit.json')


if __name__ == '__main__':
    main()
