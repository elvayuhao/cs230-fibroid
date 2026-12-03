"""Descriptive native-grid error inventory from already audited JSON only.

No inference, threshold selection, pixel loading, medical diagnosis or upload.
The caller must bind both supplied artifacts to the accepted audit inventory.
"""
import math


def summarize_errors(report, qualitative):
    patients = report['patients']
    ids = [p['id'] for p in patients]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError('Unique nonempty patients required')
    if report['phase'] != qualitative['phase'] or qualitative['threshold'] != .5:
        raise ValueError('Phase/threshold mismatch')
    rows = qualitative['rows']
    if len(rows) != qualitative['n_slices'] or qualitative['n_patients'] != len(ids):
        raise ValueError('Incomplete slice coverage')
    if set(r['patient'] for r in rows) != set(ids):
        raise ValueError('Slice membership mismatch')
    if len({(r['patient'], r['slice']) for r in rows}) != len(rows):
        raise ValueError('Duplicate slice')
    output = []
    for patient in patients:
        slices = [r for r in rows if r['patient'] == patient['id']]
        if sorted(r['slice'] for r in slices) != list(range(len(slices))):
            raise ValueError('Noncontiguous whole-volume slices')
        totals = {key: 0 for key in ('tp', 'fn', 'fp', 'fp_background', 'fp_wall')}
        for row in slices:
            if any(type(row[k]) is not int or row[k] < 0 for k in totals):
                raise ValueError('Nonnegative integer voxel counts required')
            if row['gt_pixels'] != row['tp'] + row['fn']:
                raise ValueError('GT voxel-count disagreement')
            if row['fp_background'] + row['fp_wall'] > row['fp']:
                raise ValueError('Overlapping FP label bins')
            for key in totals:
                totals[key] += row[key]
        tp, fn, fp = (totals[k] for k in ('tp', 'fn', 'fp'))
        denominator = 2 * tp + fp + fn
        dice = 2 * tp / denominator if denominator else 1.0
        if not math.isclose(dice, patient['dice'], rel_tol=0, abs_tol=1e-7):
            raise ValueError('Whole-volume slice counts disagree with patient Dice')
        lesions = patient['lesions']
        flags = []
        if tp == 0 and fn > 0:
            flags.append('zero overlap')
        if fn > tp:
            flags.append('most reference voxels missed')
        if fp > tp:
            flags.append('most predicted voxels false positive')
        output.append({
            'patient': patient['id'], 'dice': patient['dice'], **totals,
            'voxel_recall': tp / (tp + fn) if tp + fn else None,
            'voxel_precision': tp / (tp + fp) if tp + fp else None,
            'components_detected': sum(x['detected'] for x in lesions),
            'components_total': len(lesions),
            'fp_components': patient['false_positives'],
            'positive_slices': sum(r['gt_pixels'] > 0 for r in slices),
            'positive_slices_no_overlap': sum(r['gt_pixels'] > 0 and r['tp'] == 0 for r in slices),
            # Selection is for posthoc viewing only, never inference/training.
            'largest_reference_slice': max(slices, key=lambda r: (r['gt_pixels'], -r['slice']))['slice'],
            'flags': flags or ['inspect boundary and component coverage'],
        })
    return {'status': 'descriptive_audited_native_grid_errors',
            'phase': report['phase'], 'threshold_changed': False,
            'clinical_cause_inferred': False,
            'zero_overlap_patients': [r['patient'] for r in output if r['tp'] == 0 and r['fn'] > 0],
            'rows': sorted(output, key=lambda r: (r['dice'], r['patient']))}
