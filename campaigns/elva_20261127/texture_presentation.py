"""Read-only presentation gate for the already independently audited diagnostic."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from statistics import median

CAMPAIGN = Path(__file__).resolve().parent
OUTPUT = CAMPAIGN / 'run_outputs/counterfactual_texture_v1'
OLD = CAMPAIGN.parent / 'elva_20261116/run_outputs/stage3_qc_energy_matched_v1/independent_analysis/verified_summary.json'
AUDIT_SHA = 'cfd30906f77777b5e019a7f67ca842cbbb306ad851da18d7c2470a8337f92f68'
OLD_SHA = '3c7e45a19805c65623b1b55dead600cd047ed9d4ac42937878765c0feb2df9ab'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def aggregate(rows, method):
    result = []
    for dose in (.25, .5, 1.):
        selected = [r for r in rows if r['dose'] == dose]
        require(len(selected) == 8 and len({r['patient'] for r in selected}) == 8, 'Eight-case comparison coverage')
        result.append(dict(method=method, dose=dose, n=8,
            positive=sum(r['mean_raw_contrast'] > 0 for r in selected),
            median_raw_contrast=median(r['mean_raw_contrast'] for r in selected),
            median_normalized_contrast=median(r['mean_normalized_contrast'] for r in selected)))
    return result


def load_evidence(root=OUTPUT, old=OLD):
    root, old = Path(root), Path(old)
    require(sha(root/'AUDIT.json') == AUDIT_SHA, 'Changed independent audit')
    audit = json.loads((root/'AUDIT.json').read_text())
    require(audit['status'] == 'diagnostic_artifacts_verified_not_training_approval'
            and audit['protected_training_allowed'] is False
            and audit['source_and_output_hashes_verified'] is True, 'Diagnostic acceptance only')
    require(sha(root/'summary.json') == audit['summary_sha256'], 'Changed summary')
    require(sha(root/'output_hashes.json') == audit['inventory_sha256'], 'Changed inventory')
    inventory = json.loads((root/'output_hashes.json').read_text())
    for rel, digest in inventory.items():
        path = root/rel
        require(not Path(rel).is_absolute() and path.resolve().is_relative_to(root.resolve())
                and not path.is_symlink() and sha(path) == digest, 'Changed output: '+rel)
    summary = json.loads((root/'summary.json').read_text())
    for name, digest in summary['source_sha256'].items():
        require(sha(CAMPAIGN/name) == digest, 'Changed diagnostic source')
    require(sha(CAMPAIGN/'audit_texture_diagnostic.py') == audit['auditor_sha256'], 'Changed auditor')
    require(summary['optimizer_updates'] == summary['validation_pixels_loaded'] == summary['test_pixels_loaded'] == 0,
            'Diagnostic cannot contain training/held-out pixels')
    require(summary['model_and_bn_unchanged'] and summary['protected_training_allowed'] is False, 'Model or gate drift')
    require(len(audit['eligible_patients']) == 8 and len(audit['excluded_patients']) == 4
            and set(summary['patients']) == set(audit['eligible_patients']+audit['excluded_patients'])
            and len(summary['rows']) == 24 and len(summary['cases']) == 12, 'Coverage mismatch')
    require(sha(old) == OLD_SHA, 'Changed original negative diagnostic')
    prior = json.loads(old.read_text())
    ids = set(audit['eligible_patients'])
    comparison = aggregate(summary['rows'], 'texture_translation')
    for method in ('ring_median', 'harmonic'):
        rows = [{**r, 'mean_normalized_contrast': r['mean_norm_contrast']}
                for r in prior['rows'] if r['patient'] in ids and r['method'] == method]
        comparison += aggregate(rows, method)
    require([{k:v for k,v in r.items() if k != 'method'} for r in comparison[:3]] == summary['aggregates'],
            'Recomputed aggregates differ')
    json.dumps([summary, comparison], allow_nan=False)
    return {'summary': summary, 'audit': audit, 'same_eight_comparison': comparison,
            'audit_sha256': AUDIT_SHA, 'old_sha256': OLD_SHA}
