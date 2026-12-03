import copy
from pathlib import Path
from types import SimpleNamespace
import pytest
from tests.test_paired_dashboard import write
from tests.test_efficiency_audit import fixture as complete_fixture
from campaigns.elva_20261127 import publish_efficiency as p
from fibroid.experiment import file_sha256


def fixture(tmp_path):
    root = tmp_path / 'remote' / p.EXECUTION
    complete_fixture(root)
    reference = tmp_path / f'{p.EXECUTION}_cpu_init_reference.json'
    amendment = tmp_path / f'{p.EXECUTION}_audit_v2_review.json'
    write(reference, {'reference': {'model_sha256': 'random-digest'}})
    write(amendment, {'test': 'fixture only'})
    audit = {'status': 'efficiency_artifacts_passed', 'execution': p.EXECUTION,
             'primary_endpoint': 'final_epoch_12', 'test_pixels_loaded': 0,
             'initialization_reference_sha256': file_sha256(reference),
             'auditor_amendment_sha256': file_sha256(amendment),
             'initialization_sha256': 'random-digest', 'limitations': ['Synthetic test fixture'], 'arms': []}
    for percent, count in p.COUNTS:
        arm = f'labels{percent}'
        dice = percent / 200
        complete = {'status': 'complete', 'completed_epochs': 12, 'test_pixels_loaded': 0,
                    'initialization_sha256': 'random-digest', 'initial_random_dice': .01,
                    'best_epoch': 12, 'best_dice': dice, 'final_dice': dice}
        patients = [{'id': f'val{i:02}', 'dice': dice, 'false_positives': 1,
                     'foreground_fraction_pred': .01} for i in range(36)]
        results = {}
        for phase in ('final', 'best'):
            prefix = 'val' if phase == 'final' else 'best'
            values = [dice, .4, .3, 1., .01, .01, float(count), count]
            summary = {f'{prefix}/{key}': value for key, value in zip(p.METRICS, values)}
            results[phase] = {'patients': copy.deepcopy(patients), 'summary': summary}
        audit['arms'].append({'arm': arm, 'label_percent': percent, 'train_patients': count,
                             'complete': complete, 'results': results,
                             'small_voxel_cutoff_subset_specific': float(count)})
        write(root / 'results' / arm / 'COMPLETE.json', complete)
        hist = [{'epoch': i, 'val/dice': dice, 'val/lesion_recall': .4,
                 'val/false_positives_per_patient': 1., 'val/mean_foreground_fraction_pred': .01,
                 'train/loss': 1. / i} for i in range(1, 13)]
        write(root / 'results' / arm / 'history.json', hist)
    write(root / 'EFFICIENCY_AUDIT.json', audit)
    return root, audit


def test_accept_and_pair(tmp_path):
    root, audit = fixture(tmp_path)
    assert p.accepted(tmp_path)[2] == audit
    rows = p.paired_rows(audit)
    assert len(rows) == 6
    assert rows[0]['control'] == 'labels100' and rows[0]['method'] == 'labels10'
    assert rows[0]['mean_paired_dice_delta'] == pytest.approx(-.45)
    assert all('Subset minus 100%' in r['note'] for r in rows)


@pytest.mark.parametrize('fault', ['status', 'test', 'endpoint', 'reference', 'amendment', 'init',
                                 'arm_order', 'counts', 'epochs', 'missing_arm', 'patient',
                                 'patient_duplicate', 'nonfinite', 'mean', 'cutoff', 'failure'])
def test_rejects_unaccepted_or_changed_evidence(tmp_path, fault):
    root, audit = fixture(tmp_path)
    arm = audit['arms'][0]
    if fault == 'status': audit['status'] = 'pending'
    elif fault == 'test': audit['test_pixels_loaded'] = 1
    elif fault == 'endpoint': audit['primary_endpoint'] = 'best'
    elif fault == 'reference': audit['initialization_reference_sha256'] = 'wrong'
    elif fault == 'amendment': audit['auditor_amendment_sha256'] = 'wrong'
    elif fault == 'init': arm['complete']['initialization_sha256'] = 'wrong'
    elif fault == 'arm_order': audit['arms'].reverse()
    elif fault == 'counts': arm['train_patients'] = 22
    elif fault == 'epochs': arm['complete']['completed_epochs'] = 11
    elif fault == 'missing_arm': (root / 'results/labels50/COMPLETE.json').unlink()
    elif fault == 'patient': arm['results']['best']['patients'][0]['id'] = 'other'
    elif fault == 'patient_duplicate': arm['results']['final']['patients'][0]['id'] = 'val01'
    elif fault == 'nonfinite': arm['results']['final']['summary']['val/lesion_recall'] = float('nan')
    elif fault == 'mean': arm['results']['final']['patients'][0]['dice'] = .9
    elif fault == 'cutoff': arm['small_voxel_cutoff_subset_specific'] = 10000
    elif fault == 'failure': write(root / 'FAILED.json', {'error': 'preserved failure'})
    write(root / 'EFFICIENCY_AUDIT.json', audit)
    with pytest.raises((RuntimeError, AssertionError, FileNotFoundError)):
        p.accepted(tmp_path)


def test_publication_lock_never_overwrites(tmp_path):
    root, _ = fixture(tmp_path)
    path = root / 'EFFICIENCY_AUDIT.json'
    _, receipt = p.claim_publication(root, path)
    assert receipt['medical_images_uploaded'] is False
    with pytest.raises(FileExistsError): p.claim_publication(root, path)


def test_numeric_publisher_with_fake_client(tmp_path, monkeypatch):
    root, _ = fixture(tmp_path)
    logged = []
    artifacts = []
    finishes = []
    inits = []

    class Table:
        def __init__(self, columns): self.columns, self.data = columns, []
        def add_data(self, *values):
            assert len(values) == len(self.columns)
            self.data.append(values)

    class Artifact:
        def __init__(self, name, type): self.paths = []
        def add_file(self, path):
            assert Path(path).suffix == '.json'
            self.paths.append(path)

    run = SimpleNamespace(summary={}, log=logged.append, define_metric=lambda *a, **k: None,
                          log_artifact=artifacts.append, finish=lambda **k: finishes.append(k))
    def init(**kwargs):
        inits.append(kwargs)
        return run
    fake = SimpleNamespace(init=init, Table=Table, Artifact=Artifact, Image=lambda path: path)
    monkeypatch.setitem(__import__('sys').modules, 'wandb', fake)
    p.publish(tmp_path)
    assert len(inits) == 1 and inits[0]['entity'] == 'elvayu-stanford-university'
    assert inits[0]['project'] == 'umd-fibroid' and inits[0]['resume'] == 'never'
    assert len(logged) == 14 and [r['epoch'] for r in logged[:-1]] == list(range(13))
    end = logged[-1]
    assert len(end['comparison/metrics'].data) == 8
    assert len(end['comparison/paired_patients'].data) == 288
    assert len(end['comparison/paired_Dice_vs100'].data) == 6
    assert all(Path(path).suffix == '.json' for art in artifacts for path in art.paths)
    assert (root / 'audited_learning_curves.png').is_file()
    assert p.read(root / 'publication.json')['status'] == 'finished'
    assert finishes == [{}]
    with pytest.raises(FileExistsError): p.publish(tmp_path)
    assert len(inits) == 1
