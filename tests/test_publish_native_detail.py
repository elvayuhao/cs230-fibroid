"""Synthetic completed evidence and fake W&B only. Never publish or load MRI."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
from campaigns.elva_20261127 import publish_native_detail as p
from tests.test_native_result_gate import fixture as base_fixture, write


def fixture(out):
    root, audit, app, ledger, inventory = base_fixture(out)
    for item in audit['results']:
        arm = item['arm']
        path = root / 'results' / arm / 'history.json'
        history = p.gate.read(path)
        for row in history:
            row.update({k.replace('final/', 'val/'): v
                for k, v in item['results']['final']['summary'].items()})
            row['val/patient_dice'] = row['val/dice']
        write(path, history)
        audit['artifact_inventory'][arm + '/history.json'] = p.gate.sha(path)
        inventory[arm + '/history.json'] = path.stat().st_size
    audit['artifact_inventory_sha256'] = p.gate.json_sha(audit['artifact_inventory'])
    write(root / 'NATIVE_AUDIT.json', audit)
    bindings = {}
    for item in audit['results']:
        for phase, name in (('best', 'best.pt'), ('final', 'last.pt')):
            path = item['arm'] + '/' + name
            bindings[path] = {'file_sha256': audit['artifact_inventory'][path],
                'model_sha256': item['results'][phase]['checkpoint_model_sha256'],
                'epoch': item['results'][phase]['epoch']}
    # Explicit synthetic fixture; the production helper NEVER creates this.
    write(root / 'supervisor_acceptance.json', {'status': 'accepted', 'execution': p.gate.EXECUTION,
        'audit_sha256': p.gate.sha(root / 'NATIVE_AUDIT.json'), 'app_stopped': True,
        'reservation_settled': True, 'actual_checkpoints_inspected': True,
        'checkpoint_bindings': bindings, 'note': 'Synthetic test, not actual checkpoint inspection'})
    return root, (app, ledger, inventory)


def fake_client(*, private=True, error=None):
    logs, calls, finishes = [], [], []
    class Summary(dict):
        # Match the installed SDK's positional-dict-only Summary.update API.
        def update(self, d): super().update(d)
    summary = Summary()

    class Table:
        def __init__(self, columns): self.columns, self.data = columns, []
        def add_data(self, *values):
            assert len(values) == len(self.columns)
            self.data.append(values)

    def log(row):
        if error == 'log': raise RuntimeError('fixture log failure')
        logs.append(copy.deepcopy(row))
        for k, v in row.items():
            if isinstance(v, Table): summary[k] = {'nrows': len(v.data), 'ncols': len(v.columns)}

    run = SimpleNamespace(summary=summary, log=log, define_metric=lambda *a, **k: None,
                          finish=lambda **kw: finishes.append(kw))
    def init(**kwargs):
        calls.append(kwargs)
        if error == 'init': raise RuntimeError('fixture init failure')
        return run

    def scan_history(**kw):
        rows = copy.deepcopy(logs)
        if error == 'readback': rows[1]['epoch'] = 99
        return iter(rows)

    read_run = SimpleNamespace(summary=summary, scan_history=scan_history)
    api = SimpleNamespace(
        client=SimpleNamespace(execute=lambda query: {'project': {'name': p.PROJECT,
            'access': 'PRIVATE' if private else 'PUBLIC'}}),
        run=lambda path: read_run)
    client = SimpleNamespace(init=init, Table=Table, Settings=lambda **kw: kw)
    return client, api, calls, logs, finishes


def test_payload_numbers_pairs_and_initial_curves_without_side_effects(tmp_path):
    root, snapshots = fixture(tmp_path)
    files = {x: p.gate.sha(x) for x in tmp_path.rglob('*') if x.is_file()}
    before = np.random.get_state()
    payload = p.build_payload(tmp_path, *snapshots)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert {x: p.gate.sha(x) for x in tmp_path.rglob('*') if x.is_file()} == files
    assert payload['primary_endpoint'] == 'final_epoch12'
    assert payload['medical_images_uploaded'] is False
    assert len(payload['curves']) == 13
    assert {k: len(v) for k, v in payload['tables'].items()} == {
        'metrics': 4, 'patients': 144, 'paired_patients': 72, 'paired_summary': 2}
    assert [r[0] for r in payload['tables']['paired_summary']] == ['final', 'best']
    assert payload['tables']['paired_summary'][0][4:7] == pytest.approx([.02, .02, .02])
    assert payload['tables']['paired_summary'][0][7:] == [36, 0]
    assert payload['curves'][0]['learning/reduced_detail/val/patient_dice'] == pytest.approx(.1)
    assert payload['curves'][0]['learning/native_detail/val/patient_dice'] == pytest.approx(.11)
    assert not (root / 'numeric_publication.json').exists()


@pytest.mark.parametrize('fault', ['missing', 'status', 'execution', 'audit', 'app', 'settlement',
                                 'checkpoints', 'binding', 'missing_binding'])
def test_separate_supervisor_acceptance_required(tmp_path, fault):
    root, snapshots = fixture(tmp_path)
    path = root / 'supervisor_acceptance.json'
    a = p.gate.read(path)
    if fault == 'missing': path.unlink()
    else:
        if fault == 'status': a['status'] = 'pending'
        if fault == 'execution': a['execution'] = 'other'
        if fault == 'audit': a['audit_sha256'] = 'bad'
        if fault == 'app': a['app_stopped'] = False
        if fault == 'settlement': a['reservation_settled'] = False
        if fault == 'checkpoints': a['actual_checkpoints_inspected'] = False
        if fault == 'binding': a['checkpoint_bindings']['native_detail/last.pt']['epoch'] = 11
        if fault == 'missing_binding': a['checkpoint_bindings'].pop('reduced_detail/best.pt')
        write(path, a)
    client, api, calls, _, _ = fake_client()
    with pytest.raises((ValueError, FileNotFoundError)):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert calls == [] and not (root / 'numeric_publication.json').exists()


def test_private_project_refusal_before_claim_or_upload(tmp_path):
    root, snapshots = fixture(tmp_path)
    client, api, calls, _, _ = fake_client(private=False)
    with pytest.raises(ValueError, match='Private own'):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert not calls and not (root / 'numeric_publication.json').exists()


def test_still_running_refused_before_client_access(tmp_path):
    root, snapshots = fixture(tmp_path)
    snapshots[0]['state'] = 'ephemeral (detached)'
    client, api, calls, _, _ = fake_client()
    with pytest.raises(ValueError, match='stopped'):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert not calls and not (root / 'numeric_publication.json').exists()


def test_full_fake_publication_readback_and_duplicate_refusal(tmp_path):
    root, snapshots = fixture(tmp_path)
    client, api, calls, logs, finishes = fake_client()
    receipt = p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert receipt['status'] == 'finished_verified'
    assert receipt['readback']['history_rows'] == 14 and receipt['readback']['curve_rows'] == 13
    assert receipt['readback']['table_rows'] == {'metrics': 4, 'patients': 144,
                                               'paired_patients': 72, 'paired_summary': 2}
    assert calls[0]['entity'] == p.ENTITY and calls[0]['project'] == p.PROJECT
    assert calls[0]['resume'] == 'never' and calls[0]['settings']['base_url'] == p.BASE
    assert len(calls) == 1 and finishes == [{}]
    assert p.gate.read(root / 'numeric_publication.json') == receipt
    assert all(not isinstance(v, (bytes, bytearray)) for row in logs[:13] for v in row.values())
    with pytest.raises(FileExistsError):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert len(calls) == 1


@pytest.mark.parametrize('error,status', [('init', 'failed'), ('log', 'failed'),
                                        ('readback', 'uploaded_readback_failed')])
def test_failure_receipt_retained_no_automatic_retry(tmp_path, error, status):
    root, snapshots = fixture(tmp_path)
    client, api, calls, _, _ = fake_client(error=error)
    with pytest.raises((RuntimeError, ValueError)):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert p.gate.read(root / 'numeric_publication.json')['status'] == status
    with pytest.raises(FileExistsError):
        p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    assert len(calls) == 1


def test_readback_checks_table_counts_not_only_summary_marker(tmp_path):
    _, snapshots = fixture(tmp_path)
    client, api, _, _, _ = fake_client()
    p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    api.run('').summary['comparison/patients']['nrows'] = 143
    with pytest.raises(ValueError, match='table row/column'):
        p.verify_readback(api, p.build_payload(tmp_path, *snapshots))


def test_readback_checks_numeric_values_not_only_epochs(tmp_path):
    _, snapshots = fixture(tmp_path)
    client, api, _, logs, _ = fake_client()
    p.publish(tmp_path, snapshots=snapshots, client=client, api=api)
    logs[1]['learning/native_detail/val/lesion_recall'] = .01
    with pytest.raises(ValueError, match='numerical curve'):
        p.verify_readback(api, p.build_payload(tmp_path, *snapshots))


def test_missing_acceptance_prevents_even_network_snapshot(tmp_path, monkeypatch):
    root, _ = fixture(tmp_path)
    (root / 'supervisor_acceptance.json').unlink()
    def forbidden(*a, **kw): raise AssertionError('No network or CLI needed')
    monkeypatch.setattr(p.subprocess, 'run', forbidden)
    with pytest.raises(FileNotFoundError): p.fresh_snapshots(tmp_path)
