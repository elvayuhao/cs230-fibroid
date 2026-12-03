import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from campaigns.elva_20261127 import texture_presentation as gate
from campaigns.elva_20261127 import build_texture_dashboard as dashboard
from campaigns.elva_20261127 import publish_texture_diagnostic as pub


@pytest.fixture(scope='module')
def evidence():
    return gate.load_evidence()


def test_real_artifact_gate_and_same_cohort(evidence):
    assert len(evidence['same_eight_comparison']) == 9
    assert all(r['n'] == 8 for r in evidence['same_eight_comparison'])
    assert [r['positive'] for r in evidence['same_eight_comparison'][:3]] == [4,5,6]
    assert evidence['summary']['optimizer_updates'] == 0


@pytest.mark.parametrize('target', ['AUDIT.json','summary.json','output_hashes.json','panel.png','counterfactual_texture.py','verified_summary.json'])
def test_reject_changed_evidence(monkeypatch, target):
    original = gate.sha
    def changed(path):
        return '0'*64 if Path(path).name == target else original(path)
    monkeypatch.setattr(gate,'sha',changed)
    with pytest.raises(RuntimeError):gate.load_evidence()


def test_missing_cohort_member_fails(evidence):
    with pytest.raises(RuntimeError,match='coverage'):
        gate.aggregate(evidence['summary']['rows'][1:],'texture')


def test_dashboard_keeps_exclusions_and_no_remote_images(evidence):
    page = dashboard.render(evidence)
    assert page.count('<img ') == 8
    assert page.count('不满足规则 · 保留失败') == 4
    assert page.count('class="case"') == 12
    assert '不是分割预测' in page and '不能启动 CF-guided hardship' in page
    assert 'src="https:' not in page and 'src="http:' not in page
    assert '同样8位' in page and '绝对改动幅度可能不同' in page


def test_numeric_tables_complete_no_image_payload(evidence):
    tables = pub.tables(evidence)
    assert [len(rows) for cols,rows in tables.values()] == [24,12,48,9]
    assert all(len(row)==len(cols) for cols,rows in tables.values() for row in rows)
    assert '.png' not in json.dumps(tables) and 'npz' not in json.dumps(tables)


def remote_fixture(evidence):
    summary = {'audit_sha256':evidence['audit_sha256'],'protected_training_allowed':False}
    for key,(cols,rows) in pub.tables(evidence).items():summary[key]={'nrows':len(rows),'ncols':len(cols)}
    history=[{'dose':r['dose'],'contrast/median_raw':r['median_raw_contrast'],'contrast/positive_cases':r['positive']} for r in evidence['summary']['aggregates']]
    run=SimpleNamespace(state='finished',summary=summary,scan_history=lambda **_:iter(history))
    def lookup(name):
        assert name==pub.PROJECT+'/'+pub.RUN_ID
        return run
    return SimpleNamespace(run=lookup),run,history


def test_readback_verifies_values_and_shapes(evidence):
    api,_,_=remote_fixture(evidence)
    assert pub.verify_remote(api,evidence)['curve_rows']==3


@pytest.mark.parametrize('drift',['state','hash','gate','table','curve','missing_curve'])
def test_readback_fails_closed(evidence,drift):
    api,run,history=remote_fixture(evidence)
    if drift=='state':run.state='running'
    if drift=='hash':run.summary['audit_sha256']='0'*64
    if drift=='gate':run.summary['protected_training_allowed']=True
    if drift=='table':run.summary['diagnostic/patient_dose']['nrows']=23
    if drift=='curve':history[0]['contrast/median_raw']=1
    if drift=='missing_curve':history.pop()
    with pytest.raises(RuntimeError):pub.verify_remote(api,evidence)


def test_existing_receipt_blocks_before_network(evidence,monkeypatch,tmp_path):
    (tmp_path/'publication.json').write_text('{}')
    monkeypatch.setattr(pub,'OUTPUT',tmp_path)
    monkeypatch.setattr(pub,'load_evidence',lambda:evidence)
    with pytest.raises(RuntimeError,match='Existing publication intent'):pub.main()
