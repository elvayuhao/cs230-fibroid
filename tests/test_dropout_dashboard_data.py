"""No patient data/network; evidence-bound resource status and budget snapshot."""
import hashlib
import json
import pytest
from campaigns.elva_20261127 import dropout_dashboard_data as d
from campaigns.elva_20261127 import build_dashboard as builder


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    complete=tmp_path/'remote/dropout_smoke_v1/SMOKE_COMPLETE.json'
    complete_sha=write(complete, {'fixture': True})
    ledger={'estimated_spent_usd':85.6666666667,'reserved_usd':0,
            'remaining_operating_usd':4.3333333333,'authorized_total_usd':100,
            'operating_cap_usd':90,'buffer_usd':10}
    raw=json.dumps(ledger)
    ledger_sha=hashlib.sha256(raw.encode()).hexdigest()
    path=tmp_path/f'dropout_smoke_ledger_{ledger_sha}.json'
    write(path,ledger)
    review=tmp_path/'dropout_smoke_v1_supervisor_review.json'
    review_sha=write(review,dict(status='bounded_dropout_resource_smoke_supervisor_checked',
        execution='dropout_smoke_v1',efficacy_claim=False,launch_approval=False,
        smoke_artifact_sha256=complete_sha,ledger_sha256=ledger_sha,
        resource_proposal=dict(compute_io_plus_network_allowance_seconds=39545.4,
                               conservative_reservation_usd=44.9666667)))
    monkeypatch.setattr(d,'SUPERVISOR_SHA',review_sha)
    monkeypatch.setattr(d,'COMPLETE_SHA',complete_sha)
    monkeypatch.setattr(d,'LEDGER_SHA',ledger_sha)
    return tmp_path, review, complete, path


def test_absent_evidence_never_claims_acceptance(tmp_path):
    item=d.build_dropout_resource(tmp_path)
    assert not item['accepted_resource_evidence'] and item['ledger'] is None


def test_exact_smoke_still_not_efficacy_or_launch(evidence):
    item=d.build_dropout_resource(evidence[0])
    assert item['accepted_resource_evidence']
    assert not item['efficacy_claim'] and not item['launch_approval']
    assert 'NOT launched' in item['status'] and '$44.97' in item['note']


@pytest.mark.parametrize('index',[1,2,3])
def test_corrupted_evidence_fails_closed(evidence,index):
    evidence[index].write_text('{}')
    assert not d.build_dropout_resource(evidence[0])['accepted_resource_evidence']


def test_alias_rejected(evidence):
    root,review,_,_=evidence
    moved=root/'saved.json'; review.rename(moved); review.symlink_to(moved)
    assert not d.build_dropout_resource(root)['accepted_resource_evidence']


@pytest.mark.parametrize('old_spent,old_cap,old_reserved,expected',[
    (84,100,0,85.6666666667), (90,100,0,90), (84,150,0,84), (84,100,1,84)])
def test_dashboard_snapshot_does_not_regress_newer_ledger(evidence,monkeypatch,
                                                        old_spent,old_cap,old_reserved,expected):
    root=evidence[0]
    write(root/'native_detail_ledger_latest.json',dict(estimated_spent_usd=old_spent,
        authorized_total_usd=old_cap,reserved_usd=old_reserved))
    monkeypatch.setattr(builder,'OUT',root)
    monkeypatch.setattr(builder,'DIST',root/'dashboard/dist')
    builder.main()
    data=json.loads((builder.DIST/'data.js').read_text().removeprefix('window.CAMPAIGN=').removesuffix(';\n'))
    assert data['budget']['settled']==pytest.approx(expected)
    assert 'ledger' not in data['dropout_resource']
