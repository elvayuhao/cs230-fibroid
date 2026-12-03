import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import test_lr_diagnostic as original
from test_paired_continuation import fixture
from campaigns.elva_20261127 import lr_runner_v2 as lr
from campaigns.elva_20261127 import launch_lr_v2 as launch
from campaigns.elva_20261127 import budget_v2 as b


def test_v2_actual_optimizer_streams_bn_and_resume(fixture, monkeypatch):
    monkeypatch.setattr(original,'lr',lr)
    original.test_lr_controls_real_optimizer_and_same_streams(fixture)


def test_v2_config_and_stream_fail_closed(fixture, monkeypatch):
    monkeypatch.setattr(original,'lr',lr)
    original.test_lr_rejects_other_config_changes(fixture,'batch_size')
    original.test_lr_rejects_wrong_protocol(fixture,'lr')
    original.test_lr_stream_corruption_and_suppression_rejected(fixture)
    original.test_lr_rejects_unapproved_arm_and_path(fixture)


def test_durable_entrypoint_spawns_without_local_wait(tmp_path,capsys):
    source=(launch.REPO/'campaigns/elva_20261127/modal_lr_v2.py').read_text()
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    node.decorator_list=[]
    called=[]
    class Function:
        def spawn(self,text):
            called.append(text)
            return SimpleNamespace(object_id='fc-Durable123')
        def remote(self,*args):raise AssertionError('Synchronous invocation prohibited')
    scope={'diagnostic':Function(),'Path':Path,'json':json,'NAME':lr.EXECUTION}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<entrypoint>','exec'),scope)
    path=tmp_path/'review.json';path.write_text('{"review":true}')
    scope['launch'](str(path))
    assert called==[path.read_text()]
    assert json.loads(capsys.readouterr().out)=={'submitted':True,'execution':lr.EXECUTION,
        'function_call_id':'fc-Durable123'}
    # Both detach and spawn are needed for this deliberately bounded app.
    assert "'--detach'" in (launch.REPO/'campaigns/elva_20261127/launch_lr_v2.py').read_text()


@pytest.mark.parametrize('key',['invocation','execution','rates','execution_files','runner_sha256',
    'test_report_sha256','reservation_max_usd','primary_endpoint','user_authorized_continuation'])
def test_v2_review_rejects_drift(key,monkeypatch):
    monkeypatch.setattr(original,'lr',lr);monkeypatch.setattr(original,'launch',launch)
    review=original.valid_review();review['invocation']='spawn'
    files=copy.deepcopy(review['execution_files'])
    launch.check_review(review,files,'junit',250)
    review[key]='invalid'
    with pytest.raises(RuntimeError):launch.check_review(review,files,'junit',250)


def oldledger():
    return {'entries':[{'job':'prior','estimated_usd':33.5}], 'reservations':[],
        'estimated_spent_usd':33.5,'reserved_usd':0,'remaining_operating_usd':6.5}


def test_budget_expansion_preserves_charges_and_buffer():
    old=oldledger();before=copy.deepcopy(old);new=b.amendment(old,'a'*64)
    assert old==before and new['entries']==old['entries'] and new['reservations']==old['reservations']
    assert new['estimated_spent_usd']==33.5 and new['remaining_operating_usd']==56.5
    assert new['authorized_total_usd']==100 and new['operating_cap_usd']==90 and new['buffer_usd']==10
    assert b.preflight(new,'pilot',launch.RESERVE)==pytest.approx(52.833333333)
    with pytest.raises(RuntimeError):b.amendment(new,'b'*64)
    with pytest.raises(RuntimeError):b.preflight(new,'pilot',57)
    with pytest.raises(RuntimeError):b.preflight(new,'prior',1)
    with pytest.raises(RuntimeError):b.preflight(new,'pilot',1,True)
    new['reservations'].append({'job':'pilot','open':True,'reserved_usd':launch.RESERVE})
    b.refresh(new)
    assert new['remaining_operating_usd']==pytest.approx(52.833333333)
    with pytest.raises(RuntimeError):b.preflight(new,'other',1)


@pytest.mark.parametrize('key',['authorized_total_usd','operating_cap_usd','buffer_usd','authorization_amendments',
                              'estimated_spent_usd','reserved_usd','remaining_operating_usd'])
def test_budget_fails_closed_on_modified_authority_or_summary(key):
    new=b.amendment(oldledger(),'a'*64);new[key]=[] if key=='authorization_amendments' else 1000
    with pytest.raises(RuntimeError):b.preflight(new,'pilot',1)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1])
def test_budget_nonfinite_or_negative_rejected(bad):
    new=b.amendment(oldledger(),'a'*64)
    with pytest.raises(RuntimeError):b.preflight(new,'pilot',bad)
    new['entries'][0]['estimated_usd']=bad
    with pytest.raises(RuntimeError):b.refresh(new)
