import ast
import copy
from pathlib import Path
import pytest
from campaigns.elva_20261127 import native_launch_contract as c


def fixture():
    files={name:'b'*64 for name in c.FILES}
    review={'status':'approved_native_resource_smoke','execution':c.smoke.NAME,
        'protocol':copy.deepcopy(c.q.PROTOCOL),'smoke_steps':8,'max_cache_bytes':c.smoke.MAX_CACHE_BYTES,
        'training_source_sha256':c.q.TRAINING_SHA,'source_files':files,
        'reservation_max_usd':c.RESERVE,'timeout_seconds':c.TIMEOUT,'startup_seconds':c.STARTUP,
        'invocation':'spawn','test_pixels_loaded':0,'user_authorized_continuation':True,
        'resources':{'gpu':'A10G','cpu_max':4,'ram_max_mib':16384,'retries':0},
        'required_evidence':{r:'c'*64 for r in c.REQUIRED},'split_file_sha256':'c'*64,
        'tests_passed':450,'tests_failed':0,'tests_skipped':0,'test_report_sha256':'a'*64}
    return review,files


def test_exact_smoke_protocol_and_budget():
    review,files=fixture();c.check_review(review,files,tests=450,junit_sha='a'*64)
    assert c.RESERVE==pytest.approx(1.6666666667) and c.TIMEOUT==1800
    c.q.require_runtime_inventory(files)


@pytest.mark.parametrize('key,value',[
    ('execution','native_detail_v1'),('smoke_steps',12),('max_cache_bytes',0),('source_files',{}),
    ('invocation','remote'),('tests_failed',1),('tests_skipped',1),('tests_passed',432),
    ('reservation_max_usd',50),('startup_seconds',600),('timeout_seconds',0),
    ('test_pixels_loaded',1),('required_evidence',{}),('training_source_sha256','f'*64),
    ('split_file_sha256','f'*64),('user_authorized_continuation',False),('resources',{})])
def test_contract_rejects_changes(key,value):
    review,files=fixture();review[key]=value
    with pytest.raises(ValueError):c.check_review(review,files,tests=450,junit_sha='a'*64)


def test_invalid_hash_and_missing_runtime_dependency():
    review,files=fixture();files[next(iter(files))]='not_a_hash'
    with pytest.raises(ValueError,match='hash'):c.check_review(review,files)
    with pytest.raises(ValueError,match='runtime'):c.q.require_runtime_inventory({})


@pytest.mark.parametrize('row',[{'state':'detached','tasks':1},{'state':'stopped','tasks':1},
                              {'state':'initializing','tasks':0},{}])
def test_no_active_or_unknown_app_overlap(row):
    with pytest.raises(RuntimeError):c.check_apps_idle([row])


def test_idle_apps_and_publication_binding():
    c.check_apps_idle([]);c.check_apps_idle([{'state':'stopped','tasks':0}])
    receipt={'status':'live_readback_verified','state':'finished','execution':'efficiency_random_v1',
             'audit_sha256':'a'*64,'history_rows':14,'table_rows':{'comparison/metrics':8,
                'comparison/paired_Dice_vs100':6,'comparison/paired_patients':288},
             'native_runs':[{'arm':a,'state':'finished'} for a in ('labels10','labels25','labels50','labels100')]}
    c.check_previous_publication(receipt,'a'*64)
    with pytest.raises(ValueError):c.check_previous_publication(receipt,'b'*64)
    receipt['native_runs'][0]['state']='running'
    with pytest.raises(ValueError):c.check_previous_publication(receipt,'a'*64)


def test_cloud_wrapper_is_bounded_readonly_spawn_and_no_wandb_upload():
    path=Path(c.__file__).with_name('modal_native_smoke.py');text=path.read_text();tree=ast.parse(text)
    launch=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    launch_text=ast.get_source_segment(text,launch)
    assert '.spawn(' in launch_text and '.remote(' not in launch_text
    assert 'read_only=True' in text and 'retries=0' in text and 'max_containers=1' in text
    assert 'cpu=(4,4)' in text and 'memory=(16384,16384)' in text
    assert "TIMEOUT-90" in text and 'process.terminate()' in text and 'process.kill()' in text
    assert 'wandb.init' not in text and 'secrets=' not in text
    assert 'preflight(ledger' in text and 'max(contract.RESERVE' in text
    launcher=path.with_name('launch_native_smoke.py').read_text()
    assert '--detach' in launcher and 'function_call_id' in launcher and "'x:gz'" in launcher
