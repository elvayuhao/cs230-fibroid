import ast
from pathlib import Path
import pytest
from campaigns.elva_20261127 import launch_efficiency as l


def fixture():
    files={f:str(i)*64 for i,f in enumerate(l.FILES)}
    r={'status':'approved_random_initialization_label_budget_pilot','execution':l.EXECUTION,
       'user_authorized_continuation':True,'pretrained':False,'test_pixels_loaded':0,
       'label_counts':[21,51,102,204],'primary_endpoint':'final_epoch_12','execution_files':files,
       'runner_files':{Path(k).name:v for k,v in files.items() if Path(k).name in ('efficiency_runner.py','native_patches.py','budget_v2.py')},
       'reservation_max_usd':l.RESERVE,'test_report_sha256':'a'*64,'tests_passed':322,'tests_failed':0,
       'invocation':'spawn','required_evidence':{k:'b'*64 for k in l.REQUIRED}}
    return r,files


def test_valid_review():
    r,files=fixture();l.check_review(r,files,'a'*64,322)
    assert l.RESERVE==pytest.approx(4.6666666667)


@pytest.mark.parametrize('key,value',[('pretrained',True),('test_pixels_loaded',1),('label_counts',[20,50,100,200]),
    ('invocation','remote'),('required_evidence',{}),('runner_files',{}),('tests_failed',1),('reservation_max_usd',0)])
def test_fail_closed_review(key,value):
    r,files=fixture();r[key]=value
    with pytest.raises(RuntimeError):l.check_review(r,files,'a'*64,322)


def test_durable_submission_and_resource_cap():
    path=Path(l.__file__).with_name('modal_efficiency.py');source=path.read_text();tree=ast.parse(source)
    launch=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='launch')
    assert '.spawn(' in ast.get_source_segment(source,launch) and '.remote(' not in ast.get_source_segment(source,launch)
    assert "read_only=True" in source and "retries=0" in source and "TIMEOUT=7200" in source
    assert "memory=(16384,16384)" in source and "cpu=(4,4)" in source
