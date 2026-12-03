import ast
import copy
from pathlib import Path
import pytest
from campaigns.elva_20261127 import native_smoke_v2 as v
from test_native_launch_contract import fixture


def review():
    r,files=fixture();files={**files,**{name:'d'*64 for name in v.FILES if name not in files}}
    r.update(execution=v.NAME,source_files=files,include_source=False,repair_of='native_smoke_v1',prior_failure_sha256='e'*64)
    return r,files


def test_v2_inherits_original_resource_science_and_budget_guards():
    r,files=review();v.check_review(r,files,tests=450,junit_sha='a'*64)
    assert v.NAME!='native_smoke_v1' and v.RESERVE==pytest.approx(1.6666666667)
    for field,value in [('include_source',True),('repair_of','unknown'),('execution','native_smoke_v1'),
                        ('prior_failure_sha256',''),('tests_failed',1),('timeout_seconds',3600),
                        ('source_files',{})]:
        bad=copy.deepcopy(r);bad[field]=value
        with pytest.raises(ValueError):v.check_review(bad,files)


def test_exact_allowlist_excludes_dynamic_campaign_artifacts():
    assert len(v.FILES)==len(set(v.FILES))==16
    assert all(Path(f).suffix=='.py' and 'run_outputs' not in Path(f).parts for f in v.FILES)
    src=Path(v.__file__).read_text();tree=ast.parse(src)
    app=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='app' for t in n.targets))
    assert any(k.arg=='include_source' and isinstance(k.value,ast.Constant) and k.value.value is False for k in app.value.keywords)
    exp=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='experiment')
    deco=exp.decorator_list[0]
    assert any(k.arg=='include_source' and k.value.value is False for k in deco.keywords)
    assert '.add_local_dir(' not in src and ".add_local_python_source('campaigns')" not in src
    launch=Path(v.__file__).with_name('launch_native_smoke_v2.py').read_text()
    assert 'native_smoke_v1_failure.json' in launch and 'prior_failure_sha256' in launch
    assert 'native_smoke_v2::launch' in launch and '--detach' in launch


def test_v2_keeps_old_review_intact_and_binds_added_files():
    r,files=review();old=copy.deepcopy(r)
    v.check_review(r,files);assert r==old
    files[v.RELATIVE]='x'*64
    with pytest.raises(ValueError,match='hash'):v.check_review(r,files)
