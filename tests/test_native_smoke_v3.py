import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from campaigns.elva_20261127 import native_smoke_v3 as v
from test_native_launch_contract import fixture


def test_v3_review_and_science_guards():
    r,files=fixture();files={**files,**{name:'d'*64 for name in v.FILES if name not in files}}
    r.update(execution=v.NAME,source_files=files,include_source=False,repair_of='native_smoke_v2',prior_failure_sha256='e'*64)
    v.check_review(r,files,tests=450,junit_sha='a'*64)
    for field,value in [('include_source',True),('repair_of','native_smoke_v1'),('execution','native_smoke_v2'),
                        ('smoke_steps',12),('reservation_max_usd',5),('tests_failed',1)]:
        changed=copy.deepcopy(r);changed[field]=value
        with pytest.raises(ValueError):v.check_review(changed,files)
    assert len(v.FILES)==len(set(v.FILES))==19


def test_real_staged_worker_import_with_modal_forbidden(tmp_path):
    """Reproduce a plain worker process, not an SDK-injected Modal runtime."""
    stage=tmp_path/'staged_source';stage.mkdir()
    for relative in v.FILES:
        path=stage/relative;path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(v.REPO/relative,path)
    (stage/'fibroid').mkdir()
    for path in (v.REPO/'fibroid').glob('*.py'):shutil.copyfile(path,stage/'fibroid'/path.name)
    program='''
import sys, importlib.abc, runpy
from pathlib import Path
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "modal" or fullname.startswith("modal."):
            raise ModuleNotFoundError("No Modal SDK in ordinary worker")
sys.meta_path.insert(0, NoModal())
import campaigns.elva_20261127.native_smoke_worker_v3 as worker
root=Path(sys.argv[1]).resolve()
for name,module in list(sys.modules.items()):
    if (name.startswith("campaigns.elva_20261127.") or name.startswith("fibroid")) and getattr(module,"__file__",None):
        assert Path(module.__file__).resolve().is_relative_to(root), (name,module.__file__)
assert worker.NAME == "native_smoke_v3"
assert "modal" not in sys.modules
sys.argv=["native_smoke_worker_v3", "--help"]
runpy.run_module("campaigns.elva_20261127.native_smoke_worker_v3",run_name="__main__")
'''
    result=subprocess.run([sys.executable,'-c',program,str(stage)],cwd=tmp_path,
        env=dict(os.environ,PYTHONPATH=str(stage)),capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    assert '--worker-review' in result.stdout


def test_cloud_parent_and_plain_worker_are_separate():
    source=Path(v.__file__).read_text()
    assert 'include_source=False' in source
    assert "'campaigns.elva_20261127.native_smoke_worker_v3'" in source
    assert ".add_local_python_source('fibroid')" not in source
    assert "SOURCE/'fibroid'/file.name" in source
    worker=Path(v.__file__).with_name('native_smoke_worker_v3.py').read_text()
    assert 'import modal' not in worker and 'native_launch_contract' not in worker
    assert "NAME='native_smoke_v3'" in worker
    assert "paired_repair_v2/results/split_ids.json" in worker
    assert 'budget_v2 as budget' in source and 'budget_v3' not in source
