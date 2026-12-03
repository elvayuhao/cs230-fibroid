"""Fresh subprocess staging check: no runtime SDK and no source fallback."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from campaigns.elva_20261127 import dropout_smoke_contract as c


def test_actual_staged_worker_import_and_cli_without_modal(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    stage = tmp_path / 'staged_source'
    stage.mkdir()
    for relative in c.FILES:
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / relative, target)
    (stage / 'fibroid').mkdir()
    for file in (repo / 'fibroid').glob('*.py'):
        shutil.copyfile(file, stage / 'fibroid' / file.name)
    program = '''
import sys, importlib.abc, runpy
from pathlib import Path
class BlockModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "modal" or fullname.startswith("modal."):
            raise ModuleNotFoundError("Modal SDK forbidden in the plain worker")
sys.meta_path.insert(0, BlockModal())
import campaigns.elva_20261127.dropout_smoke_worker as worker
root = Path(sys.argv[1]).resolve()
for name, module in list(sys.modules.items()):
    if name.startswith(("campaigns.elva_20261127.", "fibroid")) and getattr(module, "__file__", None):
        assert Path(module.__file__).resolve().is_relative_to(root), (name, module.__file__)
assert worker.c.NAME == "dropout_smoke_v1"
assert "modal" not in sys.modules
assert "campaigns.elva_20261127.modal_dropout_smoke" not in sys.modules
sys.argv = ["dropout_smoke_worker", "--help"]
runpy.run_module("campaigns.elva_20261127.dropout_smoke_worker", run_name="__main__")
'''
    result = subprocess.run([sys.executable, '-c', program, str(stage)],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(stage)),
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '--expected-review-sha256' in result.stdout and '--review' in result.stdout
