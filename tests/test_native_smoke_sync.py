import json
from types import SimpleNamespace
import pytest
from campaigns.elva_20261127 import sync_native_smoke as sync


def fake(monkeypatch,tmp_path,relative,content,reported_size):
    root=tmp_path/'outputs';root.mkdir()
    prefix='elva_campaign_20261127/native_smoke_v3/'
    ledger=json.dumps({'estimated_spent_usd':45.166667,'reserved_usd':1.666667,
                       'remaining_operating_usd':43.166667}).encode()
    class Volume:
        def listdir(self,path,recursive):
            assert path=='/'+prefix and recursive
            return [SimpleNamespace(path=prefix+relative,size=reported_size)]
        def read_file(self,path):
            if path.endswith('BUDGET_LEDGER_runtime.json'):return iter([ledger])
            assert path=='/'+prefix+relative
            return iter([content])
    monkeypatch.setattr(sync,'ROOT',root)
    monkeypatch.setattr(sync.modal.Volume,'from_name',lambda *a,**k:Volume())
    monkeypatch.setattr(sync.shutil,'disk_usage',lambda path:SimpleNamespace(free=6*1024**3))
    monkeypatch.setattr('sys.argv',['sync','--pilot','native_smoke_v3'])
    return root


def test_newer_complete_partial_json_is_only_monitoring_snapshot(monkeypatch,tmp_path):
    raw=json.dumps({'patients':[{'id':'TRAIN'}]}).encode()
    root=fake(monkeypatch,tmp_path,'cache/PARTIAL.json',raw,0)
    sync.main()
    assert json.loads((root/'remote/native_smoke_v3/cache/PARTIAL.json').read_text())['patients'][0]['id']=='TRAIN'
    assert not (root/'remote/native_smoke_v3/results/SMOKE_COMPLETE.json').exists()


def test_immutable_metadata_size_change_fails(monkeypatch,tmp_path):
    fake(monkeypatch,tmp_path,'cache/MANIFEST.json',b'{}',0)
    with pytest.raises(RuntimeError,match='Immutable'):sync.main()


def test_existing_completed_metadata_not_overwritten(monkeypatch,tmp_path):
    root=fake(monkeypatch,tmp_path,'results/SMOKE_COMPLETE.json',b'{"new":1}',9)
    p=root/'remote/native_smoke_v3/results/SMOKE_COMPLETE.json';p.parent.mkdir(parents=True);p.write_text('{"old":1}')
    with pytest.raises(RuntimeError,match='identity changed'):sync.main()
    assert p.read_text()=='{"old":1}'


def test_actual_live_growth_is_still_bounded(monkeypatch,tmp_path):
    raw=json.dumps({'patients':[],'large':'x'*(10*1024**2)}).encode()
    root=fake(monkeypatch,tmp_path,'cache/PARTIAL.json',raw,0)
    with pytest.raises(RuntimeError,match='Actual smoke metadata'):sync.main()
    assert not (root/'remote/native_smoke_v3/cache/PARTIAL.json').exists()
