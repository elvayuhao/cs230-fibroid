from types import SimpleNamespace
import pytest
from campaigns.elva_20261127 import retrieve_native_dashboard as d


def test_parallel_reuses_verified_per_image_path(monkeypatch):
    monkeypatch.setattr(d.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*1024**3))
    calls=[]
    def fetch(output,one,vol):
        assert len(one['batch'])==1 and one['batch_bytes']==one['batch'][0]['bytes']
        calls.append(one['batch'][0]['path']);return {'ok':True}
    monkeypatch.setattr(d.q,'fetch_batch',fetch)
    batch=[{'path':str(i),'bytes':10} for i in range(8)]
    result=d.fetch_planned({'batch':batch,'batch_bytes':80,'remaining_after_batch':5},object())
    assert len(result)==8 and set(calls)=={str(i) for i in range(8)}


@pytest.mark.parametrize('count,size,free',[(257,100,10*1024**3),(1,513*1024**2,10*1024**3),(1,10,5*1024**3)])
def test_batch_and_space_guards(monkeypatch,count,size,free):
    monkeypatch.setattr(d.shutil,'disk_usage',lambda _:SimpleNamespace(free=free))
    monkeypatch.setattr(d.q,'fetch_batch',lambda *_:pytest.fail('Must fail before reading'))
    with pytest.raises(ValueError):d.fetch_planned({'batch':[{}]*count,'batch_bytes':size},object())
