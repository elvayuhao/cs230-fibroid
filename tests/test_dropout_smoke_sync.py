import json
from types import SimpleNamespace
import pytest
from campaigns.elva_20261127 import sync_dropout_smoke as s


class Volume:
    def __init__(self, files):
        self.files = dict(files)
        self.files[s.LEDGER] = json.dumps({'estimated_spent_usd':84,
            'reserved_usd':1.666666667, 'remaining_operating_usd':4.333333333}).encode()
        self.reads = []

    def listdir(self, prefix, recursive):
        return [SimpleNamespace(path=k, size=len(v)) for k,v in self.files.items()
                if k.startswith(prefix)]

    def read_file(self, key):
        self.reads.append(key)
        yield self.files[key]


@pytest.fixture(autouse=True)
def disk(monkeypatch):
    monkeypatch.setattr(s.shutil, 'disk_usage', lambda _: SimpleNamespace(free=20*1024**3))


@pytest.mark.parametrize('path', ['../review.json','/review.json','source/a.json',
    'profile/control/smoke.pt','profile/control/qualitative/001.npy',
    'profile/ordinary_dropout/probability.npy','profile//control/PROFILE.json'])
def test_not_allowed(path):
    assert not s.allowed(path)


def test_all_allowed():
    assert all(s.allowed(p) for p in s.FILES)


def test_sync_metadata_only_and_idempotent(tmp_path):
    vol = Volume({s.PREFIX+'WORKER_STARTED.json':b'{}',
                  s.PREFIX+'profile/control/PROFILE.json':b'{}',
                  s.PREFIX+'profile/control/smoke.pt':b'not read'})
    first = s.sync(vol,tmp_path)
    assert first['completed_arms'] == ['control'] and first['worker_started']
    assert not first['resource_acceptance'] and first['paid_calls']==0
    assert all(not p.endswith('.pt') for p in vol.reads)
    assert s.sync(vol,tmp_path) == first
    assert len(list(tmp_path.glob('dropout_smoke_ledger_*.json')))==1


def test_immutable_change_preserved(tmp_path):
    vol=Volume({s.PREFIX+'review.json':b'{}'})
    s.sync(vol,tmp_path)
    vol.files[s.PREFIX+'review.json']=b'{"different":true}'
    with pytest.raises(RuntimeError,match='Immutable smoke evidence changed'):
        s.sync(vol,tmp_path)
    assert (tmp_path/'remote/dropout_smoke_v1/review.json').read_bytes()==b'{}'


def test_remote_escape(tmp_path):
    vol=Volume({})
    vol.listdir=lambda *a,**kw:[SimpleNamespace(path='/other/review.json',size=2)]
    with pytest.raises(RuntimeError,match='escaped'): s.sync(vol,tmp_path)


def test_local_symlink(tmp_path):
    (tmp_path/'remote').symlink_to(tmp_path,target_is_directory=True)
    with pytest.raises(RuntimeError,match='symlink'): s.sync(Volume({}),tmp_path)


def test_read_limit(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'LIMIT',10)
    vol=Volume({s.PREFIX+'review.json':b'{}'})
    with pytest.raises(RuntimeError,match='limit'): s.sync(vol,tmp_path)


def test_listing_limit(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'LIMIT',1)
    with pytest.raises(RuntimeError,match='10MiB'):
        s.sync(Volume({s.PREFIX+'review.json':b'{}'}),tmp_path)


def test_disk_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(s.shutil,'disk_usage',lambda _:SimpleNamespace(free=s.FLOOR))
    with pytest.raises(RuntimeError,match='buffer'): s.sync(Volume({}),tmp_path)


def test_failure_not_acceptance(tmp_path):
    vol=Volume({s.PREFIX+'FAILED.json':b'{}',s.PREFIX+'SMOKE_COMPLETE.json':b'{}'})
    summary=s.sync(vol,tmp_path)
    assert summary['failure_present'] and not summary['resource_acceptance']


def test_nonjson_rejected(tmp_path):
    with pytest.raises(json.JSONDecodeError):
        s.sync(Volume({s.PREFIX+'review.json':b'bad'}),tmp_path)


def test_ledger_versions_preserved(tmp_path):
    vol=Volume({})
    s.sync(vol,tmp_path)
    ledger=json.loads(vol.files[s.LEDGER]);ledger['reserved_usd']=0
    vol.files[s.LEDGER]=json.dumps(ledger).encode()
    s.sync(vol,tmp_path)
    assert len(list(tmp_path.glob('dropout_smoke_ledger_*.json')))==2
