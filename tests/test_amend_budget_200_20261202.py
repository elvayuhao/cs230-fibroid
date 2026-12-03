"""Inert adapters ONLY: one-shot budget IO, raw recovery and failure persistence."""
import copy
import json
import os
from pathlib import Path
import shutil
import time

import pytest

from campaigns.elva_20261127 import amend_budget_200_20261202 as m

RUN = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'
PRIOR = json.loads((RUN / 'ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_bytes())['ledger']['raw'].encode()
AUTH = (RUN / 'budget_authorization_200_20261202.json').read_bytes()


def observation():
    raw = '[]'
    return dict(profile='elvayu20', environment='main', command_succeeded=True,
                workspace='elvayu20', identity_method='WorkspaceNameLookup+AppList:same_client',
                observed_unix=time.time(), raw_apps_utf8=raw,
                raw_apps_sha256=m.b.digest(raw.encode()), apps=json.loads(raw))


class Volume:
    def __init__(self):
        self.files = {m.LEDGER: PRIOR}
        self.events = []
        self.fail = None
        self.ledger_reads = 0

    def read_file(self, path):
        self.events.append(('read', path))
        if path == m.LEDGER:
            self.ledger_reads += 1
            if self.fail == 'before_backup_drift' and self.ledger_reads == 2:
                yield PRIOR + b' '; return
            if self.fail == 'before_write_drift' and self.ledger_reads == 3:
                yield PRIOR + b' '; return
            if self.fail == 'readback' and self.ledger_reads == 4:
                yield PRIOR; return
        if self.fail == 'backup_readback' and path.endswith('_ledger_after.json'):
            yield PRIOR; return
        yield self.files[path]

    def batch_upload(self, force):
        self.events.append(('batch', force))
        owner = self

        class Batch:
            def __enter__(self): return self

            def put_file(self, stream, path):
                assert path in (m.LEDGER, m.PREFIX+'_ledger_before.json', m.PREFIX+'_ledger_after.json')
                assert force is (path == m.LEDGER)
                owner.events.append(('write', path))
                if path in owner.files and not force:
                    raise FileExistsError('Immutable backup exists')
                if force and owner.fail == 'before_write': raise OSError('before write')
                owner.files[path] = stream.read()
                if force and owner.fail == 'after_write': raise OSError('response lost')

            def __exit__(self, *args):
                if force and owner.fail == 'exit': raise OSError('context exit')
                return False

        return Batch()


def execute(tmp_path, volume=None, observe=observation, auth=AUTH):
    return m.apply_once(volume=volume or Volume(), observe=observe, auth_bytes=auth,
                        output_root=tmp_path)


def saved(tmp_path, name):
    return tmp_path / m.DIRECTORY / name


def writes(volume):
    return [x[1] for x in volume.events if x[0] == 'write']


def test_actual_raw_prior_and_all_history_preserved(tmp_path):
    vol = Volume()
    receipt = execute(tmp_path, vol)
    before, after = json.loads(PRIOR), json.loads(vol.files[m.LEDGER])
    assert after['entries'] == before['entries']
    assert after['reservations'] == before['reservations']
    assert after['authorization_amendments'][:2] == before['authorization_amendments']
    assert receipt['total'] == 200 and receipt['operating_cap'] == 190
    assert receipt['settled'] == pytest.approx(130.63333333333333)
    assert receipt['remaining_operating'] == pytest.approx(59.36666666666667)
    assert receipt['reserved'] == 0 and receipt['buffer'] == 10
    assert receipt['entries'] == 17 and receipt['reservations'] == 16
    assert receipt['authorization_amendments'] == 3
    assert receipt['paid_function_calls'] == 0 and not receipt['production_launched']
    assert saved(tmp_path, 'before.json').read_bytes() == PRIOR
    assert saved(tmp_path, 'candidate.json').read_bytes() == vol.files[m.LEDGER]
    assert json.loads(saved(tmp_path, 'receipt.json').read_bytes()) == receipt
    assert writes(vol) == [m.PREFIX+'_ledger_before.json', m.PREFIX+'_ledger_after.json', m.LEDGER]
    assert [e[1] for e in vol.events if e[0]=='batch'] == [False, True]
    assert vol.files[m.PREFIX+'_ledger_before.json'] == PRIOR
    assert vol.files[m.PREFIX+'_ledger_after.json'] == vol.files[m.LEDGER]


@pytest.mark.parametrize('field,value', [
    ('profile', 'other'), ('environment', 'other'), ('command_succeeded', False),
    ('workspace','other'), ('identity_method','profile_echo'),
    ('observed_unix', 0), ('observed_unix', True), ('observed_unix', float('nan')),
    ('observed_unix', float('inf')), ('observed_unix', time.time()+1000),
    ('raw_apps_utf8', ''), ('raw_apps_utf8', ' '), ('raw_apps_sha256', 'wrong'),
    ('apps', None), ('apps', [{}]),
])
def test_bad_first_observation_no_claim_no_writes(tmp_path, field, value):
    vol = Volume()
    def observe():
        out = observation(); out[field] = value; return out
    with pytest.raises((RuntimeError, ValueError)):
        execute(tmp_path, vol, observe)
    assert not writes(vol) and not (tmp_path/m.DIRECTORY).exists()


@pytest.mark.parametrize('apps', [
    [{}], [{'app_id': 'ap-valid123', 'state': 'detached', 'tasks': 0}],
    [{'app_id': 'ap-valid123', 'state': 'stopped', 'tasks': 1}],
    [{'app_id': 'ap-valid123', 'state': 'stopped', 'tasks': False}],
    [{'app_id': 'ap-valid123', 'state': 'stopped', 'tasks': 0}]*2,
])
def test_raw_active_malformed_duplicate_apps_block(tmp_path, apps):
    def observe():
        out = observation(); raw=json.dumps(apps)
        out.update(apps=apps, raw_apps_utf8=raw, raw_apps_sha256=m.b.digest(raw.encode()))
        return out
    vol = Volume()
    with pytest.raises(RuntimeError): execute(tmp_path, vol, observe)
    assert not writes(vol)


def test_valid_historical_stopped_app(tmp_path):
    def observe():
        out=observation()
        apps=[dict(app_id='ap-hPmvhbEuZNWEYxjhPXZQ4L',state='stopped',tasks='0')]
        raw=json.dumps(apps)
        out.update(apps=apps,raw_apps_utf8=raw,raw_apps_sha256=m.b.digest(raw.encode()))
        return out
    execute(tmp_path, observe=observe)


@pytest.mark.parametrize('phase', ['before_backup_drift','before_write_drift',
    'backup_readback','before_write','after_write','readback','exit'])
def test_failures_preserve_raw_claim_and_never_retry(tmp_path, phase):
    vol=Volume(); vol.fail=phase
    with pytest.raises((RuntimeError,OSError)):
        execute(tmp_path,vol)
    assert saved(tmp_path,'attempt.json').exists()
    assert saved(tmp_path,'before.json').read_bytes()==PRIOR
    note=json.loads(saved(tmp_path,'failure.json').read_bytes())
    maywrite=phase in ('before_write','after_write','readback','exit')
    assert note['ledger_write_attempted'] is maywrite
    assert note['ledger_outcome_unknown'] is maywrite
    assert not note['ledger_readback_verified']
    original=saved(tmp_path,'failure.json').read_bytes()
    count=len(writes(vol))
    # Even if the prior ledger is restored in this synthetic adapter, the
    # durable attempt claim must prevent a second backup/write.
    vol.fail=None; vol.files[m.LEDGER]=PRIOR
    with pytest.raises(FileExistsError): execute(tmp_path,vol)
    assert len(writes(vol))==count
    assert saved(tmp_path,'failure.json').read_bytes()==original


def test_second_idle_guard_blocks_after_backup(tmp_path):
    vol=Volume(); calls=[]
    def observe():
        calls.append(1); out=observation()
        if len(calls)==2: out['command_succeeded']=False
        return out
    with pytest.raises(RuntimeError): execute(tmp_path,vol,observe)
    assert m.LEDGER not in writes(vol)
    assert json.loads(saved(tmp_path,'failure.json').read_bytes())['ledger_outcome_unknown'] is False


def test_review_idle_expired_during_final_ledger_read_no_overwrite(tmp_path,monkeypatch):
    clock=[time.time()]
    monkeypatch.setattr(m.time,'time',lambda:clock[0])
    class SlowVolume(Volume):
        def read_file(self,path):
            raw=list(super().read_file(path))
            if path==m.LEDGER and self.ledger_reads==3: clock[0]+=31
            yield from raw
    volume=SlowVolume()
    with pytest.raises(RuntimeError,match='Fresh'):
        execute(tmp_path,volume)
    assert m.LEDGER not in writes(volume)
    assert saved(tmp_path,'attempt.json').exists()


def test_existing_remote_backup_never_overwritten(tmp_path):
    vol=Volume(); target=m.PREFIX+'_ledger_before.json'; vol.files[target]=b'foreign'
    with pytest.raises(FileExistsError): execute(tmp_path,vol)
    assert vol.files[target]==b'foreign' and vol.files[m.LEDGER]==PRIOR


@pytest.mark.parametrize('kind',['directory','file','symlink','dangling'])
def test_existing_local_claim_not_touched(tmp_path,kind):
    claim=tmp_path/m.DIRECTORY
    if kind=='directory': claim.mkdir()
    if kind=='file': claim.write_bytes(b'foreign')
    if kind in ('symlink','dangling'):
        target=tmp_path/'foreign'
        if kind=='symlink': target.mkdir()
        claim.symlink_to(target)
    vol=Volume()
    with pytest.raises(FileExistsError): execute(tmp_path,vol)
    assert not writes(vol)


def test_symlink_ancestor_and_space_guard(tmp_path,monkeypatch):
    real=tmp_path/'real'; real.mkdir(); alias=tmp_path/'alias'; alias.symlink_to(real)
    with pytest.raises(RuntimeError): execute(alias)
    monkeypatch.setattr(m.shutil,'disk_usage',lambda p: shutil._ntuple_diskusage(10,9,1))
    with pytest.raises(RuntimeError,match='5GiB'): execute(real)


@pytest.mark.parametrize('bad',[b'', b'notbytes', None])
def test_bad_auth_no_observer_or_write(tmp_path,bad):
    def never(): raise AssertionError('observer must not be reached')
    with pytest.raises(RuntimeError): execute(tmp_path,observe=never,auth=bad)


def test_receipt_failure_keeps_known_success_and_original_error(tmp_path,monkeypatch):
    original=m.save
    def fail(fd,name,raw):
        if name=='receipt.json': raise OSError('receipt disk failure')
        return original(fd,name,raw)
    monkeypatch.setattr(m,'save',fail)
    vol=Volume()
    with pytest.raises(OSError,match='receipt disk failure'): execute(tmp_path,vol)
    note=json.loads(saved(tmp_path,'failure.json').read_bytes())
    assert note['ledger_write_attempted'] and note['ledger_readback_verified']
    assert not note['ledger_outcome_unknown']
    assert json.loads(vol.files[m.LEDGER])['authorized_total_usd']==200


def test_primary_and_secondary_persistence_errors_preserved(tmp_path,monkeypatch):
    original=m.save
    def fail(fd,name,raw):
        if name=='failure.json': raise OSError('secondary receipt failure')
        return original(fd,name,raw)
    monkeypatch.setattr(m,'save',fail)
    vol=Volume(); vol.fail='after_write'
    with pytest.raises(OSError,match='response lost') as caught: execute(tmp_path,vol)
    assert any('Secondary failure receipt' in n for n in caught.value.__notes__)
    assert saved(tmp_path,'attempt.json').exists()


def test_failed_first_receipt_retains_exclusive_directory(tmp_path,monkeypatch):
    original=m.save
    def fail(fd,name,raw):
        if name=='attempt.json': raise OSError('attempt fsync failed')
        return original(fd,name,raw)
    monkeypatch.setattr(m,'save',fail)
    vol=Volume()
    with pytest.raises(OSError): execute(tmp_path,vol)
    assert (tmp_path/m.DIRECTORY).is_dir() and not writes(vol)
    monkeypatch.setattr(m,'save',original)
    with pytest.raises(FileExistsError): execute(tmp_path,vol)


@pytest.mark.parametrize('blocks', [[b''],[None],[b'x'*(m.LIMIT+1)]])
def test_bounded_raw_remote_reads(blocks):
    class BadVolume:
        def read_file(self,path): return iter(blocks)
    with pytest.raises(RuntimeError): m.read(BadVolume(),m.LEDGER)
