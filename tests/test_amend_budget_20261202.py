import copy
import json
from pathlib import Path
import time

import pytest

from campaigns.elva_20261127 import amend_budget_20261202 as m

ROOT = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'
PRIOR = (ROOT / ('dropout_smoke_ledger_' + m.budget_v3.TRUSTED_PRIOR_LEDGER_SHA256 + '.json')).read_bytes()
AUTH = (ROOT / 'budget_authorization_150_20261202.json').read_bytes()


def idle():
    return {'profile': 'elvayu20', 'environment': 'main', 'apps': [],
            'command_succeeded': True, 'observed_unix': time.time()}


class Volume:
    def __init__(self):
        self.files = {m.LEDGER: PRIOR}
        self.uploads = []
        self.force_modes = []
        self.fail = None
        self.read_mismatch = False

    def read_file(self, path):
        if self.read_mismatch and path == m.LEDGER and len(self.uploads) >= 3:
            yield PRIOR
        else:
            yield self.files[path]

    def batch_upload(self, force):
        self.force_modes.append(force)
        volume = self

        class Batch:
            def __enter__(self):
                return self

            def put_file(self, stream, path):
                assert path == m.LEDGER or path.startswith(m.PREFIX)
                if not force and path in volume.files:
                    raise FileExistsError(path)
                if force:
                    assert path == m.LEDGER
                    if volume.fail == 'before_write':
                        raise OSError('write failed')
                volume.files[path] = stream.read()
                volume.uploads.append(path)
                if force and volume.fail == 'after_write':
                    raise OSError('response lost')

            def __exit__(self, *args):
                return False

        return Batch()


def run(tmp_path, vol=None, observe=idle, auth=AUTH):
    vol = vol or Volume()
    return m.apply_once(volume=vol, observe=observe, auth_bytes=auth,
                        output_root=tmp_path)


def test_actual_trusted_history_and_readback(tmp_path):
    vol = Volume()
    receipt = run(tmp_path, vol)
    old, new = json.loads(PRIOR), json.loads(vol.files[m.LEDGER])
    assert new['entries'] == old['entries']
    assert new['reservations'] == old['reservations']
    assert new['authorization_amendments'][:-1] == old['authorization_amendments']
    assert new['authorized_total_usd'] == 150
    assert new['operating_cap_usd'] == 140
    assert new['buffer_usd'] == 10
    assert receipt['settled'] == pytest.approx(85.66666666666666)
    assert receipt['remaining_operating'] == pytest.approx(54.33333333333334)
    assert receipt['reserved'] == 0
    assert receipt['entries'] == 16 and receipt['reservations'] == 15
    assert receipt['paid_function_calls'] == 0 and not receipt['production_launched']
    assert vol.force_modes == [False, True]
    assert vol.files[m.PREFIX + '_ledger_before.json'] == PRIOR
    assert vol.files[m.PREFIX + '_ledger_after.json'] == vol.files[m.LEDGER]
    saved = tmp_path / (m.budget_v3.AUTH_ID + '_amendment_receipt.json')
    assert json.loads(saved.read_text()) == receipt


@pytest.mark.parametrize('field,value', [
    ('profile', 'other'), ('environment', 'other'), ('apps', None),
    ('command_succeeded', False), ('observed_unix', 0),
    ('observed_unix', True), ('observed_unix', float('nan')),
    ('apps', [{'State': 'detached', 'Tasks': 1}]),
    ('apps', [{'State': 'stopped', 'Tasks': 1}]),
    ('apps', [{'unknown': 0}]),
])
def test_bad_observation_zero_writes(tmp_path, field, value):
    vol = Volume()
    def observe():
        result = idle()
        result[field] = value
        return result
    with pytest.raises(RuntimeError):
        run(tmp_path, vol, observe)
    assert vol.uploads == [] and list(tmp_path.iterdir()) == []


def test_wrong_authorization_zero_writes(tmp_path):
    vol = Volume()
    with pytest.raises(RuntimeError):
        run(tmp_path, vol, auth=AUTH + b' ')
    assert vol.uploads == [] and list(tmp_path.iterdir()) == []


def test_wrong_prior_zero_writes(tmp_path):
    vol = Volume()
    vol.files[m.LEDGER] = PRIOR + b' '
    with pytest.raises(RuntimeError):
        run(tmp_path, vol)
    assert vol.uploads == [] and list(tmp_path.iterdir()) == []


def test_changed_ledger_after_backup_not_overwritten(tmp_path):
    vol = Volume()
    calls = []
    def observe():
        calls.append(1)
        if len(calls) == 2:
            vol.files[m.LEDGER] = b'changed by another writer'
        return idle()
    with pytest.raises(RuntimeError, match='changed before amendment'):
        run(tmp_path, vol, observe)
    assert vol.files[m.LEDGER] == b'changed by another writer'
    assert vol.force_modes == [False]


def test_new_activity_after_backup_prevents_write(tmp_path):
    vol = Volume()
    calls = []
    def observe():
        calls.append(1)
        data = idle()
        if len(calls) == 2:
            data['apps'] = [{'State': 'ephemeral', 'Tasks': 1}]
        return data
    with pytest.raises(RuntimeError):
        run(tmp_path, vol, observe)
    assert vol.files[m.LEDGER] == PRIOR and vol.force_modes == [False]


@pytest.mark.parametrize('failure', ['before_write', 'after_write', 'readback'])
def test_ambiguous_write_is_no_retry_preserves_evidence(tmp_path, failure):
    vol = Volume()
    vol.fail = failure
    vol.read_mismatch = failure == 'readback'
    with pytest.raises((OSError, RuntimeError)):
        run(tmp_path, vol)
    note = json.loads((tmp_path / (m.budget_v3.AUTH_ID + '_amendment_failure.json')).read_text())
    assert note['ledger_write_attempted'] and note['ledger_outcome_unknown']
    assert note['status'] == 'amendment_failed_reconcile_no_retry'
    assert not (tmp_path / (m.budget_v3.AUTH_ID + '_amendment_receipt.json')).exists()
    before = copy.deepcopy(vol.uploads)
    with pytest.raises(RuntimeError):
        run(tmp_path, vol)
    assert vol.uploads == before


def test_existing_attempt_prevents_all_uploads(tmp_path):
    vol = Volume()
    (tmp_path / (m.budget_v3.AUTH_ID + '_amendment_attempt.json')).write_bytes(b'prior')
    with pytest.raises(RuntimeError, match='reconcile'):
        run(tmp_path, vol)
    assert vol.uploads == []


def test_symlink_output_refused(tmp_path):
    real = tmp_path / 'real'
    real.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(real, target_is_directory=True)
    vol = Volume()
    with pytest.raises(RuntimeError, match='symlink'):
        run(alias, vol)
    assert vol.uploads == []


def test_read_bound():
    class Huge:
        def read_file(self, path):
            yield b'x' * (m.LIMIT + 1)
    with pytest.raises(RuntimeError, match='exceeds'):
        m.read(Huge(), m.LEDGER)


def test_insufficient_disk_zero_writes(tmp_path, monkeypatch):
    vol = Volume()
    class Low:
        free = m.FLOOR
    monkeypatch.setattr(m.shutil, 'disk_usage', lambda _: Low())
    with pytest.raises(RuntimeError, match='retain'):
        run(tmp_path, vol)
    assert vol.uploads == [] and list(tmp_path.iterdir()) == []
