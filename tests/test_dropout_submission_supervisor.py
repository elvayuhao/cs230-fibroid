"""Independent, compact offline submission lifecycle checks; no provider SDK."""
import json
import os
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_submission as sub
from tests.test_dropout_submission import _bundle, _kwargs, smoke_paths
from tests.test_launch_dropout import fitting_ledger


def attempt_kwargs(out):
    return dict(output_dir=out, review_sha256='a' * 64,
                archive_sha256='b' * 64, host_module_digest='c' * 64,
                observation_provenance='synthetic_test_fixture')


def test_attempt_rejects_ancestor_alias_without_writes(tmp_path):
    real = tmp_path / 'real'
    (real / 'out').mkdir(parents=True)
    alias = tmp_path / 'alias'
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink|canonical|alias'):
        sub.create_attempt_identity(**attempt_kwargs(alias / 'out'))
    assert list((real / 'out').iterdir()) == []


def test_events_reject_ancestor_alias_without_writes(tmp_path):
    real = tmp_path / 'real'
    (real / 'out').mkdir(parents=True)
    alias = tmp_path / 'alias'
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink|canonical|alias'):
        sub.append_event(alias / 'out' / sub.ATTEMPT_EVENTS_NAME,
                         {'event': 'synthetic_probe'})
    assert list((real / 'out').iterdir()) == []


def test_exclusive_claim_does_not_overwrite_racing_owner(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    original = sub.require_absent
    competitor = b'{"attempt_id":"other-owner-do-not-overwrite"}\n'

    def competing_owner(path, label):
        result = original(path, label)
        if Path(path).name == sub.ATTEMPT_EVENTS_NAME:
            (out / sub.ATTEMPT_NAME).write_bytes(competitor)
        return result

    monkeypatch.setattr(sub, 'require_absent', competing_owner)
    with pytest.raises((ValueError, FileExistsError), match='exists|exclusive|owner|overwrite'):
        sub.create_attempt_identity(**attempt_kwargs(out))
    assert (out / sub.ATTEMPT_NAME).read_bytes() == competitor
    assert not (out / sub.ATTEMPT_EVENTS_NAME).exists()


def test_claim_is_fsynced_before_provider_boundary(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    calls = []
    real = os.fsync

    def traced(fd):
        calls.append(fd)
        return real(fd)

    monkeypatch.setattr(os, 'fsync', traced)
    sub.create_attempt_identity(**attempt_kwargs(out))
    # At least the exclusive record and its parent directory must be durable.
    assert len(calls) >= 2


def test_event_append_is_fsynced(tmp_path, monkeypatch):
    calls = []
    real = os.fsync

    def traced(fd):
        calls.append(fd)
        return real(fd)

    monkeypatch.setattr(os, 'fsync', traced)
    sub.append_event(tmp_path / 'events.jsonl', {'event': 'synthetic_probe'})
    assert calls


def test_existing_attempt_preserved_byte_for_byte(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    original = b'{"app_id":"ap-existing"}\n'
    (out / sub.ATTEMPT_NAME).write_bytes(original)
    with pytest.raises((ValueError, FileExistsError)):
        sub.create_attempt_identity(**attempt_kwargs(out))
    assert (out / sub.ATTEMPT_NAME).read_bytes() == original


def test_unreviewed_host_bytes_refused_before_attempt(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    # Old scientific review does not review/bind NEW host code/archive/tests.
    kw = {key: value for key, value in _kwargs(bundle, provider).items()
          if not key.startswith('host_') and key != 'submission_evidence'}
    with pytest.raises(ValueError, match='host|submission review|submission evidence'):
        sub.orchestrate_submission(**kw)
    assert provider.calls == []
    assert not (bundle['output_dir'] / sub.ATTEMPT_NAME).exists()


def test_raw_returned_ids_survive_invalid_response_metadata(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter(response={
        'submitted': True, 'execution': 'unexpected_identity',
        'job': sub.c.JOB, 'app_id': 'ap-returnedDiagnostic',
        'function_call_id': 'fc-returnedDiagnostic',
        'synthetic': True, 'launch_approval': False,
    })
    with pytest.raises(ValueError, match='execution|job|identity') as caught:
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    record = json.loads((bundle['output_dir'] / sub.ATTEMPT_NAME).read_text())
    evidence = json.dumps(record) + json.dumps(getattr(caught.value, 'attempt_record', {}))
    # Do not accept these IDs as the requested job; preserve them for reconciliation.
    assert 'ap-returnedDiagnostic' in evidence
    assert 'fc-returnedDiagnostic' in evidence
    assert 'uncertain' in record['status']
