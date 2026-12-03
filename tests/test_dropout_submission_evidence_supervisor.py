"""Independent host evidence and interrupted-receipt checks; synthetic only."""
import hashlib
import io
import json
import tarfile

import pytest

from campaigns.elva_20261127 import dropout_submission as sub
from tests.test_dropout_submission import write_host_evidence, _bundle, _kwargs, smoke_paths
from tests.test_dropout_submission_supervisor import attempt_kwargs
from tests.test_launch_dropout import fitting_ledger


def rebind_host_archive(evidence, mutate):
    archive = evidence['host_archive_path']
    with tarfile.open(archive, 'r:gz') as old:
        entries = [(m, old.extractfile(m).read() if m.isfile() else None)
                   for m in old.getmembers()]
    mutate(entries)
    with tarfile.open(archive, 'w:gz') as new:
        for member, payload in entries:
            new.addfile(member, io.BytesIO(payload) if payload is not None else None)
    review = evidence['host_review_path']
    note = json.loads(review.read_text())
    note['host_archive_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    note['host_tests_sha256'] = hashlib.sha256(evidence['host_tests_path'].read_bytes()).hexdigest()
    review.write_text(json.dumps(note))


@pytest.mark.parametrize('kind', ['traversal_directory', 'duplicate_directory', 'fifo'])
def test_host_archive_closure_not_just_filtered_files(tmp_path, kind):
    evidence = write_host_evidence(tmp_path / 'evidence')

    def extra(entries):
        member = tarfile.TarInfo('../escape' if kind == 'traversal_directory' else 'campaigns')
        member.type = tarfile.FIFOTYPE if kind == 'fifo' else tarfile.DIRTYPE
        entries.append((member, None))
        if kind == 'duplicate_directory':
            entries.append((member, None))

    rebind_host_archive(evidence, extra)
    with pytest.raises(ValueError, match='[Aa]rchive|[Dd]uplicate|member|directory|path|traversal'):
        sub.verify_host_submission_evidence(**evidence)


def test_substituted_test_source_is_not_reviewed_host_tests(tmp_path):
    evidence = write_host_evidence(tmp_path / 'evidence')
    bogus = b'# Not the actual host test suite\n'
    evidence['host_tests_path'].write_bytes(bogus)

    def replace_tests(entries):
        for index, (member, payload) in enumerate(entries):
            if member.name == sub.HOST_TESTS_REL:
                member.size = len(bogus)
                entries[index] = (member, bogus)

    rebind_host_archive(evidence, replace_tests)
    with pytest.raises(ValueError, match='test|source|review|digest'):
        sub.verify_host_submission_evidence(**evidence)


def test_interrupted_owned_rewrite_preserves_last_durable_claim(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    attempt = sub.create_attempt_identity(**attempt_kwargs(out))
    path = attempt['attempt_path']
    original = path.read_bytes()
    record = dict(attempt['record'], status='new_snapshot_not_yet_durable')

    def no_write(fd, data):
        raise OSError('SYNTHETIC_WRITE_INTERRUPTED')

    monkeypatch.setattr(sub.os, 'write', no_write)
    with pytest.raises(OSError, match='SYNTHETIC_WRITE_INTERRUPTED'):
        sub.rewrite_owned_json(path, record, expected_attempt_id=record['attempt_id'])
    assert path.read_bytes() == original


def test_raw_identity_diagnostic_is_bounded_not_arbitrary_payload():
    value = sub.preserve_raw_returned_ids({}, {
        'app_id': {'untrusted_large_blob': 'x' * 100_000},
        'function_call_id': 'fc-' + 'x' * 100_000,
    })
    assert len(json.dumps(value)) < 4096


@pytest.mark.parametrize('field', ['app_id', 'function_call_id'])
def test_oversized_raw_identity_cannot_be_validated(field):
    ids = dict(app_id='ap-synthetic', function_call_id='fc-synthetic')
    ids[field] += 'x' * 100_000
    with pytest.raises(ValueError, match='[Ii]nvalid|[Ll]ength|bounded|identity'):
        sub.bind_provider_ids({}, **ids)


def test_early_receipt_error_is_not_silently_dropped(tmp_path, smoke_paths, monkeypatch):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    real = sub.rewrite_owned_json
    count = 0

    def fail_first(path, payload, *, expected_attempt_id):
        nonlocal count
        count += 1
        if count == 1:
            raise OSError('SYNTHETIC_RAW_RECEIPT_ERROR')
        return real(path, payload, expected_attempt_id=expected_attempt_id)

    monkeypatch.setattr(sub, 'rewrite_owned_json', fail_first)
    provider = sub.FakeProviderAdapter()
    try:
        result = sub.orchestrate_submission(**_kwargs(bundle, provider))
        diagnostic = json.dumps(result)
    except Exception as exc:
        diagnostic = str(exc) + repr(getattr(exc, 'secondary_failures', []))
    record = bundle['output_dir'] / sub.ATTEMPT_NAME
    diagnostic += record.read_text()
    assert len(provider.calls) == 1
    assert 'SYNTHETIC_RAW_RECEIPT_ERROR' in diagnostic
