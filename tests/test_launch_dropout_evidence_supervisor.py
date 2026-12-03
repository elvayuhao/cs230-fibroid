"""Main independent evidence-byte/freshness checks, synthetic files only."""
import copy
import hashlib
import json
import io
import sys
import tarfile
from pathlib import Path

import pytest

from campaigns.elva_20261127 import launch_dropout as launch
from campaigns.elva_20261127 import dropout_production_contract as c
from tests.test_launch_dropout import stage_compact_checkout, make_review, fitting_ledger, proposal

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def refresh_binding(case):
    kw, note = case['kw'], case['note']
    kw['archive_sha'] = launch.file_sha(kw['archive_path'])
    kw['junit_sha'] = launch.file_sha(kw['junit_path'])
    note['immutable_archive_sha256'] = kw['archive_sha']
    note['test_report_sha256'] = kw['junit_sha']
    kw['source_review_path'].write_text(json.dumps(note, sort_keys=True))
    kw['source_review_sha'] = launch.file_sha(kw['source_review_path'])
    kw['review'].update(immutable_archive_sha256=kw['archive_sha'],
                       test_report_sha256=kw['junit_sha'],
                       independent_source_review_sha256=kw['source_review_sha'])


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, 'modal', raising=False)
    checkout = stage_compact_checkout(tmp_path / 'checkout')
    stage = tmp_path / 'stage'
    sup = OUT / 'dropout_smoke_v1_supervisor_review.json'
    complete = OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json'
    info = launch.create_isolated_stage(checkout_root=checkout, stage_root=stage,
            smoke_supervisor_path=sup, smoke_complete_path=complete, require_free_space=False)
    archive = tmp_path / 'candidate.tar.gz'
    arch = launch.build_immutable_archive(stage, archive, snapshot=info['snapshot'])
    count = 1483
    junit = tmp_path / 'synthetic_full_tests.xml'
    junit.write_text('<testsuites><testsuite tests="1483" failures="0" errors="0" skipped="0">'
                     + ''.join(f'<testcase classname="tests.synthetic" name="case_{i}" />'
                               for i in range(count)) + '</testsuite></testsuites>')
    ledger = fitting_ledger()
    apps = [{'app_id': 'ap-xvgTqwpplDj4TeRMCUy5tH', 'state': 'stopped', 'tasks': '0'}]
    campaign = tmp_path / 'campaign'; campaign.mkdir()
    note = dict(status='independent_source_review_passed', execution=c.NAME,
                source_files=info['source_files'], packaging_source_files=info['packaging_source_files'],
                tests_passed=count, full_repository_suite=True, launch_approval=False)
    review = make_review(info['source_files'], info['packaging_source_files'],
                         info['packaging_helper_sha256'], archive_sha=arch['immutable_archive_sha256'])
    review['tests_passed'] = count
    kw = dict(review=review, source_files=info['source_files'],
              packaging_source_files=info['packaging_source_files'],
              packaging_helper_sha256=info['packaging_helper_sha256'],
              ledger=ledger, apps=apps, campaign_root=campaign, source_root=stage,
              proposal=proposal(), tests=count, junit_sha=None, archive_sha=None,
              source_review_sha=None, archive_path=archive, junit_path=junit,
              source_review_path=tmp_path / 'synthetic_source_review.json',
              smoke_supervisor_path=sup, smoke_complete_path=complete, now_unix=1000,
              freshness={'observed_unix': 999, 'apps': copy.deepcopy(apps),
                         'campaign_root': str(campaign), 'source_root': str(stage),
                         'ledger_sha256': digest(ledger), 'output_identity_present': False})
    result = dict(kw=kw, note=note)
    refresh_binding(result)
    return result


def test_valid_synthetic_evidence_is_local_only(evidence):
    result = launch.prelaunch_validation(**evidence['kw'])
    assert result['launch_approval'] is False and result['paid_submission'] is False
    assert result['writes'] is False


@pytest.mark.parametrize('fault', ['stale', 'future', 'none', 'nan', 'ledger_drift', 'missing'])
def test_freshness_rejection(evidence, fault):
    kw = evidence['kw']
    if fault == 'stale': kw['freshness']['observed_unix'] = -10000
    elif fault == 'future': kw['freshness']['observed_unix'] = 1001
    elif fault == 'none': kw['freshness'] = None
    elif fault == 'nan': kw['freshness']['observed_unix'] = float('nan')
    elif fault == 'ledger_drift': kw['freshness']['ledger_sha256'] = 'f'*64
    else: kw['freshness'].pop('observed_unix')
    with pytest.raises(ValueError): launch.prelaunch_validation(**kw)


@pytest.mark.parametrize('fault', ['archive_not_tar', 'xml_missing_cases', 'xml_hidden_failure',
                                  'source_review_failed', 'staged_smoke_drift', 'unrelated_app',
                                  'archive_extra_symlink', 'archive_duplicate', 'stage_extra',
                                  'archive_traversal_dir', 'archive_duplicate_dir'])
def test_self_consistent_hashes_do_not_replace_semantic_evidence(evidence, fault):
    kw = evidence['kw']
    if fault == 'archive_not_tar':
        kw['archive_path'].write_bytes(b'NOT AN IMMUTABLE SOURCE ARCHIVE')
    elif fault == 'xml_missing_cases':
        kw['junit_path'].write_text('<testsuites><testsuite tests="1483" failures="0" errors="0" skipped="0" /></testsuites>')
    elif fault == 'xml_hidden_failure':
        text = kw['junit_path'].read_text().replace(
            '<testcase classname="tests.synthetic" name="case_0" />',
            '<testcase classname="tests.synthetic" name="case_0"><failure>bad</failure></testcase>')
        kw['junit_path'].write_text(text)
    elif fault == 'source_review_failed':
        evidence['note']['status'] = 'failed'
    elif fault == 'staged_smoke_drift':
        (kw['source_root'] / launch.LOCAL_SMOKE_SUPERVISOR_REL).write_text('{}')
    elif fault in ('archive_extra_symlink', 'archive_duplicate',
                   'archive_traversal_dir', 'archive_duplicate_dir'):
        original = io.BytesIO(kw['archive_path'].read_bytes())
        rebuilt = io.BytesIO()
        with tarfile.open(fileobj=original, mode='r:gz') as src, tarfile.open(fileobj=rebuilt, mode='w:gz') as dst:
            first = None
            for member in src.getmembers():
                payload = src.extractfile(member).read() if member.isfile() else None
                dst.addfile(member, io.BytesIO(payload) if payload is not None else None)
                if member.isfile() and first is None:
                    first = (member, payload)
            if fault == 'archive_extra_symlink':
                link = tarfile.TarInfo('unreviewed_link')
                link.type = tarfile.SYMTYPE; link.linkname = '/outside-stage'
                dst.addfile(link)
            elif fault == 'archive_traversal_dir':
                directory = tarfile.TarInfo('../outside-stage')
                directory.type = tarfile.DIRTYPE; dst.addfile(directory)
            elif fault == 'archive_duplicate_dir':
                dst.addfile(next(m for m in src.getmembers() if m.isdir()))
            else:
                dst.addfile(first[0], io.BytesIO(first[1]))
        kw['archive_path'].write_bytes(rebuilt.getvalue())
    elif fault == 'stage_extra':
        (kw['source_root'] / 'not-in-archive.txt').write_text('not in reviewed allowlist')
    else:
        kw['apps'][0]['app_id'] = 'ap-unrelated-synthetic'
        kw['freshness']['apps'] = copy.deepcopy(kw['apps'])
    refresh_binding(evidence)
    with pytest.raises((ValueError, OSError)):
        launch.prelaunch_validation(**kw)
    assert not list(kw['campaign_root'].iterdir())
