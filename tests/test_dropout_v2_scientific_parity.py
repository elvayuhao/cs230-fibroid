"""Exact frozen algorithm parity and mutually exclusive v1/v2 identities."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_runner as old_runner
from campaigns.elva_20261127 import dropout_runner_v2 as runner
from campaigns.elva_20261127 import audit_dropout as old_audit
from campaigns.elva_20261127 import audit_dropout_v2 as audit
from tests.test_audit_dropout_v2 import study

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    ('campaigns/elva_20261127/dropout_runner.py',
     'campaigns/elva_20261127/dropout_runner_v2.py',
     '97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428',
     [("EXECUTION = 'ordinary_dropout_v1'", "EXECUTION = 'ordinary_dropout_v2'")]),
    ('campaigns/elva_20261127/audit_dropout.py',
     'campaigns/elva_20261127/audit_dropout_v2.py',
     'c1f6e570eb51e0164abc7d672b78057b8686326359973ce5c75a49e0c7bfead4',
     [("EXECUTION = 'ordinary_dropout_v1'", "EXECUTION = 'ordinary_dropout_v2'")]),
    ('tests/test_dropout_runner.py', 'tests/test_dropout_runner_v2.py',
     'e72c7da74e32ad1ea04fb94bfbf2c3dccd6dab3f813bed98963aa7bed558a48f',
     [('import dropout_runner as d', 'import dropout_runner_v2 as d')]),
    ('tests/test_audit_dropout.py', 'tests/test_audit_dropout_v2.py',
     'bbf95f4eb7bbfeb2d2fe7539d9211f62049f68646671e2eb2aff6eb6b8ae2fb6',
     [('import dropout_runner as d', 'import dropout_runner_v2 as d'),
      ('import audit_dropout as audit', 'import audit_dropout_v2 as audit')]),
]


@pytest.mark.parametrize('old,new,sha,replacements', PAIRS)
def test_only_reviewed_identity_or_test_import_delta(old, new, sha, replacements):
    raw = (ROOT / old).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    wanted = raw.decode()
    for before, after in replacements:
        assert wanted.count(before) == 1
        wanted = wanted.replace(before, after)
    assert (ROOT / new).read_text() == wanted


def test_module_globals_are_distinct_and_production_protocol_is_unchanged():
    assert runner is not old_runner and audit is not old_audit
    assert runner.run_dropout_pair.__globals__ is not old_runner.run_dropout_pair.__globals__
    assert audit.audit_dropout_study.__globals__ is not old_audit.audit_dropout_study.__globals__
    assert runner.EXECUTION == audit.EXECUTION == 'ordinary_dropout_v2'
    assert old_runner.EXECUTION == old_audit.EXECUTION == 'ordinary_dropout_v1'
    assert runner.PRODUCTION_FIXED == old_runner.PRODUCTION_FIXED
    assert audit.PRODUCTION_FIXED == old_audit.PRODUCTION_FIXED
    assert audit.PRODUCTION_FIXED['additional_epochs'] == 12
    assert audit.PRODUCTION_FIXED['steps_per_epoch'] == 291
    assert audit.PRODUCTION_FIXED['batch_size'] == 16
    assert runner.ARM_P == audit.ARM_P == {'control': 0.0, 'ordinary_dropout': 0.1}


@pytest.mark.parametrize('auditor,wrong', [(audit, 'ordinary_dropout_v1'), (old_audit, 'ordinary_dropout_v2')])
def test_cross_version_configuration_is_refused(auditor, wrong):
    control = dict(auditor.PRODUCTION_FIXED, execution=wrong, arm='control', dropout_p=0.0,
                   fixture_mode='production')
    dropout = {**copy.deepcopy(control), 'arm': 'ordinary_dropout', 'dropout_p': 0.1}
    with pytest.raises(ValueError, match='Wrong execution identity'):
        auditor.assert_protocol_pair(control, dropout, fixture_mode='production')


def test_actual_tiny_v2_outputs_are_audited_as_v2_and_rejected_by_v1(study):
    result = audit.audit_dropout_study(study['root'], expected=study['expected'],
                                     train_cases=study['train'], val_cases=study['val'])
    assert result['execution'] == 'ordinary_dropout_v2' and result['fixture_mode'] == 'synthetic'
    assert result['optimizer_updates_performed_by_auditor'] == 0
    assert result['launch_approval'] is result['acceptance_marker_written'] is False
    for arm in audit.ARMS:
        root = study['root'] / arm
        for name in ('config.json', 'COMPLETE.json', 'TRAINING_COMPLETE.json', 'wandb.json'):
            assert json.loads((root / name).read_text())['execution'] == 'ordinary_dropout_v2'
        assert result['arm_results'][arm]['streams']['checked_batches'] == 4
        assert result['arm_results'][arm]['streams']['checked_mask_batches'] == 4
    with pytest.raises(ValueError, match='Wrong execution identity'):
        old_audit.audit_dropout_study(study['root'], expected=study['expected'],
                                     train_cases=study['train'], val_cases=study['val'])


def test_new_auditor_does_not_import_training_runner_or_mask_generator():
    tree = ast.parse(Path(audit.__file__).read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import): imported.extend(n.name for n in node.names)
        if isinstance(node, ast.ImportFrom): imported.append(node.module or '')
    assert not any('dropout_runner' in value or 'matched_dropout' in value for value in imported)
