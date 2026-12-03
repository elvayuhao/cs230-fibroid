import pytest
from campaigns.elva_20261127.audit_paired import _audit,OUT


def test_full_parent_audit_cannot_be_redirected_to_recovery():
    with pytest.raises(AssertionError,match='partial inspection'):
        _audit(('rsc_continuous','rsc_schedule'),require_pilot_complete=True,
               recovery_root=OUT/'remote/rsc_recovery_v2/results')


def test_recovery_inspection_rejects_other_arms_and_roots(tmp_path):
    with pytest.raises(AssertionError,match='partial inspection'):
        _audit(('control',),require_pilot_complete=False,
               recovery_root=OUT/'remote/rsc_recovery_v2/results')
    with pytest.raises(AssertionError,match='unexpected recovery root'):
        _audit(('rsc_continuous','rsc_schedule'),require_pilot_complete=False,recovery_root=tmp_path)
