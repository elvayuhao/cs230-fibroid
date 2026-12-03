"""Only whole-pilot audits may enter the numerical W&B publisher."""
import json
import pytest
from campaigns.elva_20261127.publish_pilot import resolve_audited_pilot, PUBLISH_PILOTS


def fixture_audit(tmp_path, pilot='paired_repair_v2'):
    root=tmp_path/'remote'/pilot
    root.mkdir(parents=True)
    value={'status':'passed','pilot':pilot,
           'arms':[{'arm':a} for a in PUBLISH_PILOTS[pilot]]}
    (root/'AUDIT_PASSED.json').write_text(json.dumps(value))
    return root,value


def test_paired_and_legacy_result_roots_are_distinct(tmp_path):
    for pilot in ['paired_repair_v2','sampling_v1']:
        root,_=fixture_audit(tmp_path,pilot)
        actual,run_root,_,_=resolve_audited_pilot(tmp_path,pilot)
        assert actual==root
        assert run_root==(root/'results' if pilot=='paired_repair_v2' else root)


@pytest.mark.parametrize('fault',['partial_status','missing_arm','wrong_pilot','wrong_order'])
def test_no_partial_or_cross_pilot_publication(tmp_path,fault):
    root,value=fixture_audit(tmp_path)
    if fault=='partial_status':value['status']='single-arm artifact checks passed; full-pilot audit pending'
    elif fault=='missing_arm':value['arms'].pop()
    elif fault=='wrong_pilot':value['pilot']='anatomy_context_v1'
    else:value['arms'].reverse()
    (root/'AUDIT_PASSED.json').write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='Complete independent audit required'):
        resolve_audited_pilot(tmp_path,'paired_repair_v2')
