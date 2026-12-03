"""Numeric publication preflight only: never call W&B or upload images."""
import json
from pathlib import Path
import pytest
from campaigns.elva_20261127 import publish_failure_review as p

def test_actual_accepted_payload():
    d,t,e=p.payload()
    assert (len(d['patients']),len(d['methods']),e['n_slices'])==(36,16,638)
    assert len(d['persistent_low'])==8
    assert t['new_training'] is False

@pytest.mark.parametrize('field,value', [('anchor','wrong'),('n_lesions',0)])
def test_wrong_cohort_rejected(tmp_path,monkeypatch,field,value):
    d,t,e=p.payload()
    d[field]=value
    for name,content in [('analysis',d),('frozen_threshold_diagnostic',t),('external_audit',e)]:
        (tmp_path/(name+'.json')).write_text(json.dumps(content))
    monkeypatch.setattr(p,'ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='cohort'):p.payload()

def test_default_threshold_change_rejected(tmp_path,monkeypatch):
    d,t,e=p.payload();t['default_threshold_unchanged']=.1
    for name,content in [('analysis',d),('frozen_threshold_diagnostic',t),('external_audit',e)]:
        (tmp_path/(name+'.json')).write_text(json.dumps(content))
    monkeypatch.setattr(p,'ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='Unaccepted'):p.payload()
