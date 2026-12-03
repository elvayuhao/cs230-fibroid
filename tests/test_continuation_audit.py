"""Fail-closed tests for independent post-run evidence checks; no training."""
import importlib.util
from pathlib import Path

import pytest

PATH=Path(__file__).resolve().parents[1]/'campaigns/elva_20261127/audit_pilot.py'
SPEC=importlib.util.spec_from_file_location('continuation_audit',PATH)
audit=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_exact_slice_coverage(tmp_path):
    (tmp_path/'a.jpg').touch();(tmp_path/'b.jpg').touch()
    cases=[{'id':'p','image':[0,0]}]
    qual={'n_patients':1,'n_slices':2,'rows':[
        {'patient':'p','slice':0,'image':'a.jpg'},
        {'patient':'p','slice':1,'image':'b.jpg'}]}
    audit.check_slice_coverage(qual,cases,tmp_path)
    qual['rows'][1]['slice']=0
    with pytest.raises(AssertionError,match='exact slice coverage'):
        audit.check_slice_coverage(qual,cases,tmp_path)


def test_claimed_slice_count_cannot_hide_missing_rows(tmp_path):
    qual={'n_patients':1,'n_slices':2,'rows':[]}
    with pytest.raises(AssertionError,match='row count'):
        audit.check_slice_coverage(qual,[{'id':'p','image':[0,0]}],tmp_path)


def test_recomputed_aggregates_not_only_dice():
    records=[{'id':'p','dice':.5,'false_positives':2,
              'foreground_fraction_gt':.1,'foreground_fraction_pred':.2,
              'lesions':[{'voxels':4,'score':1.,'detected':True,'small_voxel_proxy':True}]}]
    summary={f"best/{k.removeprefix('val_best/')}":v
             for k,v in audit.summarize_records(records,5).items()}
    summary.update({'best/mean_foreground_fraction_gt':.1,'best/mean_foreground_fraction_pred':.2})
    audit.check_aggregate(summary,records,5,'best')
    summary['best/lesion_recall']=0
    with pytest.raises(AssertionError,match='lesion_recall'):
        audit.check_aggregate(summary,records,5,'best')


def test_final_metrics_keep_last_epoch_val_namespace():
    records=[{'id':'p','dice':.5,'false_positives':2,
              'foreground_fraction_gt':.1,'foreground_fraction_pred':.2,
              'lesions':[]}]
    summary={f"val/{k.removeprefix('val_best/')}":v
             for k,v in audit.summarize_records(records,5).items()}
    summary.update({'val/mean_foreground_fraction_gt':.1,'val/mean_foreground_fraction_pred':.2})
    assert audit.metric_prefix(summary,'final')=='val'
    audit.check_aggregate(summary,records,5,'final')


def test_ambiguous_or_missing_metric_namespace_fails():
    for summary in [{},{'val/patient_dice':.5,'final/patient_dice':.6}]:
        with pytest.raises(AssertionError,match='namespace'):
            audit.metric_prefix(summary,'final')


def test_identical_pair_has_zero_delta_and_interval():
    result={'arm':'control','results':{'best':{'patients':[{'id':'a','dice':.2},{'id':'b','dice':.6}]}}}
    paired=audit.paired_dice_summary(result,result,'best')
    assert paired['mean_paired_dice_delta']==0
    assert paired['exploratory_patient_bootstrap_95']==[0,0]


def test_paired_identity_must_match_not_only_length():
    left={'arm':'a','results':{'best':{'patients':[{'id':'x','dice':.2}]}}}
    right={'arm':'b','results':{'best':{'patients':[{'id':'y','dice':.2}]}}}
    with pytest.raises(AssertionError,match='identity'):
        audit.paired_dice_summary(left,right,'best')
