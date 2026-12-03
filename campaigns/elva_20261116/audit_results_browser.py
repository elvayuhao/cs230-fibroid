"""Verify the local browser's coverage and scientific mask overlays, offline."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent/'run_outputs/results_browser_20261124'
DIST=ROOT/'dist'


def main():
    data=json.loads((ROOT/'browser_data.json').read_text())
    full=data['full_validation']
    assert full['n_patients']==36 and full['n_slices']==824
    assert full['test_pixels_loaded'] is False and full['threshold']==.5
    assert len(data['runs'])==26 and not data['errors']
    assert len(data['patient_tables'])==25
    assert sum(len(t['patients']) for t in data['patient_tables'])==1092
    tests=[t for t in data['patient_tables'] if t['split'].startswith('test')]
    assert len(tests)==8 and all(len(t['patients'])==60 for t in tests)
    val_ids={p['id'] for p in full['patients']}
    assert len(val_ids)==36
    assert all(not val_ids.intersection(p['id'] for p in t['patients']) for t in tests)
    count=0
    for patient in full['patients']:
        for i,s in enumerate(patient['slices']):
            image=np.asarray(Image.open(DIST/s['input']))
            gt=np.asarray(Image.open(DIST/s['truth']))>0
            assert image.shape==gt.shape==(256,256)
            assert gt.sum()==s['gt_pixels']
            assert np.array_equal(np.asarray(Image.open(DIST/s['truth_color']))[:,:,3]>0,gt)
            for arm in ['control','random5','rsc5']:
                v=patient['models'][arm]['slices'][i]
                pred=np.asarray(Image.open(DIST/v['prediction']))>0
                assert pred.sum()==v['pred_pixels']
                assert np.array_equal(np.asarray(Image.open(DIST/v['prediction_color']))[:,:,3]>0,pred)
                error=np.asarray(Image.open(DIST/v['error']))
                assert np.array_equal(error[:,:,3]>0,gt|pred)
                assert np.all(error[gt&pred]==[78,218,139,175])
                assert np.all(error[gt&~pred]==[56,220,235,200])
                assert np.all(error[~gt&pred]==[255,95,145,200])
                if gt.sum()+pred.sum():
                    dice=2*(gt&pred).sum()/(gt.sum()+pred.sum())
                    assert abs(dice-v['slice_dice'])<1e-8
                count+=1
    for t in data['patient_tables']:
        assert all(0<=p['dice']<=1 for p in t['patients'])
        assert abs(np.mean([p['dice'] for p in t['patients']])-t['mean_dice'])<1e-12
    result={'audit_date':'2026-11-24','status':'passed','run_count':26,
            'validation_patients':36,'validation_slices':824,'prediction_masks_verified':count,
            'historical_test_runs':8,'test_patient_metric_records':480,'patient_metric_records_all_phases':1092,
            'test_val_patient_overlap':0,'new_training':False,'paid_gpu_jobs':False,
            'kuba_results':'access blocked; no scores attributed',
            'largest_cross_hardware_patient_dice_delta':max(m['max_patient_dice_delta'] for m in full['models'].values()),
            'scores_reported':'original saved experiment scores; local inference metrics only for display',
            'browser_data_sha256':hashlib.sha256((ROOT/'browser_data.json').read_bytes()).hexdigest()}
    (ROOT/'browser_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
