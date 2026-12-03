"""Tiny synthetic JSON inventories: no MRI data, Modal calls, or W&B writes."""
import copy
import json
from pathlib import Path

import pytest
from campaigns.elva_20261127 import native_result_gate as g
from campaigns.elva_20261127.budget_v2 import AUTH_ID,AUTH_QUOTE


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))


def report(phase,ids,dice):
    patients=[{'id':pid,'dice':dice,'false_positives':2,'foreground_fraction_gt':.01,
        'foreground_fraction_pred':.012,'lesions':[{'voxels':5,'small_voxel_proxy':True,'detected':True}]} for pid in ids]
    values=dict(zip(g.METRICS,[dice,1.,1.,2.,.012,.01]))
    values.update(n_lesions=36,n_small_voxel_proxy=36,small_voxel_cutoff_from_training_q25=10.,threshold=.5)
    return {'phase':phase,'split':'validation','grid':'native voxel index','patient_ids':ids,
            'patients':patients,'summary':{phase+'/'+k:v for k,v in values.items()}}


def fixture(out):
    root=out/'remote'/g.EXECUTION;results=root/'results'
    split={k:[prefix+str(i) for i in range(n)] for k,prefix,n in
           [('train','tr',204),('validation','val',36),('test_not_loaded','test',60)]}
    ids=split['validation']
    protocol={'epochs':12,'steps_per_epoch':291,'batch_size':16,'patch_size':256,'stride':128,
        'lr':1e-4,'weight_decay':1e-4,'threshold':.5,'initialization':'raw_w0',
        'frozen_bn_running_stats':True,'bn_affine_trainable':True}
    review={'status':'approved_native_detail_pilot','execution':g.EXECUTION,'protocol':protocol,
            'source_files':{'fixture.py':'a'*64},'cache_manifest_sha256':'b'*64}
    write(root/'review.json',review)
    launch={'execution':g.EXECUTION,'app_id':'fixture-app','review_sha256':g.sha(root/'review.json'),
            'reservation_max_usd':37.166666666666664}
    write(out/(g.EXECUTION+'_launch.json'),launch)
    configs=[];items=[];completes=[]
    for i,arm in enumerate(g.ARMS):
        cfg={**protocol,'arm':arm,'train_ids':split['train'],'validation_ids':ids,'test_not_loaded':split['test_not_loaded'],
             'small_voxel_cutoff_training_only':10.,'initialization_sha256':g.W0}
        configs.append(cfg);folder=results/arm
        write(folder/'config.json',cfg)
        history=[{'epoch':e,'steps':291,'val/dice':.2+e*.01+i*.02,'train/loss':1/e} for e in range(1,13)]
        final=history[-1]['val/dice'];initial=.1+i*.01
        done={'status':'complete','completed_epochs':12,'test_pixels_loaded':0,'initialization_sha256':g.W0,
              'config_sha256':g.json_sha(cfg),'best_epoch':12,'best_dice':final,'final_dice':final,
              'initial_native_view_dice':initial}
        completes.append(done);write(folder/'COMPLETE.json',done);write(folder/'history.json',history)
        write(folder/'epoch_zero.json',report('val',ids,initial))
        item={'arm':arm,'complete':done,'results':{},'replayed_tensor_batches':3492,'model_output_verification':{}}
        for phase in ('best','final'):
            r=report(phase,ids,final);write(folder/(phase+'_metrics.json'),r)
            item['results'][phase]={**r,'epoch':12,'checkpoint_model_sha256':'c'*64}
            item['model_output_verification'][phase]={'patients':36,'max_absolute_error':0.,'atol':2e-6}
            rows=[]
            for pid in ids:
                image=f'qualitative/{phase}/{pid}.jpg';arr=f'qualitative/{phase}/{pid}.npz'
                for f in (image,arr):
                    p=folder/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'synthetic-not-MRI')
                rows.append({'patient':pid,'slice':0,'image':image})
            write(folder/f'qualitative_{phase}.json',{'model_view':arm,'threshold':.5,'n_patients':36,'n_slices':36,
                'panel_order':['source MRI (not actual reduced tile)','GT','prediction','errors'],'rows':rows})
        for f in ('best.pt','last.pt'):(folder/f).write_bytes(b'synthetic-not-checkpoint')
        probes=[]
        for pid in ids:
            row={'patient':pid,'image':f'model_input_views/{pid}.jpg','arrays':f'model_input_views/{pid}.npz'}
            for k in ('image','arrays'):
                p=folder/row[k];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'synthetic-probe')
            probes.append(row)
        write(folder/'model_input_views.json',{'arm':arm,'rows':probes});items.append(item)
    write(results/'configs.json',configs)
    write(results/'TWO_ARMS_COMPLETE.json',{'status':'training_complete_audit_pending','execution':g.EXECUTION,
         'initialization_sha256':g.W0,'test_pixels_loaded':0,'arms':completes})
    inv={str(p.relative_to(results)):g.sha(p) for p in results.rglob('*') if p.is_file()}
    remote={str(p.relative_to(results)):p.stat().st_size for p in results.rglob('*') if p.is_file()}
    audit={'status':'native_artifacts_passed','execution':g.EXECUTION,'test_pixels_loaded':0,
           'review_sha256':launch['review_sha256'],'source_files_sha256':g.json_sha(review['source_files']),
           'cache_manifest_sha256':review['cache_manifest_sha256'],'w0_file_sha256':g.W0_FILE,
           'artifact_inventory':inv,'artifact_inventory_sha256':g.json_sha(inv),'split':split,'results':items,
           'paired':[{'control':g.ARMS[0],'method':g.ARMS[1],'phase':phase,'n_patients':36,
                      'mean_paired_dice_delta':.02} for phase in ('best','final')]}
    write(root/'NATIVE_AUDIT.json',audit)
    ledger={'authorized_total_usd':100.,'operating_cap_usd':90.,'buffer_usd':10.,
            'authorization_amendments':[{'id':AUTH_ID,'user_quote':AUTH_QUOTE,'additional_usd':50.,
                'prior_authorized_total_usd':50.,'new_authorized_total_usd':100.}],
            'entries':[{'job':g.JOB,'estimated_usd':launch['reservation_max_usd'],'status':'complete'}],
            'reservations':[{'job':g.JOB,'reserved_usd':launch['reservation_max_usd'],'open':False,'status':'complete'}],
            'estimated_spent_usd':launch['reservation_max_usd'],'reserved_usd':0.,
            'remaining_operating_usd':90.-launch['reservation_max_usd']}
    app={'app_id':'fixture-app','state':'stopped','tasks':'0','stopped_at':'fixture-time'}
    return root,audit,app,ledger,remote


def test_complete_metadata_is_not_automatic_acceptance_or_publication(tmp_path):
    root,_,app,ledger,remote=fixture(tmp_path)
    before={p:g.sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    result=g.inspect(tmp_path,app,ledger,remote)
    assert result['status']=='completed_metadata_verified_not_supervisor_acceptance'
    assert len(result['metric_rows'])==4 and result['primary_endpoint']=='final_epoch12'
    assert {p:g.sha(p) for p in tmp_path.rglob('*') if p.is_file()}==before
    assert not (root/'supervisor_acceptance.json').exists() and not (root/'publication.json').exists()


@pytest.mark.parametrize('fault',['running','wrong_app','reservation','cap','settlement','failed',
    'audit_status','test_pixels','review','source','cache','w0','inventory','missing_remote','empty_remote',
    'split_overlap','one_arm','replay','output_reinference','output_error','epoch','patient','metric',
    'small_membership','paired','changed_history','changed_montage_manifest','remote_failure'])
def test_rejects_incomplete_or_inconsistent_evidence(tmp_path,fault):
    root,a,app,l,remote=fixture(tmp_path)
    item=a['results'][0]
    if fault=='running':app['state']='ephemeral (detached)'
    elif fault=='wrong_app':app['app_id']='other'
    elif fault=='reservation':l['reservations'][0]['open']=True
    elif fault=='cap':l['authorized_total_usd']=1000
    elif fault=='settlement':l['entries'][0]['status']='failed'
    elif fault=='failed':write(root/'FAILED.json',{'error':'fixture'})
    elif fault=='audit_status':a['status']='pending'
    elif fault=='test_pixels':a['test_pixels_loaded']=1
    elif fault=='review':a['review_sha256']='bad'
    elif fault=='source':a['source_files_sha256']='bad'
    elif fault=='cache':a['cache_manifest_sha256']='bad'
    elif fault=='w0':a['w0_file_sha256']='bad'
    elif fault=='inventory':a['artifact_inventory_sha256']='bad'
    elif fault=='missing_remote':remote.pop('reduced_detail/best.pt')
    elif fault=='empty_remote':remote['reduced_detail/best.pt']=0
    elif fault=='split_overlap':a['split']['validation'][0]=a['split']['train'][0]
    elif fault=='one_arm':a['results']=a['results'][:1]
    elif fault=='replay':item['replayed_tensor_batches']=3491
    elif fault=='output_reinference':item['model_output_verification']['final']['patients']=35
    elif fault=='output_error':item['model_output_verification']['best']['max_absolute_error']=.01
    elif fault=='epoch':item['results']['final']['epoch']=11
    elif fault=='patient':item['results']['best']['patients'][0]['id']='other'
    elif fault=='metric':item['results']['final']['summary']['final/patient_dice']=float('nan')
    elif fault=='small_membership':item['results']['best']['patients'][0]['lesions'][0]['small_voxel_proxy']=False
    elif fault=='paired':a['paired'][0]['mean_paired_dice_delta']=.5
    elif fault=='changed_history':write(root/'results/reduced_detail/history.json',[])
    elif fault=='changed_montage_manifest':write(root/'results/native_detail/qualitative_final.json',{})
    elif fault=='remote_failure':remote['native_detail/FAILED.json']=1
    write(root/'NATIVE_AUDIT.json',a)
    with pytest.raises((ValueError,RuntimeError,KeyError,FileNotFoundError)):
        g.inspect(tmp_path,app,l,remote)


def test_changed_small_flag_cannot_pass_recomputed_aggregate():
    r=report('best',['val'+str(i) for i in range(36)],.5)
    r['patients'][0]['lesions'][0]['small_voxel_proxy']=False
    with pytest.raises(ValueError,match='cutoff membership'):g.metric_check(r,'best',r['patient_ids'],10.)


def test_no_shared_initial_dice_requirement(tmp_path):
    _,_,app,l,remote=fixture(tmp_path)
    # Fixture has .10 versus .11 initial native-grid Dice, identical W0 hash.
    assert g.inspect(tmp_path,app,l,remote)['artifact_count']>0
