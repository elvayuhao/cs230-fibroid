"""Local-only static atlas, preserving the previous historical viewer."""
from pathlib import Path
from datetime import datetime,timezone
import json
import hashlib
import os
import shutil
try:
    from .native_dashboard_data import build_native
    from .dropout_dashboard_data import build_dropout_resource
    from .dropout_failure_dashboard import build_dropout_failure, prefer_settled_snapshot
except ImportError:  # direct script invocation
    from native_dashboard_data import build_native
    from dropout_dashboard_data import build_dropout_resource
    from dropout_failure_dashboard import build_dropout_failure, prefer_settled_snapshot

HERE=Path(__file__).resolve().parent
OUT=HERE/"run_outputs";DIST=OUT/"dashboard/dist"
def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default
def relative(path):return os.path.relpath(path,DIST).replace(os.sep,'/')
def main():
    DIST.mkdir(parents=True,exist_ok=True)
    for name in ["index.html","style.css","app.js","native-detail.js"]:shutil.copyfile(HERE/"dashboard"/name,DIST/name)
    ledger=read(OUT/"native_detail_ledger_latest.json",read(OUT/"ledger_latest.json",read(OUT/"ledger_preflight.json",{})))
    dropout_resource=build_dropout_resource(OUT)
    smoke_ledger=dropout_resource.get('ledger')
    if (smoke_ledger and ledger.get('estimated_spent_usd',0) <= smoke_ledger['estimated_spent_usd']
            and ledger.get('authorized_total_usd',0) <= smoke_ledger['authorized_total_usd']
            and not ledger.get('reserved_usd',0)):
        ledger=smoke_ledger
    dropout_production=build_dropout_failure(OUT)
    ledger=prefer_settled_snapshot(ledger,dropout_production)
    dropout_display=dropout_production if dropout_production['recorded_attempt'] else dropout_resource
    review=read(OUT/'lr_diagnostic_v2_review.json',read(OUT/'lr_diagnostic_v1_review.json',read(OUT/'rsc_recovery_v2_review.json',read(OUT/'paired_repair_v2_review.json',{}))))
    if (OUT/'efficiency_random_v1_launch.json').exists():
        review=read(OUT/'efficiency_random_v1_review.json',review)
    if (OUT/'native_detail_v1_launch.json').exists():
        review=read(OUT/'native_detail_v1_review.json',review)
    data={"updated":datetime.now(timezone.utc).isoformat(),"tests":review.get('tests_passed',137),
        "scientific_hold":read(OUT/"CAMPAIGN_HOLD.json"),
        "paired_preflight":read(OUT/"paired_preflight/PAIRED_STREAM_PREFLIGHT.json"),
        "paired_preflight_wandb":read(OUT/"paired_preflight/wandb.json",{}),
        "budget":{"remaining":ledger.get("remaining_operating_usd",28.5),
                  "total":ledger.get('authorized_total_usd',50),"operating_cap":ledger.get('operating_cap_usd',40),
                  "buffer":ledger.get('buffer_usd',10),"note":"Conservative cumulative ledger, not invoice; running jobs hold reservations"},
        "historical":relative(HERE.parent/"elva_20261116/run_outputs/results_browser_20261124/dist/index.html"),
        "experiments":[],"repaired":[],"queue":[],"audits":[],"fuas":read(OUT/"fuas/inventory.json",{}),
        "external":read(OUT/"fuas/external_frozen_v2/results.json"),"external_prefix":relative(OUT/"fuas/external_frozen_v2")+'/',
        "external_published":read(OUT/"fuas/external_frozen_v2/reviewed_images_published.json",{}),
        "external_wandb":read(OUT/"fuas/external_frozen_v2/wandb.json",{}),
        "native_audit":read(OUT/"native_resolution_audit/audit.json"),
        "native_wandb":read(OUT/"native_resolution_audit/wandb.json",{})}
    data['native_detail']=build_native(OUT,DIST)
    data['dropout_resource']={k:v for k,v in dropout_resource.items() if k!='ledger'}
    data['dropout_production']={k:v for k,v in dropout_production.items() if k!='ledger'}
    if dropout_production['verified_failure']:
        data['tests']=dropout_production['prelaunch_local_tests']
    data['budget'].update(settled=ledger.get('estimated_spent_usd'),reserved=ledger.get('reserved_usd'))
    data["fuas"].pop("images",None)
    cfroot=HERE.parent/'elva_20261116/run_outputs/stage3_qc_energy_matched_v1/independent_analysis'
    cf=read(cfroot/'verified_summary.json')
    data['counterfactual_qc']={'summary':{k:v for k,v in (cf or {}).items() if k!='rows'},
        'prefix':relative(cfroot)+'/',
        'panels':[{'patient':p.name.removesuffix('_zoom.png'),'image':p.name}
                  for p in sorted(cfroot.glob('*_zoom.png'))],
        'url':'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/fu57cgpo'}
    data['research_steps']=[
        {'step':1,'name':'Baseline · 2D / adjacent-slice U-Net','status':'Completed pilots; not full cross-validation',
         'evidence':'1-slice control and 3-slice context completed. 5-slice matched continuation is not established here.'},
        {'step':2,'name':'Hardship · Dropout / random / gradient-guided suppression','status':'Partly complete · no established benefit; ordinary Dropout baseline still pending',
         'evidence':'Random5/RSC5 completed without established Dice benefit. Ordinary elementwise Dropout p=.1 vs p=0: '+dropout_display['status']+'. '+dropout_display['note']},
        {'step':3,'name':'Counterfactual construction and validity','status':'Diagnostics completed; scientific gate failed',
         'evidence':'Original 12-patient/288-edit Stage3B has six negative median contrasts. New texture diagnostic: 8 eligible/4 excluded, positive contrasts 4/8,5/8,6/8 across doses; anatomy/healthy-tissue validity still unverified. Step4 remains gated.'},
        {'step':4,'name':'Counterfactual-guided protected suppression','status':'Not trained · validity-gated',
         'evidence':'Do not use unvalidated synthetic lesion removal to label channels as causal. Requires stronger controls/domain review.'},
        {'step':5,'name':'Normal → hardship → normal schedule','status':'RSC version completed; counterfactual version not run',
         'evidence':'3+6+3 schedule: final Dice .501090 vs control .499836. Best checkpoint precedes RSC; no established benefit.'},
        {'step':6,'name':'10 / 25 / 50 / 100% training-patient efficiency','status':'Training loop tested locally; cloud training not yet run',
         'evidence':'21 / 51 / 102 / 204 nested training patients; must use identical random initialization, not full-data W0.'}]
    if data['paired_preflight']:data['paired_preflight'].pop('rows',None)
    repaired_root=OUT/'remote/paired_repair_v2'
    data['repair_launch']=read(OUT/'paired_repair_v2_launch.json',{})
    data['repair_gate']=read(repaired_root/'results/CPU_STREAM_GATE.json',{})
    data['repair_gate'].pop('rows',None)
    data['repair_audit']=read(repaired_root/'AUDIT_PASSED.json')
    data['repair_failed']=read(repaired_root/'FAILED.json')
    for arm in ['control','anatomy','context3','rsc_continuous','rsc_schedule']:
        root=repaired_root/'results'/arm
        complete=read(root/'COMPLETE.json');failed=read(root/'FAILED.json')
        wb=read(root/'wandb.json',{});qualitative={}
        for phase in ['best','final']:
            manifest=read(root/f'qualitative_{phase}.json',{})
            rows=manifest.get('rows',[])
            qualitative[phase]=manifest if rows and all((root/r['image']).is_file() for r in rows) else {}
        data['repaired'].append({'arm':arm,'pilot':'paired_repair_v2','complete':bool(complete),
            'status':'failed; outputs retained' if failed else ('complete; independently audited' if data['repair_audit'] else 'complete; audit pending') if complete else 'stopped; pilot failed' if data['repair_failed'] else 'running/exporting' if root.exists() else 'waiting in sequential queue',
            'metrics':{p:read(root/f'{p}_metrics.json') for p in ['best','final']},
            'history':read(root/'history.json',[]),'url':wb.get('url'),'qualitative':qualitative,
            'failure':failed,'prefix':relative(root)+'/'})
    for pilot,arms in [("sampling_v1",["slice_uniform","patient_uniform","lesion_balanced"]),("anatomy_context_v1",["anatomy","context3"]),("adaptive_v1",["rsc_continuous","rsc_schedule"])]:
        audit=read(OUT/'remote'/pilot/'AUDIT_PASSED.json')
        blocked=read(OUT/'remote'/pilot/'AUDIT_BLOCKED.json')
        if audit and audit.get('status')=='passed':
            publication=read(OUT/'remote'/pilot/'publication.json',{})
            data['audits'].append({'pilot':pilot,'paired':audit['paired'],
                'url':publication.get('url') if publication.get('status')=='finished' else None})
        for arm in arms:
            root=OUT/"remote"/pilot/arm
            complete=read(root/"COMPLETE.json")
            metrics={p:read(root/f"{p}_metrics.json") for p in ["best","final"]}
            wb=read(root/"wandb.json",{})
            qualitative={}
            for phase in ["best","final"]:
                manifest=read(root/f"qualitative_{phase}.json",{})
                rows=manifest.get("rows",[])
                qualitative[phase]=manifest if rows and all((root/r["image"]).is_file() for r in rows) else {}
            data["experiments"].append({"arm":arm,"pilot":pilot,"status":("complete; comparison blocked" if blocked else "complete") if complete else ("running/exporting" if root.exists() else "queued"),
                "complete":bool(complete),"metrics":metrics,"history":read(root/"history.json",[]),"url":wb.get("url"),
                "qualitative":qualitative,"prefix":relative(root)+'/'})
    recovery_root=OUT/'remote/rsc_recovery_v2'
    ra=read(recovery_root/'RECOVERY_AUDIT.json')
    valid_ra=bool(ra and ra.get('status')=='recovery_artifacts_passed' and
        ra.get('execution')=='rsc_recovery_v2' and ra.get('control',{}).get('arm')=='control' and
        [a.get('arm') for a in ra.get('arms',[])]==['rsc_continuous','rsc_schedule'])
    data['recovery_audit']=ra if valid_ra else None
    data['recovery_launch']=read(OUT/'rsc_recovery_v2_launch.json',{})
    data['recovery_publication']=read(recovery_root/'publication.json',{})
    data['recovery']=[]
    for arm in ['control','rsc_continuous','rsc_schedule']:
        root=repaired_root/'results/control' if arm=='control' else recovery_root/'results'/arm
        complete=read(root/'COMPLETE.json');qualitative={}
        for phase in ['best','final']:
            manifest=read(root/f'qualitative_{phase}.json',{})
            rows=manifest.get('rows',[])
            qualitative[phase]=manifest if rows and all((root/r['image']).is_file() for r in rows) else {}
        data['recovery'].append({'arm':arm,'pilot':'paired_repair_v2' if arm=='control' else 'rsc_recovery_v2',
            'reference_only':arm=='control','complete':bool(complete),
            'status':('archived control; reference only' if arm=='control' else
                'complete; recovery independently audited' if valid_ra else 'complete; audit pending') if complete else
                'failed; outputs retained' if (recovery_root/'FAILED.json').exists() else 'pending',
            'metrics':{p:read(root/f'{p}_metrics.json') for p in ['best','final']},
            'history':read(root/'history.json',[]),'url':read(root/'wandb.json',{}).get('url'),
            'qualitative':qualitative,'prefix':relative(root)+'/'})
    lr_identity='lr_diagnostic_v2' if (OUT/'lr_diagnostic_v2_launch.json').exists() else 'lr_diagnostic_v1'
    lr_root=OUT/'remote'/lr_identity
    la=read(lr_root/'LR_AUDIT.json')
    valid_la=bool(la and la.get('status')=='lr_artifacts_passed' and la.get('execution')==lr_identity
                  and [a.get('arm') for a in la.get('arms',[])]==['lr1e4','lr3e5'])
    data['lr_audit']=la if valid_la else None
    data['lr_launch']=read(OUT/f'{lr_identity}_launch.json',{})
    data['lr_previous_failure']={'launch':read(OUT/'lr_diagnostic_v1_launch.json',{}),
        'failure':read(OUT/'remote/lr_diagnostic_v1/FAILED.json')} if lr_identity=='lr_diagnostic_v2' else None
    data['lr_publication']=read(lr_root/'publication.json',{})
    data['lr_diagnostic']=[]
    for arm in ['lr1e4','lr3e5']:
        root=lr_root/'results'/arm;complete=read(root/'COMPLETE.json');qualitative={}
        failed=read(root/'FAILED.json',read(lr_root/'FAILED.json'))
        for phase in ['best','final']:
            manifest=read(root/f'qualitative_{phase}.json',{});rows=manifest.get('rows',[])
            qualitative[phase]=manifest if rows and all((root/r['image']).is_file() for r in rows) else {}
        data['lr_diagnostic'].append({'arm':arm,'pilot':lr_identity,'complete':bool(complete),
            'status':'failed; outputs preserved' if failed else 'complete; independently audited' if complete and valid_la
                     else 'complete; audit pending' if complete else 'running/exporting' if root.exists() else 'queued',
            'metrics':{p:read(root/f'{p}_metrics.json') for p in ['best','final']},
            'history':read(root/'history.json',[]),'url':read(root/'wandb.json',{}).get('url'),
            'qualitative':qualitative,'prefix':relative(root)+'/'})
    effroot=OUT/'remote/efficiency_random_v1'
    ea=read(effroot/'EFFICIENCY_AUDIT.json')
    data['efficiency_audit']=ea if ea and ea.get('status')=='efficiency_artifacts_passed' and ea.get('execution')=='efficiency_random_v1' else None
    ep=read(effroot/'publication.json',{})
    valid_ep=bool(data['efficiency_audit'] and ep.get('status')=='finished'
        and ep.get('audit_sha256')==hashlib.sha256((effroot/'EFFICIENCY_AUDIT.json').read_bytes()).hexdigest()
        and str(ep.get('url','')).startswith('https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/'))
    data['efficiency_publication']=ep if valid_ep else {}
    data['efficiency_chart']=relative(effroot/'audited_learning_curves.png') if valid_ep and (effroot/'audited_learning_curves.png').is_file() else None
    data['efficiency_launch']=read(OUT/'efficiency_random_v1_launch.json',{})
    data['efficiency_failure']=read(effroot/'FAILED.json')
    data['efficiency_runs']=[]
    for percent in (10,25,50,100):
        arm=f'labels{percent}';root=effroot/'results'/arm;complete=read(root/'COMPLETE.json');qualitative={}
        for phase in ('best','final'):
            manifest=read(root/f'qualitative_{phase}.json',{});rows=manifest.get('rows',[])
            qualitative[phase]=manifest if rows and all((root/r['image']).is_file() for r in rows) else {}
        zero=read(root/'epoch_zero.json',{})
        data['efficiency_runs'].append({'arm':arm,'pilot':'efficiency_random_v1','complete':bool(complete),
            'status':'complete; independently audited' if complete and data['efficiency_audit'] else 'complete; audit pending' if complete else 'failed; retained' if (root/'FAILED.json').exists() or data['efficiency_failure'] else 'running/exporting' if root.exists() else 'queued in same app' if data['efficiency_launch'] else 'not launched',
            'metrics':{p:read(root/f'{p}_metrics.json') for p in ('best','final')},
            'history':read(root/'history.json',[]),'initial_dice':zero.get('summary',{}).get('val/patient_dice'),
            'initialization':'random','url':read(root/'wandb.json',{}).get('url'),
            'qualitative':qualitative,'prefix':relative(root)+'/'})
    if data['efficiency_launch']:
        data['research_steps'][5]['status']='Cloud failure retained; see Data efficiency tab' if data['efficiency_failure'] else 'Cloud study launched; see Data efficiency tab' if not data['efficiency_audit'] else 'Baseline label-efficiency study independently audited'
    for id,name,status,note in [
        ("sampling","Sampling controls","running","Slice-uniform vs patient-uniform vs patient/component/uterine-negative sampling; equal update budget."),
        ("anatomy","Auxiliary uterine anatomy","implemented; queued","Wall/cavity auxiliary supervision; no hard containment rule."),
        ("context","Adjacent-slice context","implemented; queued","Center-only W0 initialization preserves starting predictions."),
        ("hardship","Adaptive hardship","implemented; queued","3 normal + 6 RSC5 + 3 full-capacity epochs vs continuous RSC5 and control."),
        ("patches","Native high-resolution patches","planned","Requires native-data/label audit and GT-independent sliding-window inference."),
        ("counterfactual","Counterfactual-guided suppression","quality-gated","Prior equal-energy sham controls did not establish lesion-specific effects. No efficacy claim."),
        ("external","External frozen inference","running / local","Unlabeled FUAS: qualitative only; no fabricated ground truth or metrics."),
        ("efficiency","10/25/50/100% data efficiency","planned","Must start without full-UMD pretrained exposure; nested training-only subsets.")]:
        if id=="external" and data["external"]:status="qualitative subset complete"
        if id=="patches" and data["native_audit"]:status="12-patient raw-label audit done; training planned"
        if id=='efficiency' and data['efficiency_launch']:
            status='failed; preserved' if data['efficiency_failure'] else 'complete; independently audited' if data['efficiency_audit'] else 'complete; audit pending' if all(r['complete'] for r in data['efficiency_runs']) else 'launched; sequential queue'
        if id=="sampling" and all(x["complete"] for x in data["experiments"] if x["pilot"]=="sampling_v1"):status="complete; audit required"
        arm_categories={'sampling':['slice_uniform','patient_uniform','lesion_balanced'],
                        'anatomy':['anatomy'],'context':['context3'],'hardship':['rsc_continuous','rsc_schedule']}
        if id in arm_categories:
            runs=[x for x in data['experiments'] if x['arm'] in arm_categories[id]]
            if all(x['complete'] for x in runs):
                status='complete; independently audited' if all(any(a['pilot']==x['pilot'] for a in data['audits']) for x in runs) else 'complete; audit pending'
            elif any(x['status']=='running/exporting' for x in runs):status='running/exporting'
            elif any((OUT/f"{x['pilot']}_launch.json").exists() for x in runs):status='job launched; waiting for output'
        if data['scientific_hold'] and data['scientific_hold'].get('resolved') is not True:
            if id=='anatomy':status='outputs retained; comparison audit blocked'
            elif id=='context':status='outputs retained; comparison audit blocked' if all(x['complete'] for x in runs) else status+'; comparison on hold'
            elif id=='hardship':status='held before launch; stream review required'
        data["queue"].append({"id":id,"name":name,"status":status,"note":note})
    if data['repair_launch']:
        data['queue'].insert(1,{'id':'paired','name':'Paired repair v2 · five matched arms',
            'status':'failed; evidence preserved' if data['repair_failed'] else 'complete; independently audited' if data['repair_audit'] else 'complete; audit pending' if all(x['complete'] for x in data['repaired']) else 'running; sequential queue',
            'note':'New control + anatomy + 3-slice context + continuous/scheduled RSC. Separate protocol; never pool with blocked v1.'})
        for q in data['queue']:
            if q['id']=='hardship':q['status']='v1 plan superseded; included in paired v2'
    if data['recovery_launch']:
        data['queue'].insert(2,{'id':'recovery','name':'RSC recovery v2 · two arms',
            'status':'complete; independently audited' if valid_ra else 'complete; audit pending' if all(x['complete'] for x in data['recovery']) else 'running/exporting',
            'note':'Different-container restart from raw W0, matched to archived control. Parent cancellation remains preserved.'})
        for q in data['queue']:
            if q['id']=='hardship':q['status']='see separate RSC recovery v2 tab'
    if data['lr_launch']:
        data['queue'].insert(0,{'id':'learningrate','name':'Learning-rate diagnostic · two matched controls',
            'status':'complete; independently audited' if valid_la else 'failed; preserved' if (lr_root/'FAILED.json').exists()
                     else 'complete; audit pending' if all(x['complete'] for x in data['lr_diagnostic']) else 'running; sequential queue',
            'note':'1e-4 vs 3e-5; same raw W0, no RSC. Final epoch12 primary, validation-best secondary.'})
    if data['native_detail']['launch']:
        data['queue'].insert(0,{'id':'nativedetail','name':'Native detail · matched reduced-detail control',
            'status':data['native_detail']['status'],
            'note':'Native-grid full-image inference, identical native footprints; actual input tiles separate from source MRI. No resized-grid score comparison.'})
        for q in data['queue']:
            if q['id']=='patches':q['status']='historical 12-TRAIN label audit; see Native detail for new training'
    data['queue'].insert(0,{'id':'ordinarydropout','name':'Ordinary Dropout vs matched control',
        'status':dropout_display['status'], 'note':dropout_display['note']})
    (DIST/"data.js").write_text("window.CAMPAIGN="+json.dumps(data,allow_nan=False).replace('<','\\u003c')+";\n")
    print(DIST/"index.html")

if __name__=="__main__":main()
