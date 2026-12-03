"""Label-budget baseline study from random initialization, isolated from W0 runs.

Four nested TRAIN subsets; equal optimizer steps, trainable BN statistics.
Unused training cases are not loaded. No pretrained weights, pseudo-labels or
test pixels. This measures baseline label efficiency, not a proven benefit of
counterfactual guidance. Production launch still requires separate review.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[2]
if (REPO/'fibroid').is_dir():sys.path.insert(0,str(REPO))
from fibroid import paired_continuation as p
from fibroid.model import UNet
from fibroid.train import capture_rng, restore_rng
try:
    from campaigns.elva_20261127.native_patches import nested_training_subsets
except ModuleNotFoundError:
    from native_patches import nested_training_subsets

EXECUTION='efficiency_random_v1'
PERCENTAGES=(10,25,50,100)


def parameter_digest(state):
    import hashlib
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()+b'\0'+str(v.dtype).encode()+b'\0'+str(tuple(v.shape)).encode()+b'\0')
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class EvalGuard:
    """Check eval doesn't change BN. Unlike W0 continuation, BN trains normally."""
    def __init__(self,model):
        self.before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()
                     if 'running_' in k or 'num_batches_tracked' in k}
    def enforce(self,model):
        if model.training:raise RuntimeError('Evaluation must use model.eval()')
    def assert_unchanged(self,model,**kwargs):
        if any(not torch.equal(model.state_dict()[k].cpu(),v) for k,v in self.before.items()):
            raise RuntimeError('BatchNorm buffers changed during evaluation')


def evaluate(model,val_cases,train_cases,device,phase):
    return p.evaluate(model,val_cases,train_cases,1,device,EvalGuard(model),p.DiceBCELoss(),phase)


def save_checkpoint(path,model,optimizer,cfg,epoch,best_epoch,best_dice,rows):
    payload={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':capture_rng(),
        'config':cfg,'epoch':epoch,'next_epoch':epoch+1,'best_epoch':best_epoch,'best_dice':best_dice,
        'data_stream':{'mode':'keyed_epoch_batch','next_epoch':epoch+1,'sha256':p.json_sha(rows)},
        'initialization_sha256':cfg['initialization_sha256'],'bn_mode':'training; eval frozen'}
    temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)


def restore_checkpoint(path,model,optimizer,cfg):
    ckpt=torch.load(path,map_location=next(model.parameters()).device,weights_only=False)
    if ckpt['config']!=cfg or ckpt['next_epoch']!=ckpt['epoch']+1:
        raise RuntimeError('Resume config/epoch changed')
    rows=[] if ckpt['epoch']==0 else json.loads((path.parent/'streams'/f"epoch_{ckpt['epoch']:02d}.json").read_text())
    if ckpt['data_stream']['sha256']!=p.json_sha(rows):raise RuntimeError('Resume input stream changed')
    model.load_state_dict(ckpt['model']);optimizer.load_state_dict(ckpt['optimizer']);restore_rng(ckpt['rng'])
    return ckpt


def check_membership(train,val,cfg):
    ids=[c['id'] for c in train];vids=[c['id'] for c in val]
    if (ids!=cfg['train_ids'] or vids!=cfg['validation_ids'] or not ids or not vids
            or len(set(ids+vids+cfg['test_not_loaded']))!=len(ids+vids+cfg['test_not_loaded'])
            or set(ids)&set(cfg['unused_training_ids'])
            or cfg['pretrained'] is not False or cfg['initialization']!='random'):
        raise RuntimeError('Label budget / split / initialization leakage')


class Sink(p.WandbSink):
    def __init__(self,out,config):
        import wandb
        self.wandb=wandb
        self.run=wandb.init(entity=p.ENTITY,project=p.PROJECT,
            group='elva_20261130_'+EXECUTION,name=config['arm'],config=config,dir=str(out),
            job_type='random-init-label-budget-baseline',
            settings=wandb.Settings(base_url=p.BASE),
            notes='Random initialization; nested training labels only, trainable BN, equal update budget. Not a counterfactual-method efficacy study. Small proxy cutoff varies by subset; do not compare that recall as an identical subgroup.')
        self.run.define_metric('epoch')
        for key in ('val/*','train/*','best/*'):self.run.define_metric(key,step_metric='epoch')
        p.atomic_write_json(out/'wandb.json',{'id':self.run.id,'entity':p.ENTITY,'project':p.PROJECT,
            'url':f'https://forge.coreweave.com/wandb/{p.ENTITY}/{p.PROJECT}/runs/{self.run.id}'})

    def finish(self,out,summary,best,rows):
        table=self.wandb.Table(columns=['patient','slice','slice_dice','TP','FN','FP','input_GT_prediction_errors'])
        for row in rows:
            table.add_data(row['patient'],row['slice'],row['slice_dice'],row['tp'],row['fn'],row['fp'],
                self.wandb.Image(str(out/row['image']),caption='Validation only: input | GT | prediction | errors'))
        self.run.log({'qualitative/all_validation_slices':table,**p.numeric_summary(best)})
        self.run.summary.update({**summary,**p.numeric_summary(best)})
        artifact=self.wandb.Artifact(f'efficiency-random-{self.run.id}',type='validation-evidence')
        for path in sorted(out.glob('*.json')):artifact.add_file(str(path))
        self.run.log_artifact(artifact);self.run.finish()


def train_arm(train,val,initial,out,cfg,*,device='cpu',sink_factory=Sink):
    """Same production loop exercised by tiny real-optimization tests."""
    check_membership(train,val,cfg)
    if parameter_digest(initial)!=cfg['initialization_sha256']:
        raise RuntimeError('Random initialization changed')
    out=Path(out)
    if out.exists():raise RuntimeError('No overwrite or implicit resume')
    if min(cfg['epochs'],cfg['steps_per_epoch'],cfg['batch_size'])<1:
        raise ValueError('Invalid optimizer budget')
    out.mkdir(parents=True);(out/'streams').mkdir()
    p.atomic_write_json(out/'config.json',cfg)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    model=UNet(1,channels=tuple(cfg['model_channels'])).to(device)
    model.load_state_dict(initial,strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    criterion=p.DiceBCELoss();history=[];sink=None
    try:
        first=evaluate(model,val,train,device,'val')
        best_dice=float(np.mean([r['dice'] for r in first['patients']]))
        initial_dice=best_dice;best_epoch=0
        p.atomic_write_json(out/'epoch_zero.json',p.serial_report(first))
        save_checkpoint(out/'best.pt',model,optimizer,cfg,0,0,best_dice,[])
        with p.isolated_rng():
            sink=sink_factory(out,cfg);sink.log({'epoch':0,**p.numeric_summary(first),'val/dice':initial_dice})
        for epoch in range(1,cfg['epochs']+1):
            start=time.monotonic();model.train();rows=[];loss_total=0.
            for images,targets,row in p.batches(train,1,cfg['batch_size'],epoch,cfg['seed'],cfg['steps_per_epoch']):
                if any(pid not in cfg['train_ids'] for pid,z in row['identities']):
                    raise RuntimeError('Non-subset training example')
                optimizer.zero_grad(set_to_none=True)
                logits=model(images.to(device));loss=criterion(logits,targets[:,:1].to(device))
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):raise FloatingPointError('Nonfinite forward')
                loss.backward();p.assert_finite_gradients(model,f'epoch{epoch}')
                optimizer.step();p.assert_finite_parameters(model,f'epoch{epoch}')
                rows.append(row);loss_total+=float(loss.detach())
            if len(rows)!=cfg['steps_per_epoch']:raise RuntimeError('Unequal update budget')
            p.atomic_write_json(out/'streams'/f'epoch_{epoch:02d}.json',rows)
            report=evaluate(model,val,train,device,'val')
            dice=float(np.mean([r['dice'] for r in report['patients']]))
            if dice>best_dice:
                best_dice,best_epoch=dice,epoch
                save_checkpoint(out/'best.pt',model,optimizer,cfg,epoch,best_epoch,best_dice,rows)
            save_checkpoint(out/'last.pt',model,optimizer,cfg,epoch,best_epoch,best_dice,rows)
            row={'epoch':epoch,'train/loss':loss_total/len(rows),'val/dice':dice,
                 'best/val_dice':best_dice,'best/epoch':best_epoch,'steps':len(rows),
                 'stream_sha256':p.json_sha(rows),'seconds':time.monotonic()-start,**p.numeric_summary(report)}
            history.append(row);p.atomic_write_json(out/'history.json',history)
            p.atomic_write_json(out/f'epoch_{epoch:02d}.json',p.serial_report(report))
            with p.isolated_rng():sink.log(row)
            print(json.dumps(row),flush=True)
        p.atomic_write_json(out/'final_metrics.json',p.serial_report(report))
        p.export_qualitative(out,val,report,'final')
        model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model'])
        best=evaluate(model,val,train,device,'best')
        p.atomic_write_json(out/'best_metrics.json',p.serial_report(best))
        qualitative=p.export_qualitative(out,val,best,'best')
        summary={'status':'complete','completed_epochs':len(history),'best_epoch':best_epoch,
            'best_dice':best_dice,'final_dice':dice,'initial_random_dice':initial_dice,
            'initialization_sha256':cfg['initialization_sha256'],'train_patients':len(train),
            'test_pixels_loaded':0,'qualitative_slices':len(qualitative),
            'config_sha256':p.json_sha(cfg),'comparison_status':'pending independent audit'}
        p.atomic_write_json(out/'TRAINING_COMPLETE.json',summary)
        with p.isolated_rng():sink.finish(out,summary,best,qualitative)
        p.atomic_write_json(out/'COMPLETE.json',summary)
        return summary
    except BaseException as exc:
        p.atomic_write_json(out/'FAILED.json',{'error':f'{type(exc).__name__}: {exc}','history_epochs':len(history)})
        if sink:
            try:
                with p.isolated_rng():sink.fail()
            except Exception:pass
        raise


def run(args):
    torch.set_num_threads(4);p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required in production')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    out=Path(args.out)
    if out.exists():raise RuntimeError('Duplicate output identity')
    split=json.loads(Path(args.split).read_text());subsets=nested_training_subsets(split)
    expected=json.loads(Path(args.inventory).read_text())
    if set(r['patient'] for r in expected['files'] if r['split']=='train')!=set(split['train']):
        raise RuntimeError('Reference inventory mismatch')
    torch.manual_seed(0);initial=copy.deepcopy(UNet(1).state_dict())
    digest=parameter_digest(initial)
    out.mkdir(parents=True,exist_ok=False)
    torch.save({'model':initial,'seed':0,'pretrained':False,'sha256':digest},out/'random_initialization.pt')
    p.atomic_write_json(out/'subsets.json',subsets)
    p.atomic_write_json(out/'parent_split.json',split)
    for percent in PERCENTAGES:
        ids=subsets['subsets'][str(percent)]
        arm_split={'train':ids,'validation':split['validation'],'test_not_loaded':split['test_not_loaded']}
        tr,va,proof=p.load_verified_data(args.cache,arm_split,[r for r in expected['files'] if r['patient'] in ids])
        # Validate existing held-out cache hashes too, without loading unused TRAIN labels.
        allowed=set(ids+split['validation'])
        if {r['patient']:r['sha256'] for r in proof['files']}!={r['patient']:r['sha256'] for r in expected['files'] if r['patient'] in allowed}:
            raise RuntimeError('Reviewed input inventory changed')
        cfg={'execution':EXECUTION,'arm':f'labels{percent}','label_percent':percent,
            'train_ids':ids,'validation_ids':split['validation'],'test_not_loaded':split['test_not_loaded'],
            'unused_training_ids':sorted(set(split['train'])-set(ids)),
            'initialization':'random','pretrained':False,'initialization_sha256':digest,
            'model_channels':[32,64,128,256],'seed':0,'fold':0,'epochs':12,'steps_per_epoch':291,
            'batch_size':16,'lr':1e-3,'weight_decay':1e-4,'threshold':.5,
            'bn_mode':'train running statistics and affine; eval frozen','test_pixels_loaded':0,
            'cache_inventory':proof,'source_sha256':p.source_digest(),'runner_sha256':p.file_sha256(__file__),
            'environment':p.numerical_environment(),'primary_endpoint':'final_epoch_12',
            'compute':{'gpu':torch.cuda.get_device_name(0),'cudnn_deterministic':torch.backends.cudnn.deterministic,
                       'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
                       'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'mixed_precision':False},
            'limitations':'Single-fold/seed baseline label budget, not method efficacy. Equal updates mean unequal repeats/patient. Small-voxel cutoff derives only from this labeled subset and differs across arms.'}
        train_arm(tr,va,initial,out/cfg['arm'],cfg,device='cuda')
        p.verify_inventory_unchanged(args.cache,proof)
        del tr,va
    p.atomic_write_json(out/'EFFICIENCY_COMPLETE.json',{'status':'complete','execution':EXECUTION,
        'arms':[f'labels{n}' for n in PERCENTAGES],'test_pixels_loaded':0,
        'initialization_sha256':digest,'comparison_status':'pending independent audit'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('out','cache','split','inventory'):parser.add_argument('--'+name,required=True)
    run(parser.parse_args())
