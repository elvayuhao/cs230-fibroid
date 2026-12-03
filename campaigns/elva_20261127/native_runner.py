"""Unlaunched native-detail two-arm trainer; no Modal launch or budget authority.

The production wrapper, raw-source final audit, resource smoke and independent
artifact auditor still need to be reviewed before using this on a paid GPU.
"""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from PIL import Image

from campaigns.elva_20261127 import native_training_core as c
from campaigns.elva_20261127 import native_patches as n
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid import paired_continuation as p
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet

EXECUTION = 'native_detail_v1'


class ValidationCases:
    """Lazy adapter for the established all-slice exporter; does not retain cases."""
    def __init__(self, store, ids):
        self.store, self.ids = store, list(ids)

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        for pid in self.ids:
            case = self.store[pid]
            if case['id'] != pid:
                raise ValueError('Qualitative patient identity mismatch')
            yield {**case, 'myoma': case['labels'] == 3}


def export_views(out, val, cfg):
    """One deterministic real inference tile per patient; no GT-selected probes."""
    folder = out/'model_input_views'; folder.mkdir(exist_ok=False)
    rows = []
    for pid in cfg['validation_ids']:
        image = val[pid]['image']
        size = cfg['patch_size']; z = len(image)//2
        ys, xs = n.axis_starts(image.shape[1], size, cfg['stride']), n.axis_starts(image.shape[2], size, cfg['stride'])
        y, x = ys[len(ys)//2], xs[len(xs)//2]
        tile = image[z:z+1, y:y+size, x:x+size].float()
        tile = torch.nn.functional.pad(tile, (0,size-tile.shape[-1],0,size-tile.shape[-2]), mode='replicate')[None]
        viewed = n.detail_view(tile, cfg['arm'])
        original, actual = tile[0,0].numpy(), viewed[0,0].numpy()
        np.savez_compressed(folder/f'{pid}.npz', native_tile=original, model_input_tile=actual,
                            z=z, y=y, x=x, patch_size=size)
        low, high = np.percentile(original, [.5, 99.5])
        panels = [(np.clip((a-low)/max(float(high-low),1e-8),0,1)*255).astype(np.uint8)
                  for a in (original,actual)]
        Image.fromarray(np.concatenate(panels, axis=1)).save(folder/f'{pid}.jpg',quality=90)
        rows.append({'patient':pid,'slice':z,'y':y,'x':x,'patch_size':size,
                     'image':f'model_input_views/{pid}.jpg','arrays':f'model_input_views/{pid}.npz',
                     'native_tile_sha256':c.tensor_digest(tile),'model_input_sha256':c.tensor_digest(viewed)})
    p.atomic_write_json(out/'model_input_views.json',{
        'panel_order':['native source tile','actual model input tile (no training augmentation)'],
        'selection':'middle slice and middle available full-inference window; independent of annotation',
        'arm':cfg['arm'],'rows':rows})
    return rows


def export_phase(out, val, cfg, report, phase):
    if report['patient_ids'] != cfg['validation_ids']:
        raise ValueError('Qualitative report patient order changed')
    cases = ValidationCases(val, cfg['validation_ids'])
    rows = p.export_qualitative(out,cases,report,phase)
    path = out/f'qualitative_{phase}.json'
    manifest = json.loads(path.read_text())
    manifest.update(grid='native voxel index', model_view=cfg['arm'],
        panel_order=['source MRI (not exact degraded model tile)','ground truth (cyan)',
                     'stitched full-image prediction (yellow)','TP green/FN cyan/FP pink'],
        inference='all sliding windows; coordinates depend only on image dimensions',
        actual_model_input_examples='model_input_views.json')
    p.atomic_write_json(path,manifest)
    return rows


class Sink(p.WandbSink):
    def __init__(self,out,cfg):
        import wandb
        self.wandb=wandb
        self.run=wandb.init(entity=p.ENTITY,project=p.PROJECT,group='elva_20261130_'+EXECUTION,
            name=cfg['arm'],config=cfg,dir=str(out),job_type='native-detail-ablation',
            settings=wandb.Settings(base_url=p.BASE),
            notes='Native-grid validation, full-image annotation-independent sliding inference. '
                  'Source MRI panel is not necessarily the degraded tile consumed by the model. '
                  'One fold/seed, repeated validation; no clinical/generalization claim.')
        self.run.define_metric('epoch')
        for key in ('val/*','train/*','best/*'):self.run.define_metric(key,step_metric='epoch')
        p.atomic_write_json(out/'wandb.json',{'id':self.run.id,'entity':p.ENTITY,'project':p.PROJECT,
            'url':f'https://forge.coreweave.com/wandb/{p.ENTITY}/{p.PROJECT}/runs/{self.run.id}'})

    def finish(self,out,summary,best,final,phase_rows):
        for phase,rows in phase_rows.items():
            table=self.wandb.Table(columns=['patient','slice','slice_dice','TP','FN','FP','source_GT_prediction_errors'])
            for r in rows:
                table.add_data(r['patient'],r['slice'],r['slice_dice'],r['tp'],r['fn'],r['fp'],
                    self.wandb.Image(str(out/r['image']),caption='Native source MRI | GT | stitched prediction | errors; exact model tile examples logged separately'))
            self.run.log({f'qualitative/{phase}_all_validation_slices':table})
        views=json.loads((out/'model_input_views.json').read_text())
        viewtable=self.wandb.Table(columns=['patient','slice','native_vs_actual_input'])
        for r in views['rows']:
            viewtable.add_data(r['patient'],r['slice'],self.wandb.Image(str(out/r['image']),
                caption='Native source tile | actual model input tile; annotation-independent window'))
        self.run.log({'qualitative/model_input_tiles':viewtable})
        self.run.summary.update({**summary,**p.numeric_summary(best),**p.numeric_summary(final)})
        artifact=self.wandb.Artifact(f'native-detail-{self.run.id}',type='validation-evidence')
        for path in out.glob('*.json'):artifact.add_file(str(path))
        self.run.log_artifact(artifact);self.run.finish()


def train_arm(train,val,metadata,cutoff,initial,out,cfg,*,device='cpu',reference=None,sink_factory=Sink):
    """Actual runner tested with tiny models; no implicit overwrite or relaunch."""
    c.check_scope(cfg['train_ids'],cfg['validation_ids'],cfg['test_not_loaded'],metadata)
    if (cfg['execution']!=EXECUTION or cfg['arm'] not in n.ARMS
            or cfg['threshold']!=.5 or cfg['initialization']!='raw_w0'
            or cfg['frozen_bn_running_stats'] is not True or cfg['bn_affine_trainable'] is not True
            or cfg['small_voxel_cutoff_training_only']!=cutoff
            or min(cfg['epochs'],cfg['steps_per_epoch'],cfg['batch_size'])<1
            or parameter_digest(initial)!=cfg['initialization_sha256']
            or any(not torch.isfinite(v).all() for v in initial.values())):
        raise ValueError('Native arm protocol/initialization mismatch')
    if cfg['arm']=='native_detail' and reference is None:
        raise ValueError('Native detail requires completed matched reduced-detail reference')
    if reference is not None:
        reference=Path(reference)
        previous=json.loads((reference/'config.json').read_text())
        done=json.loads((reference/'COMPLETE.json').read_text())
        if ((reference/'FAILED.json').exists() or previous['arm']!='reduced_detail'
                or cfg['arm']!='native_detail' or done['completed_epochs']!=cfg['epochs']
                or done['config_sha256']!=p.json_sha(previous)
                or {k:v for k,v in cfg.items() if k!='arm'}!={k:v for k,v in previous.items() if k!='arm'}):
            raise ValueError('Native matched reference provenance mismatch')
    out=Path(out)
    if out.exists():raise RuntimeError('No overwrite/implicit resume')
    out.mkdir(parents=True,exist_ok=False);(out/'streams').mkdir()
    p.atomic_write_json(out/'config.json',cfg)
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    model=UNet(1,channels=tuple(cfg['model_channels'])).to(device);model.load_state_dict(initial,strict=True)
    bn=FrozenBNRunningStats(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    history=[];sink=None
    try:
        report=c.evaluate(model,val,cfg['validation_ids'],cutoff,bn,cfg,phase='val',device=device)
        best_dice=initial_dice=float(np.mean([r['dice'] for r in report['patients']]))
        best_epoch=0
        p.atomic_write_json(out/'epoch_zero.json',p.serial_report(report))
        c.checkpoint(out/'best.pt',model,optimizer,bn,cfg,0,0,best_dice,[])
        initial_numbers=p.numeric_summary(report)
        # Same W0 tensor digest, not equal Dice: model input views differ intentionally.
        del report
        with c.isolated_rng():
            sink=sink_factory(out,cfg);sink.log({'epoch':0,'val/dice':initial_dice,**initial_numbers})
        for epoch in range(1,cfg['epochs']+1):
            start=time.monotonic()
            ref=None if reference is None else json.loads((reference/'streams'/f'epoch_{epoch:02d}.json').read_text())
            trained=c.train_epoch(model,optimizer,bn,train,metadata,cfg,epoch,device=device,reference=ref)
            p.atomic_write_json(out/'streams'/f'epoch_{epoch:02d}.json',trained['rows'])
            report=c.evaluate(model,val,cfg['validation_ids'],cutoff,bn,cfg,phase='val',device=device)
            dice=float(np.mean([r['dice'] for r in report['patients']]))
            if dice>best_dice:
                best_dice,best_epoch=dice,epoch
                c.checkpoint(out/'best.pt',model,optimizer,bn,cfg,epoch,best_epoch,best_dice,trained['rows'])
            c.checkpoint(out/'last.pt',model,optimizer,bn,cfg,epoch,best_epoch,best_dice,trained['rows'])
            row={'epoch':epoch,'train/loss':trained['loss'],'steps':trained['steps'],
                 'val/dice':dice,'best/val_dice':best_dice,'best/epoch':best_epoch,
                 'stream_sha256':trained['stream_sha256'],'seconds':time.monotonic()-start,
                 **p.numeric_summary(report)}
            history.append(row);p.atomic_write_json(out/'history.json',history)
            p.atomic_write_json(out/f'epoch_{epoch:02d}.json',p.serial_report(report))
            with c.isolated_rng():sink.log(row)
            print(json.dumps(row),flush=True)
            if epoch<cfg['epochs']:del report
        report['phase']='final'
        report['summary']={('final/'+k[4:] if k.startswith('val/') else k):v for k,v in report['summary'].items()}
        p.atomic_write_json(out/'final_metrics.json',p.serial_report(report))
        final_rows=export_phase(out,val,cfg,report,'final')
        final=p.serial_report(report);del report
        model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model'])
        bn.assert_unchanged(model)
        best=c.evaluate(model,val,cfg['validation_ids'],cutoff,bn,cfg,phase='best',device=device)
        p.atomic_write_json(out/'best_metrics.json',p.serial_report(best))
        best_rows=export_phase(out,val,cfg,best,'best')
        best=p.serial_report(best)
        export_views(out,val,cfg)
        if hasattr(train,'verify_all'):train.verify_all()
        if hasattr(val,'verify_all'):val.verify_all()
        summary={'status':'complete','completed_epochs':len(history),'best_epoch':best_epoch,
                 'best_dice':best_dice,'final_dice':dice,'initial_native_view_dice':initial_dice,
                 'initialization_sha256':cfg['initialization_sha256'],'config_sha256':p.json_sha(cfg),
                 'small_voxel_cutoff_training_only':cutoff,'test_pixels_loaded':0,
                 'qualitative_slices':len(best_rows),'comparison_status':'pending independent audit',
                 'grid':'native; not directly comparable to resized-grid metrics'}
        p.atomic_write_json(out/'TRAINING_COMPLETE.json',summary)
        with c.isolated_rng():sink.finish(out,summary,best,final,{'best':best_rows,'final':final_rows})
        p.atomic_write_json(out/'COMPLETE.json',summary)
        return summary
    except BaseException as exc:
        p.atomic_write_json(out/'FAILED.json',{'type':type(exc).__name__,'error':str(exc),'history_epochs':len(history)})
        if sink is not None:
            try:
                with c.isolated_rng():sink.fail()
            except Exception:pass
        raise
