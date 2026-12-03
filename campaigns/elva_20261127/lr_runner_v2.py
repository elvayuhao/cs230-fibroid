"""Learning-rate-only continuation using the unchanged, tested training loop.

Both controls start from raw W0, never from a validation-selected later model.
No monkeypatch of training code. Input streams are verified before training and
the actual recorded streams are checked after each arm before accepting it.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

if Path(__file__).resolve().parents[2].joinpath('fibroid').is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from fibroid import paired_continuation as p

EXECUTION = 'lr_diagnostic_v2'
RATES = {'lr1e4': 1e-4, 'lr3e5': 3e-5}
SOURCE = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'


def read(path):
    return json.loads(Path(path).read_text())


def verify_files(parent, expected):
    parent = Path(parent).resolve()
    if not expected:
        raise RuntimeError('Missing archived reference binding')
    for relative, sha in expected.items():
        path = (parent / relative).resolve()
        if not path.is_relative_to(parent) or not path.is_file() or p.file_sha256(path) != sha:
            raise RuntimeError(f'Archived evidence mismatch: {relative}')


def lr_config(base, name):
    if name not in RATES or base['arm'] != 'control':
        raise ValueError('Only the two prespecified control learning rates are allowed')
    cfg = copy.deepcopy(base)
    cfg.update(pilot=EXECUTION, comparison_arm=name, lr=RATES[name],
               primary_endpoint='final_epoch_12', selection_limit=
               'One fold/seed, repeated validation reuse. Final epoch primary; best secondary. No clinical/generalization claim.')
    check_config(cfg, base)
    return cfg


def check_config(cfg, reference):
    name = cfg.get('comparison_arm')
    if (name not in RATES or cfg.get('pilot') != EXECUTION or cfg.get('lr') != RATES[name]
            or cfg.get('arm') != 'control' or reference.get('arm') != 'control'
            or cfg.get('primary_endpoint') != 'final_epoch_12'):
        raise RuntimeError('Wrong prespecified LR arm/protocol')
    excluded = {'pilot', 'comparison_arm', 'lr', 'primary_endpoint', 'selection_limit'}
    if {k:v for k,v in cfg.items() if k not in excluded} != {
            k:v for k,v in reference.items() if k not in excluded}:
        raise RuntimeError('Non-learning-rate config drift')


def verify_streams(folder, reference, epochs=12, steps=291):
    """Actual completed stream evidence, not merely deterministic seed promises."""
    hashes = []
    for epoch in range(1, epochs + 1):
        actual = read(Path(folder) / 'streams' / f'epoch_{epoch:02d}.json')
        expected = read(Path(reference) / 'streams' / f'epoch_{epoch:02d}.json')
        if len(actual) != steps or len(expected) != steps:
            raise RuntimeError('Incomplete matched stream')
        for a, b in zip(expected, actual):
            p.assert_batch_match(a, b)
            if b.get('suppression_active') is not False:
                raise RuntimeError('Unexpected suppression in LR-only comparison')
        hashes.append(p.json_sha(actual))
    return {'status': 'passed', 'epochs': epochs, 'batches': epochs * steps,
            'actual_stream_sha256': hashes}


def full_stream_preflight(train_cases, reference, epochs=12, steps=291, batch_size=16):
    hashes = []
    for epoch in range(1, epochs + 1):
        expected = read(Path(reference) / 'streams' / f'epoch_{epoch:02d}.json')
        if len(expected) != steps:
            raise RuntimeError('Incomplete archived stream')
        rows = []
        for step, (_, _, row) in enumerate(p.batches(train_cases, 1, batch_size, epoch, 0, steps)):
            p.assert_batch_match(expected[step], row)
            rows.append(row)
        if len(rows) != steps:
            raise RuntimeError('Incomplete pretraining stream')
        hashes.append(p.json_sha(rows))
        print(json.dumps({'pretraining_stream_epoch':epoch,'verified_batches':len(rows)}),flush=True)
    return {'status':'passed', 'epochs':epochs, 'batches':epochs*steps,
            'test_pixels_loaded':0, 'validation_pixels_loaded':0, 'stream_sha256':hashes}


class LRSink(p.WandbSink):
    def __init__(self, out, config):
        import wandb
        self.wandb = wandb
        self.run = wandb.init(entity=p.ENTITY, project=p.PROJECT,
            group='elva_20261129_' + EXECUTION, name=config['comparison_arm'], config=config,
            dir=str(out), job_type='matched-learning-rate-diagnostic',
            tags=['lr-only', 'raw-W0', 'validation-only', 'epoch12-primary'],
            notes='Same-container two-control LR comparison, raw W0, frozen BN, no RSC. Final epoch primary; best secondary. Repeated validation selection; no clinical claim.',
            settings=wandb.Settings(base_url=p.BASE))
        self.run.define_metric('epoch')
        for prefix in ('val/*', 'train/*', 'best/*'):
            self.run.define_metric(prefix, step_metric='epoch')
        p.atomic_write_json(out/'wandb.json', {'id':self.run.id, 'entity':p.ENTITY,
            'project':p.PROJECT, 'execution':EXECUTION,
            'url':f'https://forge.coreweave.com/wandb/{p.ENTITY}/{p.PROJECT}/runs/{self.run.id}'})

    def finish(self, out, summary, best, rows):
        self.run.summary['primary/final_patient_dice'] = summary['final_dice']
        self.run.summary['secondary/selected_best_patient_dice'] = summary['best_dice']
        super().finish(out,summary,best,rows)


def run(args):
    torch.set_num_threads(4)
    p.require_pinned_remote_cpu()
    if not torch.cuda.is_available() or p.source_digest() != SOURCE:
        raise RuntimeError('CUDA/unchanged training source required')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    parent, out = Path(args.parent), Path(args.out)
    review = read(args.review)
    verify_files(parent, review['parent_files'])
    if out.exists() or p.file_sha256(args.w0) != p.W0_EXPECTED_SHA256:
        raise RuntimeError('Duplicate output or wrong raw W0')
    split = read(parent/'results/split_ids.json')
    p.validate_split(split, (204,36,60))
    proof0 = read(parent/'results/cache_inventory.json')
    tr, va, proof = p.load_verified_data(args.cache, split, [x for x in proof0['files'] if x['split']=='train'])
    if proof != proof0 or len(p.AnatomySlices(tr,1))//16 != 291:
        raise RuntimeError('Data or update budget changed')
    if any(c['image'].shape[1:] != (256,256) for c in tr+va):
        raise RuntimeError('Geometry changed')
    gate = p.cpu_stream_gate(tr,16,291)
    old_gate = read(parent/'results/CPU_STREAM_GATE.json')
    for key in ('status','batches','sampled_examples','environment','channels','test_pixels_loaded','validation_pixels_loaded'):
        if gate[key] != old_gate[key]:
            raise RuntimeError('Pinned CPU gate differs: '+key)
    for a,b in zip(gate['rows'],old_gate['rows']): p.assert_batch_match(a,b)
    reference = parent/'results/control'
    base = p.make_config('control',split,proof,args.w0,source_commit=review['source_commit'])
    if base != read(reference/'config.json'):
        raise RuntimeError('Archived control compute/config does not match')
    configs = [lr_config(base,name) for name in RATES]
    stream_gate = full_stream_preflight(tr,reference)
    out.mkdir(parents=True,exist_ok=False)
    for name,value in [('split_ids',split),('cache_inventory',proof),('CPU_STREAM_GATE',gate),
                       ('ALL_EPOCH_STREAM_GATE',stream_gate)]:
        p.atomic_write_json(out/f'{name}.json',value)
    p.atomic_write_json(out/'EXECUTION.json',{'execution':EXECUTION,'rates':RATES,
        'arms':list(RATES),'primary_endpoint':'final_epoch_12','restart_from':'raw W0; fresh AdamW',
        'training_source_sha256':SOURCE,'runner_sha256':p.file_sha256(__file__),
        'parent_files':review['parent_files'],'same_container_between_new_arms':True,
        'test_pixels_loaded':0,'comparison_status':'pending independent artifact audit'})
    for cfg in configs:
        verify_files(parent,review['parent_files']);p.verify_inventory_unchanged(args.cache,proof)
        folder = out/cfg['comparison_arm']
        # The unchanged loop treats both as ordinary controls; only lr differs.
        # All-epoch preflight above and actual post-arm streams below replace the
        # legacy reference arg, whose contract intentionally disallows lr changes.
        p.train_arm(tr,va,split,proof,args.w0,folder,cfg,gate,sink_factory=LRSink)
        checked = verify_streams(folder,reference)
        if cfg['comparison_arm'] != 'lr1e4':
            verify_streams(folder,out/'lr1e4')
        p.atomic_write_json(folder/'LR_STREAM_VERIFIED.json',checked)
    verify_files(parent,review['parent_files']);p.verify_inventory_unchanged(args.cache,proof)
    p.atomic_write_json(out/'LR_COMPLETE.json',{'status':'complete','execution':EXECUTION,
        'arms':list(RATES),'test_pixels_loaded':0,'comparison_status':'pending independent artifact audit'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('parent','out','cache','w0','review'):parser.add_argument('--'+key,required=True)
    run(parser.parse_args())
