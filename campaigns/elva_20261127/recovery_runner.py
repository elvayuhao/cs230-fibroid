"""Explicitly authorized two-arm restart, using unchanged paired training code.

Execution identity differs from the parent scientific protocol. Parent outputs
are read-only references; no implicit resume or modification of old evidence.
"""
import argparse
import json
from pathlib import Path
import sys

if Path(__file__).resolve().parents[2].joinpath('fibroid').is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from fibroid import paired_continuation as p

RECOVERY = 'rsc_recovery_v2'
ARMS = ('rsc_continuous', 'rsc_schedule')
ORIGINAL_SOURCE = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'


def read(path):
    return json.loads(Path(path).read_text())


def verify_parent_files(parent, expected):
    parent = Path(parent).resolve()
    if not expected:
        raise RuntimeError('Missing parent binding')
    for relative, sha in expected.items():
        path = (parent / relative).resolve()
        if not path.is_relative_to(parent) or not path.is_file() or p.file_sha256(path) != sha:
            raise RuntimeError(f'Parent evidence mismatch: {relative}')


def require_same_gate(current, parent):
    for key in ('status', 'batches', 'sampled_examples', 'environment', 'channels',
                'test_pixels_loaded', 'validation_pixels_loaded'):
        if current.get(key) != parent.get(key):
            raise RuntimeError(f'Recovery CPU gate differs: {key}')
    if len(current['rows']) != len(parent['rows']):
        raise RuntimeError('Recovery CPU gate incomplete')
    for old, new in zip(parent['rows'], current['rows']):
        p.assert_batch_match(old, new)


def require_same_config(config, reference):
    exclude = {'arm', 'slices', 'auxiliary_weight'}
    if config['arm'] not in ARMS or reference['arm'] != 'control':
        raise RuntimeError('Only unfinished RSC arms may restart')
    if {k:v for k,v in config.items() if k not in exclude} != {
            k:v for k,v in reference.items() if k not in exclude}:
        raise RuntimeError('Recovery compute/data/protocol differs from archived control')


class RecoverySink(p.WandbSink):
    def __init__(self, out, config):
        import wandb
        self.wandb = wandb
        self.run = wandb.init(entity=p.ENTITY, project=p.PROJECT,
            group='elva_20261129_' + RECOVERY, name=config['arm'], config=config,
            dir=str(out), job_type='explicit_rsc_recovery',
            tags=['recovery', 'paired-v2-protocol', 'validation-only'],
            notes='User-authorized restart from raw W0 after cancellation. New execution; parent control preserved. Not a completed five-arm same-container pilot.',
            settings=wandb.Settings(base_url=p.BASE))
        self.run.define_metric('epoch')
        for prefix in ('val/*', 'train/*', 'best/*'):
            self.run.define_metric(prefix, step_metric='epoch')
        p.atomic_write_json(out / 'wandb.json', {'id':self.run.id, 'entity':p.ENTITY,
            'project':p.PROJECT, 'execution':RECOVERY,
            'url':f'https://forge.coreweave.com/wandb/{p.ENTITY}/{p.PROJECT}/runs/{self.run.id}'})


def run(args):
    torch.set_num_threads(4)
    p.require_pinned_remote_cpu()
    if not torch.cuda.is_available() or p.source_digest() != ORIGINAL_SOURCE:
        raise RuntimeError('CUDA/unchanged original training source required')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    parent, out = Path(args.parent), Path(args.out)
    review = read(args.review)
    verify_parent_files(parent, review['parent_files'])
    if out.exists() or p.file_sha256(args.w0) != p.W0_EXPECTED_SHA256:
        raise RuntimeError('Duplicate output or wrong raw W0')
    split = read(parent/'results/split_ids.json')
    p.validate_split(split, (204,36,60))
    parent_proof = read(parent/'results/cache_inventory.json')
    train_files = [r for r in parent_proof['files'] if r['split']=='train']
    tr, va, proof = p.load_verified_data(args.cache, split, train_files)
    if proof != parent_proof:
        raise RuntimeError('Full train/validation cache inventory differs')
    if len(p.AnatomySlices(tr,1))//16 != 291 or any(c['image'].shape[1:]!=(256,256) for c in tr+va):
        raise RuntimeError('Changed geometry/update budget')
    gate = p.cpu_stream_gate(tr,16,291)
    require_same_gate(gate, read(parent/'results/CPU_STREAM_GATE.json'))
    reference = parent/'results/control'
    refconfig = read(reference/'config.json')
    configs = [p.make_config(arm,split,proof,args.w0,source_commit=refconfig['source_commit']) for arm in ARMS]
    for cfg in configs:
        require_same_config(cfg,refconfig)
    out.mkdir(parents=True,exist_ok=False)
    for name,value in [('split_ids',split),('cache_inventory',proof),('CPU_STREAM_GATE',gate)]:
        p.atomic_write_json(out/f'{name}.json',value)
    p.atomic_write_json(out/'EXECUTION.json',{'execution':RECOVERY,'protocol':p.PILOT,
        'parent':str(parent),'arms':ARMS,'restart_from':'raw W0 / epoch0',
        'source_sha256':ORIGINAL_SOURCE,'runner_sha256':p.file_sha256(__file__),
        'same_container_as_parent':False,'parent_files':review['parent_files'],
        'test_pixels_loaded':0,'comparison_status':'pending independent recovery/combined audit'})
    for cfg in configs:
        verify_parent_files(parent,review['parent_files'])
        p.verify_inventory_unchanged(args.cache,proof)
        p.train_arm(tr,va,split,proof,args.w0,out/cfg['arm'],cfg,gate,
                    reference=reference,sink_factory=RecoverySink)
    verify_parent_files(parent,review['parent_files'])
    p.verify_inventory_unchanged(args.cache,proof)
    p.atomic_write_json(out/'RECOVERY_COMPLETE.json',{'status':'complete','execution':RECOVERY,
        'arms':ARMS,'test_pixels_loaded':0,'comparison_status':'pending independent recovery/combined audit'})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('parent','out','cache','w0','review'):
        parser.add_argument('--'+key,required=True)
    run(parser.parse_args())
