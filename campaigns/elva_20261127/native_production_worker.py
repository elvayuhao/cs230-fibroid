"""Pure production worker: training then independent audit, no Modal imports."""
import argparse
from pathlib import Path
import random
import shutil
import numpy as np
import torch
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_production_contract as contract
from campaigns.elva_20261127 import audit_native as audit
from campaigns.elva_20261127 import native_store as store
from campaigns.elva_20261127 import audit_native_smoke_metadata as smeta
from fibroid.frozen_bn import is_bn_running_buffer_name

ROOT = Path('/runs/elva_campaign_20261127')
SOURCE = Path('/opt/elva')
W0 = Path('/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt')


class PrivateSink(q.runner.Sink):
    def __init__(self, out, cfg):
        contract.private_wandb()
        super().__init__(out, cfg)

    def finish(self, *args, **kwargs):
        contract.private_wandb()  # recheck immediately before any MRI tables
        return super().finish(*args, **kwargs)


def smoke_checkpoint_check(path, initial, stream, split, arm):
    """Independent actual smoke tensors/optimizer check before production starts.

    Smoke states are inspected, then discarded. Only original rawW0 is returned
    to training; no model.load_state_dict(smoke) call exists here.
    """
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['config']; expected = {**q.PROTOCOL, 'steps_per_epoch': 8}
    smeta.require(all(cfg.get(k) == v for k, v in expected.items()) and cfg['arm'] == arm and
        cfg['train_ids'] == split['train'] and cfg['validation_ids'] == split['validation'] and
        cfg['test_not_loaded'] == split['test_not_loaded'], 'Smoke checkpoint protocol')
    smeta.require(ck['epoch'] == 1 and ck['next_epoch'] == 2 and
        ck['initialization_sha256'] == q.parameter_digest(initial) and
        ck['data_stream'] == {'next_epoch': 2, 'sha256': q.p.json_sha(stream)},
        'Smoke checkpoint original W0/update provenance')
    smeta.require(set(ck['model']) == set(initial), 'Smoke model tensor inventory')
    for k, v in ck['model'].items():
        smeta.require(v.shape == initial[k].shape and v.dtype == initial[k].dtype and
                      torch.isfinite(v).all().item(), 'Invalid smoke tensor')
    buffers = {k: v for k, v in initial.items() if is_bn_running_buffer_name(k)}
    smeta.require(set(buffers) == set(ck['frozen_bn']), 'Smoke BN inventory')
    for k, v in buffers.items():
        smeta.require(torch.equal(v, ck['frozen_bn'][k]) and torch.equal(v, ck['model'][k]),
                      'Smoke frozen BN changed')
    state = ck['optimizer']['state']
    smeta.require(len(state) == len(initial)-len(buffers), 'Smoke optimizer inventory')
    for item in state.values():
        smeta.require(int(item['step']) == 8 and all(torch.isfinite(v).all().item()
            for v in item.values() if torch.is_tensor(v)), 'Smoke actual eight finite updates')
    smeta.require(all(g['lr'] == 1e-4 and g['weight_decay'] == 1e-4
                     for g in ck['optimizer']['param_groups']), 'Smoke optimizer config')
    return {'arm': arm, 'checkpoint_sha256': q.patches.file_hash(path), 'optimizer_updates': 8,
            'model_sha256': q.parameter_digest(ck['model']), 'frozen_bn_verified': True,
            'used_to_initialize_production': False}


def worker(review_path):
    review = q.read(review_path); contract.check_review(review, review['source_files'])
    evidence = contract.prior_check(ROOT, review)
    split_path = ROOT/'paired_repair_v2/results/split_ids.json'
    cache = ROOT/'native_smoke_v3/cache'; out = ROOT/contract.NAME/'results'
    split, manifest = q.production_preflight(review, source_root=SOURCE, raw_root='/data/UMD',
        cache=cache, own_root=ROOT, out=out, split_path=split_path, w0=W0)
    # Canonical mount targets are bound by reviewed cache; no hardcoded /runs
    # string comparison is used across symlinked Modal volume mounts.
    if shutil.disk_usage(ROOT).free < 20*1024**3:
        raise OSError('Need20GiB cloud output headroom; do not overwrite prior data')
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    initial = q.load_initial(W0); initial_sha = q.parameter_digest(initial)
    streams = {arm: q.read(ROOT/'native_smoke_v3/results/profile'/(arm+'_streams.json'))
               for arm in q.patches.ARMS}
    smeta.cache_review(manifest, q.read(cache/'CACHE_COMPLETE.json'), review['cache_manifest_sha256'], split)
    smoke_review = q.read(ROOT/'native_smoke_v3/review.json')
    smeta.evidence_review(evidence, manifest, q.read(ROOT/'native_smoke_v3/results/WORKLOAD.json'),
        streams, smoke_review, review_sha=review['required_evidence']['native_smoke_v3/review.json'],
        manifest_sha=review['cache_manifest_sha256'], initial_sha=initial_sha, split=split)
    ck_checks = [smoke_checkpoint_check(ROOT/'native_smoke_v3/results/profile'/(arm+'_smoke_last.pt'),
        initial, streams[arm], split, arm) for arm in q.patches.ARMS]
    q.p.atomic_write_json(out.parent/'SMOKE_CHECKPOINT_REVIEW.json', ck_checks)
    store.verify_sources('/data/UMD', manifest)
    train = store.NativeStore(cache, split['train'], role='train')
    val = store.NativeStore(cache, split['validation'], role='validation')
    train.verify_all(); val.verify_all(); metadata, cutoff = train.training_metadata()
    binding = {'review_sha256': q.patches.file_hash(review_path),
        'source_files_sha256': q.p.json_sha(review['source_files']), 'training_source_sha256': q.TRAINING_SHA,
        'w0_file_sha256': q.p.W0_EXPECTED_SHA256, 'split_file_sha256': review['split_file_sha256'],
        'environment': q.p.numerical_environment()}
    configs = [q.config(arm, split, review['cache_manifest_sha256'], initial, cutoff, binding)
               for arm in q.patches.ARMS]
    q.p.atomic_write_json(out.parent/'PRODUCTION_PREFLIGHT.json', {
        'status': 'passed', 'initialization_sha256': initial_sha, 'smoke_weights_reused': False,
        'test_pixels_loaded': 0, 'wandb': contract.private_wandb(), 'environment': binding['environment']})
    q.execute_two_arms(train, val, metadata, cutoff, initial, out, configs,
                       device='cuda', sink_factory=PrivateSink)
    q.p.atomic_write_json(out/'RAW_RECHECK.json', store.verify_sources('/data/UMD', manifest))
    # Release train/eval mapping and GPU allocator before a second independent
    # code path replays every batch and re-infers every retained probability.
    del train, val, metadata, initial
    torch.cuda.empty_cache()
    result = audit.production_audit(out, cache, '/data/UMD', ROOT, W0, review_path, SOURCE, split_path)
    if result['status'] != 'native_artifacts_passed': raise RuntimeError('Full native audit failed')
    return result['status']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--review', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    q.p.require_pinned_remote_cpu()
    if not torch.cuda.is_available(): raise RuntimeError('Pinned CUDA resource required')
    worker(args.review)
