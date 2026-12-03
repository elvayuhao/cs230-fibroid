"""Read-only training-cache acquisition and local CPU pairing preflight.

No model, optimizer, paid GPU launch or test image access. Never write shared
input volume. Preserve immutable raw cache files in ignored own output storage.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import modal
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from fibroid.continuation import AnatomySlices, load_labeled_cases, sampling_weights
from fibroid.experiment import atomic_write_json, file_sha256
from fibroid.paired_augmentation import (paired_augment, assert_matched_center,
                                        numerical_environment, MATCHED_KEYS)

OUT=Path(__file__).resolve().parent/'run_outputs/paired_preflight'
SPLIT=OUT.parent/'remote/sampling_v1/slice_uniform/split_ids.json'


def train_ids():
    split=json.loads(SPLIT.read_text())
    ids=split['train']
    if len(ids)!=204 or len(set(sum(split.values(),[])))!=300:
        raise RuntimeError('Unexpected or overlapping patient split')
    return ids


def acquire():
    ids=train_ids();cache=OUT/'train_cache';cache.mkdir(parents=True,exist_ok=True)
    record=OUT/'cache_manifest.json'
    if record.exists():
        manifest=json.loads(record.read_text())
        if [r['patient'] for r in manifest['files']]!=ids:
            raise RuntimeError('Existing manifest patient mismatch')
        for row in manifest['files']:
            if file_sha256(cache/f"{row['patient']}.npz")!=row['sha256']:
                raise RuntimeError('Existing cache changed; preserve and investigate')
        return manifest
    volume=modal.Volume.from_name('umd-fibroid')
    entries={Path(str(e.path)).name:e for e in volume.listdir('/cache256')}
    def download(pid):
        entry=entries[pid+'.npz'];dest=cache/(pid+'.npz')
        if not dest.exists():
            partial=dest.with_suffix('.npz.partial')
            with partial.open('xb') as stream:
                for block in volume.read_file('/cache256/'+pid+'.npz'):stream.write(block)
            if partial.stat().st_size!=entry.size:raise RuntimeError('Incomplete download')
            # Single guarded acquisition session; never replace an existing raw file.
            if dest.exists():raise RuntimeError('Concurrent cache acquisition')
            partial.rename(dest)
        if dest.stat().st_size!=entry.size:raise RuntimeError('Existing cache size mismatch')
        with np.load(dest,allow_pickle=False) as values:
            image,mask=values['image'],values['mask']
            if image.shape!=mask.shape or image.ndim!=3 or image.shape[1:]!=(256,256):
                raise RuntimeError('Unexpected training cache geometry')
            if not np.isfinite(image).all() or not np.isfinite(mask).all():
                raise RuntimeError('Nonfinite training cache')
            if not set(np.unique(mask)).issubset(range(5)):raise RuntimeError('Invalid labels')
            shape=list(image.shape)
        return {'patient':pid,'bytes':dest.stat().st_size,'sha256':file_sha256(dest),'shape':shape}
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(download,ids):
            rows.append(row)
            if len(rows)%20==0:print(json.dumps({'downloaded_training_patients':len(rows)}),flush=True)
    manifest={'status':'complete','source_volume':'umd-fibroid','source_prefix':'/cache256',
        'n_training_patients':len(rows),'validation_pixels_loaded':0,'test_pixels_loaded':0,
        'split_sha256':file_sha256(SPLIT),'files':rows,'total_bytes':sum(r['bytes'] for r in rows)}
    atomic_write_json(record,manifest)
    return manifest


def verify():
    if (OUT/'PAIRED_STREAM_PREFLIGHT.json').exists():
        raise RuntimeError('Preflight record exists; inspect instead of overwriting')
    manifest=acquire();torch.set_num_threads(4)
    cases=load_labeled_cases(OUT/'train_cache',train_ids())
    datasets=[AnatomySlices(cases,c) for c in (1,3,5)]
    weights=sampling_weights(cases,'slice_uniform')
    if len(datasets[0])//16!=291:raise RuntimeError('Unexpected epoch size')
    indices=list(WeightedRandomSampler(weights,291*16,True,generator=torch.Generator().manual_seed(1)))
    loaders=[DataLoader(ds,batch_size=16,sampler=indices,num_workers=0) for ds in datasets]
    start=time.time();hashes=[hashlib.sha256() for _ in datasets]
    center_hashes=[hashlib.sha256() for _ in datasets]
    rows=[]
    for step,batches in enumerate(zip(*loaders)):
        evidence=[]
        for arm,(images,targets) in enumerate(batches):
            _,_,record=paired_augment(images,targets,10000+step)
            evidence.append(record)
            hashes[arm].update(record['full_augmented_input'].encode())
            center_hashes[arm].update(json.dumps({k:record[k] for k in MATCHED_KEYS},sort_keys=True).encode())
        assert_matched_center(evidence[0],evidence[1]);assert_matched_center(evidence[0],evidence[2])
        rows.append({'step':step,'matched_center':True,'records':evidence})
        if (step+1)%25==0:
            progress={'completed_batches':step+1,'total_batches':291,'seconds':time.time()-start}
            atomic_write_json(OUT/'progress.json',progress);print(json.dumps(progress),flush=True)
    if len(rows)!=291 or len({h.hexdigest() for h in center_hashes})!=1:
        raise AssertionError('Incomplete or mismatched epoch preflight')
    result={'status':'local_cpu_pairing_passed','n_training_patients':204,
        'validation_pixels_loaded':0,'test_pixels_loaded':0,'batches':len(rows),
        'sampled_examples':len(indices),'seconds':time.time()-start,
        'numerical_environment':numerical_environment(),
        'cache_manifest_sha256':file_sha256(OUT/'cache_manifest.json'),
        'sampled_indices_sha256':hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
        'channels':[1,3,5],'matched_center_sha256':[h.hexdigest() for h in center_hashes],
        'full_input_sha256':[h.hexdigest() for h in hashes],
        'limitation':'Local CPU preflight only, not remote/GPU training acceptance or repair of prior results.',
        'rows':rows}
    atomic_write_json(OUT/'PAIRED_STREAM_PREFLIGHT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download-only',action='store_true')
    args=parser.parse_args()
    if args.download_only:
        result=acquire();print(json.dumps({k:v for k,v in result.items() if k!='files'}))
    else:verify()
