"""Read-only CPU stream replay inside the EXISTING campaign container.

No model, optimizer, GPU allocation, volume write or test-pixel loading.
Print evidence; host caller preserves stdout in ignored run_outputs.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from fibroid.continuation import (AnatomySlices, augment_seeded,
    load_labeled_cases, sampling_weights)
from fibroid.train_rsc5 import digest_tensor_batch


def main():
    started=time.time()
    root=Path('/runs/elva_campaign_20261127')
    split=json.loads((root/'sampling_v1/slice_uniform/split_ids.json').read_text())
    assert not set(split['train']) & set(split['validation']+split['test_not_loaded'])
    torch.set_num_threads(1)  # Keep diagnostic resource use small; record explicitly.
    cases=load_labeled_cases('/data/cache256',split['train'])
    dataset=AnatomySlices(cases,1)
    weights=sampling_weights(cases,'slice_uniform')
    sampler=WeightedRandomSampler(weights,291*16,True,generator=torch.Generator().manual_seed(1))
    indices=list(sampler)
    loader=DataLoader(dataset,batch_size=16,sampler=indices,num_workers=0)
    raw=hashlib.sha256();aug=hashlib.sha256();target=hashlib.sha256()
    for step,(images,targets) in enumerate(loader):
        raw.update(digest_tensor_batch(images,targets).encode())
        images,targets=augment_seeded(images,targets,10000+step)
        aug.update(digest_tensor_batch(images,targets).encode())
        target.update(targets.contiguous().numpy().tobytes())
    observed={}
    for name,path in [('control','sampling_v1/slice_uniform'),('anatomy','anatomy_context_v1/anatomy')]:
        history=json.loads((root/path/'history.json').read_text())
        observed[name]=history[0]['stream_digest']
    print(json.dumps({'diagnostic':'epoch1_cpu_replay','seconds':time.time()-started,
        'torch':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),
        'capability_override':os.environ.get('ATEN_CPU_CAPABILITY'),'threads':torch.get_num_threads(),
        'n_training_patients':len(cases),'test_pixels_loaded':0,'steps':len(loader),
        'indices_sha256':hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
        'raw_stream_sha256':raw.hexdigest(),'augmented_stream_sha256':aug.hexdigest(),
        'augmented_targets_sha256':target.hexdigest(),'recorded_epoch1':observed,
        'matches':{k:aug.hexdigest()==v for k,v in observed.items()}}),flush=True)


if __name__=='__main__':main()
