"""Bounded local image retrieval, reusing the reviewed per-image validation path."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127 import sync_native_qualitative as q
from campaigns.elva_20261127.publish_native_detail import fresh_snapshots


def fetch_planned(planned, volume):
    q.require(len(planned['batch'])<=q.MAX_FILES and planned['batch_bytes']<=q.BATCH,'Original batch bounds')
    q.require(shutil.disk_usage(q.OUT).free-planned['batch_bytes']>=q.BUFFER,'Protected space before parallel reads')
    def single(row):
        one={**planned,'batch':[row],'batch_bytes':row['bytes'],
             'remaining_after_batch':planned['remaining_after_batch']}
        return q.fetch_batch(q.OUT,one,volume)
    # At most four small reads; parent reserves/checks the entire bounded batch.
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(single,planned['batch']))


def main():
    app,ledger,inventory=fresh_snapshots(q.OUT)
    import modal
    volume=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    initial=[]
    for arm in q.ARMS:
        for phase in ('final','best'):
            initial.append(q.plan(q.OUT,arm,phase,inventory,shutil.disk_usage(q.OUT).free))
    # Conservative sum counts shared input probes twice. Never exceed1GiB per invocation.
    total=sum(p['missing_bytes'] for p in initial)
    q.require(total<=1024**3 and shutil.disk_usage(q.OUT).free-total>=q.BUFFER,'Whole requested image set bound')
    print(json.dumps({'maximum_bytes':total,'images_no_arrays':True,'cloud_artifacts_retained':True}),flush=True)
    for arm in q.ARMS:
        for phase in ('final','best'):
            for iteration in range(4):
                planned=q.plan(q.OUT,arm,phase,inventory,shutil.disk_usage(q.OUT).free)
                if not planned['missing_images']:break
                fetch_planned(planned,volume)
                print(json.dumps({'arm':arm,'phase':phase,'downloaded':len(planned['batch']),'remaining':planned['remaining_after_batch']}),flush=True)
            final=q.plan(q.OUT,arm,phase,inventory,shutil.disk_usage(q.OUT).free)
            q.require(final['missing_images']==0,'Four bounded batches should cover exact current manifest')
    print(json.dumps({'status':'all_native_qualitative_files_locally_hash_verified','new_paid_jobs':0}),flush=True)


if __name__=='__main__':main()
