"""Selective metadata-only native smoke retrieval; no raw arrays or paid calls."""
import json
import argparse
from pathlib import Path
import shutil
import modal

ROOT=Path(__file__).resolve().parent/'run_outputs'
FILES=('review.json','FAILED.json','cache/MANIFEST.json','cache/CACHE_COMPLETE.json',
       'cache/PARTIAL.json','cache/FAILED.json','results/FAILED.json',
       'results/WORKLOAD.json','results/SMOKE_COMPLETE.json','results/profile/TIMING_PARTIAL.json',
       'results/profile/reduced_detail_streams.json','results/profile/native_detail_streams.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',choices=('native_smoke_v1','native_smoke_v2','native_smoke_v3'),default='native_smoke_v3')
    args=parser.parse_args();prefix='/elva_campaign_20261127/'+args.pilot+'/'
    vol=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    entries=vol.listdir(prefix,recursive=True)
    by_path={str(e.path).lstrip('/'):e for e in entries}
    selected=[(relative,by_path[prefix.lstrip('/')+relative]) for relative in FILES
              if prefix.lstrip('/')+relative in by_path]
    requested=sum(e.size for _,e in selected)
    if requested>10*1024**2 or shutil.disk_usage(ROOT).free-requested<5*1024**3:
        raise RuntimeError('Smoke metadata retrieval exceeds local allowance; no raw download')
    dest=ROOT/'remote'/args.pilot;dest.mkdir(parents=True,exist_ok=True)
    actual_bytes=0
    for relative,entry in selected:
        content=b''.join(vol.read_file(prefix+relative));json.loads(content)
        actual_bytes+=len(content)
        if actual_bytes>10*1024**2 or shutil.disk_usage(ROOT).free-len(content)<5*1024**3:
            raise RuntimeError('Actual smoke metadata exceeds protected local allowance')
        # These two files intentionally advance while the cloud job runs. A
        # complete parseable newer JSON snapshot is valid monitoring evidence,
        # not acceptance. Immutable manifests/completion must still match size.
        volatile=Path(relative).name in ('PARTIAL.json','TIMING_PARTIAL.json')
        if len(content)!=entry.size and not volatile:
            raise RuntimeError('Immutable smoke metadata changed during transfer; inspect next snapshot')
        path=dest/relative;path.parent.mkdir(parents=True,exist_ok=True)
        if path.name in ('SMOKE_COMPLETE.json','MANIFEST.json','CACHE_COMPLETE.json','review.json') and path.exists() and path.read_bytes()!=content:
            raise RuntimeError('Completed smoke identity changed; preserve existing evidence')
        tmp=path.with_suffix('.partial');tmp.write_bytes(content);tmp.replace(path)
    ledger=b''.join(vol.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'))
    parsed=json.loads(ledger);tmp=ROOT/'native_smoke_ledger_latest.partial';tmp.write_bytes(ledger)
    tmp.replace(ROOT/'native_smoke_ledger_latest.json')
    summary={'files':len(selected),'bytes':requested,'settled':parsed['estimated_spent_usd'],
             'reserved':parsed['reserved_usd'],'operating_available':parsed['remaining_operating_usd']}
    if (dest/'cache/PARTIAL.json').exists():
        summary['cache_patients_observed']=len(json.loads((dest/'cache/PARTIAL.json').read_text())['patients'])
    if (dest/'results/SMOKE_COMPLETE.json').exists():summary['smoke_status']='complete_pending_review'
    if (dest/'FAILED.json').exists() or (dest/'results/FAILED.json').exists():summary['smoke_status']='failed'
    print(json.dumps(summary))


if __name__=='__main__':main()
