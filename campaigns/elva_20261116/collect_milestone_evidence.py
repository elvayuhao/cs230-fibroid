"""Read-only W&B snapshot and unsmoothed scientific plots for milestone v1."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wandb

ROOT = Path(__file__).resolve().parent / 'run_outputs' / 'milestone_v1'
ROOT.mkdir(exist_ok=True)
if (ROOT / 'wandb_snapshot.json').exists():
    records=json.loads((ROOT/'wandb_snapshot.json').read_text())['runs']
else:
    api = wandb.Api(overrides={'base_url': 'https://api.forge.coreweave.com'}, timeout=60)
    records = []
    for run in api.runs('elvayu-stanford-university/umd-fibroid'):
        rows = list(run.scan_history(page_size=1000))
        records.append({'id': run.id, 'name': run.name, 'state': run.state,
                        'created_at': run.created_at, 'config': dict(run.config),
                        'summary': run.summary._json_dict, 'history': rows})
        print(run.id, run.state, len(rows), flush=True)
    (ROOT / 'wandb_snapshot.json').write_text(json.dumps({'retrieved_utc':datetime.now(timezone.utc).isoformat(),'runs':records},indent=2,allow_nan=False))
hist = [r for r in records if re.fullmatch(r'(standard|dropout|dropblock)_s[135]_fold0',r['name'])]
assert len(hist)==9
fig, axs = plt.subplots(3,2,figsize=(11,11),constrained_layout=True)
colors={1:'#007c83',3:'#b25000',5:'#7049a2'}
for i, variant in enumerate(['standard','dropout','dropblock']):
    for r in hist:
        if not r['name'].startswith(variant+'_'): continue
        s=int(r['name'].split('_s')[1][0]); label=f'{s} input slice(s)'+(' [incomplete]' if r['state']!='finished' else '')
        for j,key in enumerate(['train/loss','val/dice']):
            points=[(p.get('epoch',p.get('_step')),p[key]) for p in r['history'] if isinstance(p.get(key),(float,int))]
            axs[i,j].plot(*zip(*points),color=colors[s],label=label,linestyle='--' if r['state']!='finished' else '-')
        axs[i,0].set_title(f'{variant}: training loss');axs[i,1].set_title(f'{variant}: validation Dice')
    for ax in axs[i]: ax.set_xlabel('Epoch (logged)');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Own historical runs: unsmoothed W&B histories\nDifferent stopping epochs; not a matched continuation study',fontsize=14)
fig.savefig(ROOT/'historical_curves.png',dpi=170);plt.close(fig)
for label,ids in [('pilot',['40vxu4f2','tbiqu9kt','32vbm2nf']),('stage2',['koxi39er','qgwznhye','9iroo2eh'])]:
    rr=[r for rid in ids for r in records if r['id']==rid]
    common=set.intersection(*[{k for p in r['history'] for k,v in p.items() if isinstance(v,(float,int)) and not k.startswith('_')} for r in rr])
    keys=sorted(k for k in common if any(x in k.lower() for x in ['dice','loss','recall','false','fp_','foreground']) and not 'time' in k)
    (ROOT/f'{label}_metric_keys.json').write_text(json.dumps(keys,indent=2))
    for start in range(0,len(keys),6):
        ks=keys[start:start+6];fig,axs=plt.subplots((len(ks)+1)//2,2,figsize=(11,3.1*((len(ks)+1)//2)),constrained_layout=True,squeeze=False)
        for ax,key in zip(axs.ravel(),ks):
            for r in rr:
                pts=[(p.get('epoch',p.get('_step')),p[key]) for p in r['history'] if isinstance(p.get(key),(float,int))]
                if pts: ax.plot(*zip(*pts),label=r['id'],linewidth=1.3,marker='o' if len(pts)==1 else None)
            ax.set_title(key);ax.set_xlabel('Epoch / logged step');ax.grid(alpha=.2);ax.legend(fontsize=6)
        for ax in axs.ravel()[len(ks):]:ax.axis('off')
        fig.suptitle(f'{label}: complete shared metric histories (unsmoothed)',fontsize=13)
        fig.savefig(ROOT/f'{label}_all_metrics_{start//6+1}.png',dpi=160);plt.close(fig)
print('Saved',ROOT, 'runs',len(records),flush=True)
