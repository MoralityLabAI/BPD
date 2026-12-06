"""Plot admitted native finite-response panels, preserving root identities."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    reports=json.loads((a.run/'panel-ledger.json').read_text());cases={x['case_id']:x for x in json.loads((a.run/'case_plan.json').read_text())}
    rows=[]
    for r in reports:
        if not r['eligible']:continue
        with np.load(a.run/'raw'/r['raw_file'],allow_pickle=False) as z:
            for arm in ('component','random'):
                v=np.stack([np.linalg.norm(z[f'{arm}_{sign}__response'],axis=-1) for sign in ('plus','minus')]).mean(0)
                rows.append({'case_id':r['case_id'],'family':cases[r['case_id']]['family'],'arm':arm,'visit29':float(v[0]),'visit41':float(v[1])})
    if not rows:raise ValueError('no eligible panels')
    ids=[r['case_id'] for r in reports if r['eligible']];idx=np.arange(len(ids));fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,visit in zip(axes,(29,41)):
        for j,arm in enumerate(('component','random')):
            data={r['case_id']:r[f'visit{visit}'] for r in rows if r['arm']==arm};ax.bar(idx+(j-.5)*.36,[data[i] for i in ids],width=.36,label=arm)
        ax.set_title(f'Residual read visit {visit}');ax.set_xticks(idx,[i.rsplit('-',1)[-1] for i in ids]);ax.set_xlabel('Discovery root');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean signed-arm response L2');axes[1].legend();fig.suptitle('Native BPD and equal-dose random-source responses (development only)');fig.tight_layout();fig.savefig(a.out,dpi=160);a.out.with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
