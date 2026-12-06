"""Export five-coordinate accessibility chart with explicit admission marks."""
import argparse,gzip,json
from itertools import combinations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def read(p):return json.loads(gzip.decompress(p.read_bytes()))


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    chart=read(a.run/'charts.json.gz')
    if chart['dimension']!=5:raise ValueError('five-coordinate chart unavailable')
    plans={p.name[:-8]:read(p) for p in (a.run/'plans').glob('*.json.gz')}
    for row in chart['labels']:
        rec=plans[row['root']]
        row['admitted']=next(x['admitted'] for x in rec['rows'] if x['relative_dose']==row['relative_dose'])
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'accessibility-chart.json.gz').write_bytes(gzip.compress((json.dumps(chart,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
    coords=np.asarray(chart['coordinates']);fig,axes=plt.subplots(2,5,figsize=(17,7),constrained_layout=True)
    colors={.02:'#1876a3',.05:'#e17527',.1:'#a53a61'}
    for ax,(i,j) in zip(axes.flat,combinations(range(5),2)):
        for k,row in enumerate(chart['labels']):
            ax.scatter(coords[k,i],coords[k,j],marker='o' if row['kind']=='symmetric' else '^',
                       facecolors=colors[row['relative_dose']] if row['admitted'] else 'none',
                       edgecolors=colors[row['relative_dose']],s=34,linewidths=1)
        ax.axhline(0,color='#dddddd',lw=.5);ax.axvline(0,color='#dddddd',lw=.5)
        ax.set_xlabel('coordinate '+str(i+1));ax.set_ylabel('coordinate '+str(j+1));ax.grid(alpha=.15)
    fig.suptitle('GG-BPD-08C: five-coordinate BF16 accessibility slices\n'
                 f"Circle: component · triangle: sham · filled: admitted · energy shown: {100*chart['energy_fraction']:.1f}%")
    fig.legend(handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=colors[d],
                               markeredgecolor=colors[d],label=f'{int(100*d)}% dose') for d in (.02,.05,.10)],
               loc='lower center',ncol=3,frameon=False)
    fig.savefig(a.out/'accessibility-chart.png',dpi=160);plt.close(fig)
    print(json.dumps({'dimension':chart['dimension'],'rank':chart['rank'],'energy_fraction':chart['energy_fraction'],
                      'rows':len(chart['labels']),'admitted':sum(x['admitted'] for x in chart['labels'])}))


if __name__=='__main__':main()
