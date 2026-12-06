"""Plot frozen response-map descriptors for the paired native entrants."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('frozen',type=Path);p.add_argument('out',type=Path);a=p.parse_args();fit=json.loads((a.frozen/'fit.json').read_text())
    if not fit['complete']:raise ValueError('cannot plot incomplete freeze')
    pairs={}
    for arm in ('joint_bpd__learned','joint_random_source__learned'):
        with np.load(a.frozen/'maps'/(arm+'.npz'),allow_pickle=False) as z:pairs[arm]={k:z[k] for k in z.files}
    fig,axes=plt.subplots(2,2,figsize=(14,6),constrained_layout=True);scale=max(float(np.max(np.abs(v['C']))) for v in pairs.values())
    for j,(arm,sp) in enumerate(pairs.items()):
        for t in range(2):
            ax=axes[t,j];im=ax.imshow(sp['C'][t],aspect='auto',cmap='coolwarm',vmin=-scale,vmax=scale);ax.axvline(len(fit['monitor_ids'])-.5,color='black',lw=1);ax.set_title(f'{arm}, visit {[29,41][t]}');ax.set_ylabel('Map coordinate');ax.set_xlabel('Native-effect monitors | semantic labels')
    fig.colorbar(im,ax=axes,shrink=.85,label='Frozen descriptor coefficient');fig.suptitle('Native response-map descriptors, shared SAE and semantic supervision');fig.savefig(a.out,dpi=160)
    x=pairs['joint_bpd__learned']['Q'];y=pairs['joint_random_source__learned']['Q'];cos=[np.linalg.svd(x[t].T@y[t],compute_uv=False).tolist() for t in range(2)];a.out.with_suffix('.json').write_text(json.dumps({'visits':[29,41],'basis_principal_cosines':cos,'monitor_ids':fit['monitor_ids'],'label_ids':fit['label_ids']},indent=2)+'\n')
if __name__=='__main__':main()
