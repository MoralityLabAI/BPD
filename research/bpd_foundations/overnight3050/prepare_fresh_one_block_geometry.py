"""Bind audited fresh one-block gradients to frozen fit and Theta directions."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ARMS={'translated':'theta-family-translated','direct':'theta-family-direct-cpu',
      'shuffled_correspondence':'theta-family-shuffled-correspondence-cpu','shuffled_key':'theta-family-shuffled-key-cpu'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    fresh=a.base/'paired-one-block-dev';rec=json.loads((fresh/'export.json').read_text(encoding='utf8'))
    audit=json.loads((fresh/'audit.json').read_text(encoding='utf8'));old=json.loads((a.original/'export.json').read_text(encoding='utf8'))
    if rec['smoke'] or rec['teacher_layers']!=1 or not audit['passed'] or audit['n_roots']!=12 or sha(fresh/'export.json')!=audit['export_sha256'] or sha(fresh/'gradients.npz')!=rec['gradients_sha256'] or sha(fresh/'gradients.npz')!=audit['gradients_sha256']:raise ValueError('fresh one-block audit lineage mismatch')
    if sha(a.original/'gradients.npz')!=old['gradients_sha256'] or sha(a.original/'base.pt')!=old['base_sha256'] or rec['base_sha256']!=old['base_sha256']:raise ValueError('original frozen export mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].copy();fit_roots=z['fit_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:dev=z['dev_gradients'].copy();dev_roots=z['dev_roots'].copy()
    if fit.shape!=(192,532) or dev.shape!=(192,532) or len(set(dev_roots))!=12 or set(fit_roots)&set(dev_roots):raise ValueError('gradient roster mismatch')
    a.out.mkdir(parents=True,exist_ok=False);summary={}
    for arm,source in ARMS.items():
        root=a.base/source;probe=json.loads((root/'probe.json').read_text(encoding='utf8'))
        if not probe['engineering_pass'] or sha(root/'jacobian_raw.npz')!=probe['jacobian_sha256'] or probe['base_sha256']!=rec['base_sha256']:raise ValueError('source probe mismatch')
        with np.load(root/'jacobian_raw.npz',allow_pickle=False) as z:jac=z['jacobian'].copy()
        with np.load(root/'geometry_input.npz',allow_pickle=False) as z:
            if not np.array_equal(z['jacobian'],jac) or not np.array_equal(z['fit_gradients'],fit) or not np.array_equal(z['fit_roots'],fit_roots):raise ValueError('frozen fit/Jacobian mismatch')
        folder=a.out/arm;folder.mkdir();path=folder/'geometry_input.npz'
        np.savez(path,jacobian=jac,fit_gradients=fit,fit_roots=fit_roots,dev_gradients=dev,dev_roots=dev_roots)
        summary[arm]={'input_sha256':sha(path),'source_jacobian_sha256':probe['jacobian_sha256'],
                      'source_probe_sha256':sha(root/'probe.json'),'source_lape_sha256':probe['lape_sha256'],'source_device':probe['device']}
    (a.out/'binding.json').write_text(json.dumps({'scope':'fixed original fit/Jacobians versus fresh one-block gradients only',
        'original_gradients_sha256':old['gradients_sha256'],'fresh_gradients_sha256':rec['gradients_sha256'],
        'fresh_audit_sha256':sha(fresh/'audit.json'),'arms':summary,'source_sha256':sha(Path(__file__))},indent=2)+'\n',encoding='utf8')
    print(json.dumps({'arms':list(summary),'fit_roots':len(set(fit_roots)),'fresh_dev_roots':len(set(dev_roots))}))
if __name__=='__main__':main()
