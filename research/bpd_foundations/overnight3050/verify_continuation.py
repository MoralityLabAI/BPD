"""Verify persisted continuation artifacts and their internal input locks."""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]);export=root/'cpu_export';baseline=root/'gradient_baseline'
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def sha_file(p):return sha_bytes(p.read_bytes())
report=json.loads((baseline/'report.json').read_text())
assert report['input_sha256']==sha_file(export/'gradients.npz')
assert len(report['root_rows'])==12 and report['rank']==16
assert json.loads((baseline/'independent-audit.json').read_text())['status']=='PASS'
with np.load(baseline/'basis.npz',allow_pickle=False) as z:
    assert z['pca'].shape==(532,16) and np.isfinite(z['pca']).all()
with zipfile.ZipFile(root/'synthetic_theta_inputs.zip') as z:
    lape=z.read('synthetic-lape.pt');manifest=z.read('metadata-manifest.json')
    marker=z.read('synthetic-metadata/marker.txt')
    assert json.loads(manifest)['files'][0]['sha256']==sha_bytes(marker)
    for device in ('cpu','cuda'):
        p=root/('synthetic_theta_'+device);rec=json.loads((p/'probe.json').read_text())
        assert rec['lape_sha256']==sha_bytes(lape)
        assert rec['checkpoint_manifest_sha256']==sha_bytes(manifest)
        assert rec['jacobian_sha256']==sha_file(p/'jacobian_raw.npz')
        assert json.loads((p/'independent-audit.json').read_text())['status']=='PASS'
        if device=='cuda':
            assert rec['cpu_cuda_parity']['passed']
            assert rec['cpu_cuda_parity']['raw_sha256']==sha_file(p/'parity_raw.npz')
result={'status':'PASS','scope':'persisted baseline and synthetic-only artifacts; no pretrained checkpoint',
        'baseline_input_sha256':report['input_sha256'],'synthetic_inputs_sha256':sha_file(root/'synthetic_theta_inputs.zip')}
(root/'continuation-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
