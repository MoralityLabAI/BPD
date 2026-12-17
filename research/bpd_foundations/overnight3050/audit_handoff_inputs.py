"""Recheck immutable checkpoint inventories and frozen architecture lineage."""
import argparse,hashlib,json,platform,subprocess
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from research.bpd_foundations.theta01.probe import verify_checkpoint
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    specs=[('qwen',a.base/'inputs/qwen',a.base/'receipts/qwen/checkpoint-manifest.json'),
           ('theta',a.base/'inputs/theta',a.base/'receipts/theta/checkpoint-manifest.json'),
           ('theta-store',a.base/'inputs/theta/preprocessing',a.base/'receipts/theta/store-manifest.json')]
    hashes={name:verify_checkpoint(root,manifest) for name,root,manifest in specs}
    metadata=a.base/'family-frozen/layers.json';provenance=a.base/'family-frozen/family-provenance.json'
    families=verify_family_provenance(metadata,provenance)
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out={'passed':True,'checkpoint_manifest_hashes':hashes,'metadata_sha256':sha(metadata),
         'family_provenance_sha256':sha(provenance),'family_count':len(families),'local_head_before_final_commit':head,
         'python':platform.python_version(),'scope':'exact local input inventories and family evidence; no model loaded'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
