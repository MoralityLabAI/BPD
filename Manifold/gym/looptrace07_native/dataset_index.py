"""Build a hash-checked index of LT-07 native engineering artifacts."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--grid',type=Path,required=True)
    p.add_argument('--multi',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    records=[]
    for family,root in (('coordinate_rank',a.grid),('support_mode',a.multi)):
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        for item in manifest:
            name=(f"k{item['coordinates']}_r{item['svd_rank']}" if family=='coordinate_rank'
                  else f"{item['support']}_{item['mode']}")
            folder=root/name
            row={'family':family,'name':name,'status':item['status'],
                 'resource':item.get('resource'),'receipt_path':(folder/'receipt.json').as_posix()}
            if (folder/'receipt.json').exists():
                receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
                row['receipt_sha256']=sha(folder/'receipt.json')
                row['checkpoint_sha256']=receipt.get('checkpoint_sha256')
                row['fixture_sha256']=receipt.get('fixture_sha256')
                if (folder/'adapter.npz').exists():
                    row['adapter_path']=(folder/'adapter.npz').as_posix()
                    row['adapter_sha256']=sha(folder/'adapter.npz')
                    if row['adapter_sha256']!=receipt.get('adapter_sha256'):
                        raise ValueError('adapter digest mismatch: '+name)
            records.append(row)
    result={'schema':'lt07/native-engineering-index/v1',
            'scope':'single-checkpoint, exposed-data engineering; no confirmation',
            'limitations':['not a DataGoblin-format export','no full clean/edited trajectories',
                           'no independent verifier cohort or causal repair outcomes'],
            'records':records}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'records':len(records),'adapter_hashes_verified':sum('adapter_sha256' in z for z in records)}))


if __name__=='__main__':
    main()
