"""Execute each registered LT-07J root under an independent watchdog."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registration',type=Path,default=Path(__file__).with_name('LT07J_REGISTRATION.json'))
    a=p.parse_args()
    reg=json.loads(a.registration.read_text(encoding='utf-8'))
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for seed in reg['seeds']:
        folder=a.out/str(seed); folder.mkdir(exist_ok=True)
        command=[sys.executable,'-m','Manifold.gym.looptrace07_native.supervise','--receipt',str(folder/'resource.json'),
                 sys.executable,'-m','Manifold.gym.looptrace07_native.dev_root','--checkpoint',str(a.checkpoint),
                 '--seed',str(seed),'--out',str(folder),'--registration',str(a.registration)]
        with (folder/'stdout.log').open('w',encoding='utf-8') as out, (folder/'stderr.log').open('w',encoding='utf-8') as err:
            proc=subprocess.run(command,stdout=out,stderr=err,check=False)
        receipt=folder/'receipt.json'
        resource=folder/'resource.json'
        result={'seed':seed,'supervisor_exit':proc.returncode,
                'status':json.loads(receipt.read_text(encoding='utf-8'))['status'] if receipt.exists() else 'MISSING_ROOT_RECEIPT',
                'resource':json.loads(resource.read_text(encoding='utf-8')) if resource.exists() else None}
        manifest.append(result)
        (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        print(f"{len(manifest)}/{len(reg['seeds'])} seed {seed}: {result['status']}",flush=True)


if __name__=='__main__': main()
