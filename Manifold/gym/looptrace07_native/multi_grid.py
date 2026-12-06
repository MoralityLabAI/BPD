"""Run bounded pulse/persistent single and distributed-support engineering arms."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for support in ('attention','mlp','distributed'):
        for mode in ('pulse','persistent'):
            directory=a.out/f'{support}_{mode}'
            directory.mkdir(exist_ok=True)
            resource=directory/'resource.json'
            command=[sys.executable,'-m','Manifold.gym.looptrace07_native.supervise','--receipt',str(resource),
                     sys.executable,'-m','Manifold.gym.looptrace07_native.fit_multi','--checkpoint',str(a.checkpoint),
                     '--bundle',str(a.bundle),'--out',str(directory),'--support',support,'--mode',mode]
            with (directory/'stdout.log').open('w',encoding='utf-8') as out, (directory/'stderr.log').open('w',encoding='utf-8') as err:
                runner=subprocess.run(command,stdout=out,stderr=err,check=False)
            result={'support':support,'mode':mode,'supervisor_exit':runner.returncode}
            if resource.exists():
                result['resource']=json.loads(resource.read_text(encoding='utf-8'))
            if (directory/'receipt.json').exists():
                result['status']=json.loads((directory/'receipt.json').read_text(encoding='utf-8'))['status']
            else:
                result['status']='MISSING_ARM_RECEIPT'
            rows.append(result)
            (a.out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
            print(f"{len(rows)}/6 {support} {mode}: {result['status']}",flush=True)


if __name__=='__main__':
    main()
