"""Run the requested coordinate/rank grid as independent bounded engineering arms."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rank in (1, 2, 4, 8):
        for coordinates in (1, 2, 4, 8, 13, 32, 64):
            directory = a.out/f'k{coordinates}_r{rank}'
            directory.mkdir(exist_ok=True)
            resource = directory/'resource.json'
            command = [sys.executable, '-m', 'Manifold.gym.looptrace07_native.supervise', '--receipt', str(resource),
                       sys.executable, '-m', 'Manifold.gym.looptrace07_native.fit_sudoku',
                       '--checkpoint', str(a.checkpoint), '--bundle', str(a.bundle), '--out', str(directory),
                       '--coordinates', str(coordinates), '--rank', str(rank)]
            with (directory/'stdout.log').open('w', encoding='utf-8') as out, (directory/'stderr.log').open('w', encoding='utf-8') as err:
                runner = subprocess.run(command, stdout=out, stderr=err, check=False)
            record = {'coordinates':coordinates, 'svd_rank':rank, 'supervisor_exit':runner.returncode}
            if resource.exists():
                record['resource'] = json.loads(resource.read_text(encoding='utf-8'))
            if (directory/'receipt.json').exists():
                receipt = json.loads((directory/'receipt.json').read_text(encoding='utf-8'))
                record['status'] = receipt['status']
            else:
                record['status'] = 'MISSING_ARM_RECEIPT'
            manifest.append(record)
            (a.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
            print(f"{len(manifest)}/28 k={coordinates} rank={rank}: {record['status']}", flush=True)


if __name__ == '__main__':
    main()
