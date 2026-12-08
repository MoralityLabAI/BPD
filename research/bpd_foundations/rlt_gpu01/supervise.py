"""Windows lease watchdog for the registered Dory CUDA run."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


MODULE = 'research.bpd_foundations.rlt_gpu01'
GIB = 2**30


def confirm_lease(lease):
    ledger = json.loads(subprocess.check_output(['vramorama', 'leases', '--json'], text=True, timeout=10))
    entries = ledger['leases']
    if not any(entry['id'] == lease and entry['state'] == 'admitted' and entry['vram_mib'] >= 3072
               for entry in entries):
        raise RuntimeError('the inherited 3 GiB lease is absent from the live VRAMorama ledger')


def monitor(root, process, stop_at):
    now = time.monotonic()
    if now >= stop_at:
        raise RuntimeError('GPU session deadline reached')
    gpu = subprocess.run(
        ['nvidia-smi', '-i', '0', '--query-gpu=name,driver_version,temperature.gpu,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=min(3, stop_at - now),
    ).stdout.strip()
    name, driver, temp, free_mib, utilization = [value.strip() for value in gpu.split(',')]
    ram = psutil.virtual_memory().available
    descendants = process.children(recursive=True)
    working = 0
    for member in [process, *descendants]:
        try:
            working += member.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    size = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    with (root / 'telemetry.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(dict(epoch=time.time(), gpu=name, driver=driver, celsius=int(temp),
                                  free_vram_mib=int(free_mib), utilization_pct=int(utilization),
                                  host_free_bytes=ram, working_bytes=working, output_bytes=size)) + '\n')
    if 'RTX 5080' not in name or int(temp) >= 82 or int(free_mib) < 512:
        raise RuntimeError(f'GPU admission or live telemetry failed: {gpu}')
    if ram < 2 * GIB + max(0, 4 * GIB - working) or working > 4 * GIB or size > 2 * GIB:
        raise RuntimeError(f'RAM or output limit: free={ram} working={working} output={size}')


def main(*, unlimited_time=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--deadline-epoch', type=float, required=not unlimited_time)
    parser.add_argument('--prime-checkout', type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    lease = os.environ.get('VRAMORAMA_LEASE')
    if not lease:
        parser.error('launch using vramorama run --vram 3G')
    confirm_lease(lease)
    stop_at = float('inf') if unlimited_time else time.monotonic() + min(2700, args.deadline_epoch - time.time())
    args.output.mkdir(parents=True, exist_ok=False)
    me = psutil.Process()
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUTF8='1', DORY_RLT_COOL_TO_C='71')
    deadline = 'unlimited' if unlimited_time else args.deadline_epoch
    print(f'VRAMORAMA_LEASE={lease}; deadline_epoch={deadline}', flush=True)

    def stage(name, module, *arguments):
        print(f'{name} started', flush=True)
        monitor(args.output, me, stop_at)
        started = time.monotonic()
        with subprocess.Popen([sys.executable, '-B', '-u', '-m', module, *map(str, arguments)]) as child:
            try:
                while True:
                    remaining = stop_at - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeError('GPU session deadline reached')
                    try:
                        code = child.wait(timeout=min(3, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        monitor(args.output, me, stop_at)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        duration = time.monotonic() - started
        print(f'{name} exit={code} elapsed_seconds={duration:.3f}', flush=True)
        if code:
            raise SystemExit(code)
        return duration

    def gym(name, *arguments):
        return stage(name, f'{MODULE}.gym', '--device', 'cuda', '--lease-id', lease,
                     '--out', args.output / name, *arguments)

    def audit(name):
        stage(f'{name} independent audit', f'{MODULE}.audit', args.output / name)

    if args.prime_checkout is not None:
        prime = f'{MODULE}.prime_comparison'
        shared = ('--checkout', args.prime_checkout)
        smoke_dir = args.output / 'prime-smoke'
        development_dir = args.output / 'prime-development'
        stage('Prime CUDA smoke', prime, *shared, '--mode', 'smoke', '--out', smoke_dir)
        stage('Prime smoke independent audit', f'{MODULE}.summarize', 'prime', smoke_dir,
              '--out', smoke_dir / 'audit.json')
        stage('Prime development', prime, *shared, '--mode', 'development',
              '--smoke-receipt', smoke_dir / 'receipt.json', '--out', development_dir)
        stage('Prime development independent audit', f'{MODULE}.summarize', 'prime', development_dir,
              '--out', development_dir / 'audit.json')
        return

    gym('cuda-smoke', '--smoke')
    audit('cuda-smoke')
    smoke = args.output / 'cuda-smoke' / 'receipt.json'
    resume = ('--resume-from', args.resume_from) if args.resume_from is not None else ()
    duration = gym('development', '--smoke-receipt', smoke, *resume)
    audit('development')
    estimate = duration * (2 if resume else 1)
    if stop_at - time.monotonic() >= estimate * 1.2 + 60:
        gym('replay', '--smoke-receipt', smoke)
        audit('replay')
    else:
        print('Development replay skipped because remaining time is below measured duration plus margin.', flush=True)


if __name__ == '__main__':
    main()
