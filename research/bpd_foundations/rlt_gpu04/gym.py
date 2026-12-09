"""RLT-GPU-04 leased driver; based on GPU01 atomic-root and resume driver."""
import argparse, hashlib, json, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
from .experiment import run, SEEDS, SMOKE
from research.bpd_foundations.rlt_gpu01.thermal import cooldown

def confirm_lease(lease):
    from research.bpd_foundations.rlt_gpu01.supervise import confirm_lease as check
    check(lease)

def source_digest():
    base=Path(__file__).resolve().parents[3]
    paths=('research/bpd_foundations/rlt_gpu04/gym.py','research/bpd_foundations/rlt_gpu04/experiment.py','research/bpd_foundations/rlt_gpu04/audit.py','research/bpd_foundations/rlt_gpu04/supervise.py','research/bpd_foundations/rlt_gpu01/supervise.py','research/bpd_foundations/rlt_gpu01/thermal.py','research/bpd_foundations/rlt_gpu01/gym.py','research/bpd_foundations/rlt01/lens.py','research/bpd_foundations/fdn03/causal.py','mechinterp/loopscope02/scripts/trm_sudoku.py')
    h=hashlib.sha256()
    for path in paths: h.update(path.encode()); h.update((base/path).read_bytes())
    return h.hexdigest()

def environment(device):
    return dict(device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),numpy=np.__version__)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',choices=['cpu','cuda'],required=True); p.add_argument('--lease-id'); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-receipt',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--resume-from',type=Path); a=p.parse_args()
    if a.resume_from and (a.smoke or a.device!='cuda'):
        p.error('resume is available only for CUDA development')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); d=torch.device(a.device)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True); torch.backends.cuda.enable_cudnn_sdp(False)
    if d.type=='cuda':
        if not a.lease_id or not torch.cuda.is_available(): p.error('CUDA and externally verified lease ID required')
        confirm_lease(a.lease_id)
        if not a.smoke:
            if not a.smoke_receipt: p.error('CUDA smoke receipt required before development')
            r=json.loads(a.smoke_receipt.read_text())
            assert r['scope']=='engineering smoke' and r['device']=='cuda' and r['gpu']==torch.cuda.get_device_name() and r['torch']==str(torch.__version__) and r['cuda']==torch.version.cuda and r['source_sha256']==source_digest() and r['roots'][0]['seed']==SMOKE and r['roots'][0]['parity']['argmax_equal'], 'invalid smoke receipt'
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True); torch.backends.cuda.enable_cudnn_sdp(False)
        free,total=torch.cuda.mem_get_info(); assert free>=3*2**30,'less than 3 GiB free'; torch.cuda.set_per_process_memory_fraction(min(1.,2*2**30/total)); torch.cuda.reset_peak_memory_stats()
    elif not a.smoke: p.error('CPU limited to engineering smoke; development requires CUDA')
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    if a.resume_from:
        for i, saved in enumerate(sorted(a.resume_from.glob('root-*.json'))):
            record=json.loads(saved.read_text()); root=record['root']; seed=SEEDS[i]
            f=a.resume_from/f'raw-{seed}.npz'
            assert record['source_sha256']==source_digest() and record['environment']==environment(d), 'resume provenance mismatch'
            assert root['seed']==seed and hashlib.sha256(f.read_bytes()).hexdigest()==record['raw_sha256'], saved
            shutil.copyfile(f,a.out/f.name); shutil.copyfile(saved,a.out/saved.name)
            roots.append(root); hashes[f.name]=record['raw_sha256']
        if not 0<len(roots)<len(SEEDS):
            p.error('resume requires a nonempty, incomplete prefix of finished registered roots')
        print(f'Resuming after verifying {len(roots)} archived roots',flush=True)
    carried=len(roots)
    for seed in ((SMOKE,) if a.smoke else SEEDS[carried:]):
        if d.type=='cuda': cooldown()
        try: r,raw=run(seed,d,a.smoke)
        except Exception as e:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        marker=a.out/f'root-{seed}.json'
        temporary=marker.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(root=r,raw_sha256=hashes[f.name],source_sha256=source_digest(),environment=environment(d)),indent=2)+'\n')
        temporary.replace(marker)
        partial=a.out/'partial.tmp'
        partial.write_text(json.dumps(dict(roots=roots,raw_sha256=hashes),indent=2)+'\n')
        partial.replace(a.out/'partial.json')
        print(seed,r['primary'],{k:v['rev2'] for k,v in r['arms'].items()},flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'fresh development',device=str(d),gpu=torch.cuda.get_device_name() if d.type=='cuda' else None,lease_id=a.lease_id,python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,wall_seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated() if d.type=='cuda' else None,peak_reserved=torch.cuda.max_memory_reserved() if d.type=='cuda' else None,source_sha256=source_digest(),carried_roots=carried,raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='BPD-RLT-GPU-04',independent_unit='independently fitted model/symbol root in one unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
