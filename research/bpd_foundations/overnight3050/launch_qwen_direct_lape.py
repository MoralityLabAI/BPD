"""Launch direct-Qwen lens conditioning under an inherited VRAMorama lease."""
import argparse,os,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','qwen','qwen-manifest','layers-manifest','parity-receipt','out','log-dir','watch','vramorama'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--temperature-limit',type=int,default=82)
    a=p.parse_args();lease=os.environ.get('VRAMORAMA_LEASE')
    if not lease:raise ValueError('actual inherited VRAMorama lease required')
    cmd=[sys.executable,'-m','research.bpd_foundations.overnight3050.strict_cuda_supervisor',
         '--temperature-limit',str(a.temperature_limit),'--log-dir',str(a.log_dir),'--watch',str(a.watch),
         '--deadline',str(a.deadline),'--vramorama',str(a.vramorama),'--',sys.executable,'-m',
         'research.bpd_foundations.overnight3050.collect_qwen_direct_lape','--inputs',str(a.inputs),
         '--qwen',str(a.qwen),'--qwen-manifest',str(a.qwen_manifest),'--layers-manifest',str(a.layers_manifest),
         '--parity-receipt',str(a.parity_receipt),'--out',str(a.out),'--vramorama',str(a.vramorama),'--lease-id',lease]
    raise SystemExit(subprocess.call(cmd))
if __name__=='__main__':main()
