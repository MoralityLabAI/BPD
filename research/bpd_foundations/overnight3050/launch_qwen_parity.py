"""Pass an actual inherited VRAMorama lease into the supervised Qwen parity run."""
import argparse,os,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','qwen','qwen-manifest','out','log-dir','watch','vramorama'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True);p.add_argument('--temperature-limit',type=int,default=82)
    a=p.parse_args();lease=os.environ.get('VRAMORAMA_LEASE')
    if not lease:raise ValueError('actual inherited VRAMorama lease required')
    cmd=[sys.executable,'-m','research.bpd_foundations.overnight3050.strict_cuda_supervisor',
         '--temperature-limit',str(a.temperature_limit),'--log-dir',str(a.log_dir),'--watch',str(a.watch),
         '--deadline',str(a.deadline),'--vramorama',str(a.vramorama),'--',sys.executable,'-m',
         'research.bpd_foundations.overnight3050.qwen_parity','--manifest',str(a.manifest),
         '--qwen',str(a.qwen),'--qwen-manifest',str(a.qwen_manifest),'--out',str(a.out),
         '--vramorama',str(a.vramorama),'--lease-id',lease]
    raise SystemExit(subprocess.call(cmd))
if __name__=='__main__':main()
