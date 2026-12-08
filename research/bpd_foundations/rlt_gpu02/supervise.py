"""Reuse the proven GPU01 watchdog; no Prime branch in this experiment."""
import sys
from research.bpd_foundations.rlt_gpu01 import supervise

if __name__=='__main__':
    if any(x.startswith('--prime-checkout') for x in sys.argv[1:]):
        raise SystemExit('Prime comparison is outside GPU02 registration')
    unlimited_time='--no-deadline' in sys.argv[1:]
    if unlimited_time:
        sys.argv.remove('--no-deadline')
    supervise.MODULE='research.bpd_foundations.rlt_gpu02'
    supervise.main(unlimited_time=unlimited_time)
