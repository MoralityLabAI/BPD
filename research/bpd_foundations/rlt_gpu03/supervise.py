"""Inherit the leased GPU01 supervisor; no optimizer extensions."""
import sys
from research.bpd_foundations.rlt_gpu01 import supervise

if __name__=='__main__':
    if any(x.startswith('--prime-checkout') or x=='--no-deadline' for x in sys.argv[1:]):
        raise SystemExit('Outside GPU03 registration; record explicit prospective amendment first')
    supervise.MODULE='research.bpd_foundations.rlt_gpu03'
    supervise.main()
