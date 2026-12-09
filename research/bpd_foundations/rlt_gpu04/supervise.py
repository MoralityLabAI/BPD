"""GPU04 uses the existing live RTX 5080 watchdog and bounded deadline."""
import sys
from research.bpd_foundations.rlt_gpu01 import supervise

if __name__ == "__main__":
    if any(x.startswith("--prime-checkout") or x=="--no-deadline" for x in sys.argv[1:]):
        raise SystemExit("outside registered GPU04 protocol")
    supervise.MODULE="research.bpd_foundations.rlt_gpu04"
    supervise.main()
