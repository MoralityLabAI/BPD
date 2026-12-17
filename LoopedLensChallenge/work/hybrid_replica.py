"""Repeat the frozen capture at the same request size as the original 32/72 coda."""
import hashlib
from pathlib import Path
import runpy


work = Path(__file__).resolve().parent
original = work / "hybrid_capture.py"
expected = "ba7bb65ad9acf22981f549132a97dda5ed295afad3238d103b1bf921a269b11f"
assert hashlib.sha256(original.read_bytes()).hexdigest() == expected
source = original.read_text(encoding="utf-8")
changes = {
    '"work/bpd-hybrid"': '"work/bpd-hybrid-replicate"',
    '"outputs/bpd-hybrid/capture.json"': '"outputs/bpd-hybrid/replicate/capture.json"',
    "range(0,len(items),24)": "range(0,len(items),72)",
    "items[start:start+24]": "items[start:start+72]",
    "==(24,3,2304)": "==(72,3,2304)",
    "==(24,3,200058)": "==(72,3,200058)",
    "==(24,10,10)": "==(72,10,10)",
    "{start+24}/72": "{start+72}/72",
}
for old, new in changes.items():
    assert source.count(old) == 1, old
    source = source.replace(old,new)
directory = work/"bpd-hybrid-replicate"
directory.mkdir(exist_ok=True)
(work.parent/"outputs/bpd-hybrid/replicate").mkdir(exist_ok=True)
program = directory/"program.py"
program.write_bytes(source.encode("utf-8"))
runpy.run_path(str(program),run_name="__main__")
