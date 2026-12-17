"""Verify the full replay root records, including all case bits, using committed digests."""
import hashlib,json,sys
from pathlib import Path
p=Path(__file__).parent
want=json.loads((p/'ROOT_DIGESTS.json').read_text())
r=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else 'replay.json').read_text())
assert len(r['roots'])==12
actual={str(z['seed']):hashlib.sha256(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest() for z in r['roots']}
assert actual==want
print('12/12 complete root digests, including 780 accuracy counts and case bits, exact')
