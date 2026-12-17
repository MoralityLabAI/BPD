"""Compare all 7,040 quantized root scores with a regenerated full receipt."""
import base64, json, lzma
from pathlib import Path
import numpy as np
order=['global','oracle_mode','rls','pooled_gate','frozen_bank','always','observed','info','posterior','shuffle0','shuffle1']
r=json.loads(Path('receipt.json').read_text())
a=np.rint(np.stack([[r['rows'][g][k] for k in order] for g in ('nominal','shift')])*1e4).astype('<i2')
d=np.frombuffer(lzma.decompress(base64.b64decode(Path('roots_delta.b64').read_text())),dtype='<i2').reshape(2,11,64,5)
assert np.array_equal(a,np.cumsum(d,axis=1))
assert json.loads(Path('pilot.json').read_text())==r['pilot']
print('PASS: 7040 compact root scores and exact pilot')
