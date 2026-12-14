"""Verify rounded all-root archive against full regenerated receipts."""
import base64,json,zlib
from pathlib import Path
import numpy as np
r=json.loads(Path('receipt.json').read_text());m=json.loads(Path('memory.json').read_text())
fields=[]
for group in ('nominal','shift'):
    for arm in sorted(r['rows'][group]):fields.append(np.array(r['rows'][group][arm]))
for group in ('canonical','naive'):
    for arm in sorted(m['rows'][group]):fields.append(np.array(m['rows'][group][arm]))
v=np.concatenate(fields,axis=1)
q=np.frombuffer(zlib.decompress(base64.b64decode(Path('roots.b64').read_text())),dtype='<i2').reshape(64,86)
assert np.array_equal(q,np.rint(v*10000).astype('<i2'))
assert json.loads(Path('pilot.json').read_text())==r['pilot']
for arm in m['rows']['canonical']:np.testing.assert_allclose(m['rows']['canonical'][arm],m['rows']['transport'][arm],atol=1e-8,rtol=0)
print('PASS: 5504 quantized root metrics, exact pilot, transported summaries')
