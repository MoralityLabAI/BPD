"""Audit compact all-root outcomes against regenerated full receipt."""
import base64,json,zlib
from pathlib import Path
import numpy as np
GROUPS=['jepa','recon','linear','random','privileged','gauge_euclidean']
ARMS=['ttt','soft','nearest','shuffle0','shuffle1']
raw=json.loads(Path('receipt.json').read_text())
a=np.frombuffer(zlib.decompress(base64.b64decode(Path('roots.b64').read_text())),dtype='<i2').reshape(64,76)/10000
rows=[]
for i in range(64):
    row=[]
    for g in GROUPS:
        for arm in ARMS:row.extend(raw['rows'][g][arm][i][j] for j in (0,2))
        row.extend(raw['rows'][g]['ttt'][i][j] for j in (1,3))
    row.extend(raw['rows']['jepa']['zero'][i]);rows.append(row)
    for g in GROUPS:
        for arm in ARMS:
            v=np.array(raw['rows'][g][arm][i]); t=np.array(raw['rows'][g]['ttt'][i]);
            np.testing.assert_allclose(v[[1,3]],t[[1,3]]+(v[[0,2]]-t[[0,2]])/6,atol=1e-14,rtol=0)
        assert raw['rows'][g]['zero'][i]==raw['rows']['jepa']['zero'][i]
assert raw['rows']['gauge_metric']==raw['rows']['jepa']
assert np.max(np.abs(a-np.array(rows)))<=.00005000001
assert json.loads(Path('pilot.json').read_text())==raw['pilot']
print('compact all-root, reconstruction, gauge, zero and exact pilot checks passed')
