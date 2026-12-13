"""Post hoc zero predictor: no fit, same native development states and horizons."""
import json
import numpy as np
from headroom import world
x=np.stack([world(i,modes=4,length=8,cycles=3)[0] for i in range(26124000,26124032)])
err=(x[:,33:]**2).mean(-1);early=np.arange(64)%8<2
indices=np.array([t for t in range(32,96) if t%8<=5])
print(json.dumps(dict(all=float(err.mean()),early=float(err[:,early].mean()),
  horizon=[float((x[:,indices+j]**2).mean()) for j in (1,2,3)]),sort_keys=True,separators=(',',':')))
