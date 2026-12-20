"""Exploratory diagnostics after the frozen evaluation. Never change the rule."""
import numpy as np

from estimate import load_margins
from protocol import HERE,FITS,read,emit,sha256_file,pins,frozen
from windows_bpd import EDGES,infer,evaluate


def diagnostic():
    scores = read("scores")
    assert scores["frozen"]==frozen()
    r = np.array([a["route"] for a in read("tx")["adapters"][1:]])
    h = load_margins()
    # The ideal pair accepts equal sender/receiver discrepancy bits.
    rs = r.reshape(FITS,8,8,2)
    i,j = np.array(EDGES).T
    parity = np.bitwise_xor(rs[:,:,i,:,None],rs[:,:,j,None,:]).reshape(FITS,8,28,4)
    ideal = parity[...,None]==np.array([0,1,1,0])
    d = h>0
    # Hold family, cue, position, event and response table fixed. At successive
    # steps cycle to a different fit, taking the actual corresponding sign too.
    file = HERE/"observations.npz"
    assert sha256_file(file)==scores["observations"]
    col = np.arange(64)
    index = (np.arange(FITS)[:,None]+(col%8))%FITS
    with np.load(file,allow_pickle=False) as f:
        swapped = infer(f["a"][index,col],f["b"],scores["seed"]^8784)
    arms = evaluate(swapped,r[index,col])
    return dict(source=pins("mechanism.py"),exploratory=True,scores=scores["receipt_sha256"],
                cells=d.size,parity_matches=int((d==ideal).sum()),
                global_flip_matches=int((d==d[...,::-1]).sum()),
                individual_flip_changes=int((d!=d[...,[1,0,3,2]]).sum()),
                mixed={str(k):v.mean((0,1)).tolist() for k,v in arms.items()})


if __name__ == "__main__":
    result = diagnostic()
    emit("diagnostic",**result)
    print(result)
