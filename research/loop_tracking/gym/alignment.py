"""Example extension. Replace the fitted cross-moment matrix by all ones."""
import io
import sys

import numpy as np


def alignment(x,center,scale):
    z = (x.astype(np.float64)-center)/scale
    # Compare the two episodes separately on each side, then multiply.
    side_dot = (z[:,0]*z[:,1]).sum(axis=-1)
    return side_dot[:,0]*side_dot[:,1]


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as data:
        margin = alignment(data["x"],data["center"],data["scale"])
    buf = io.BytesIO()
    np.savez(buf,margin=margin)
    sys.stdout.buffer.write(buf.getvalue())
