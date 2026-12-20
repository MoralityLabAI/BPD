"""Blind scoring and archived projected observations."""
import secrets
import numpy as np
from protocol import HERE, FITS, frozen, pins, read, emit, sha256_file
from windows_bpd import infer


def score():
    from features_horizon import extract
    run = frozen()
    tx,rx = read("tx"),read("rx")
    assert tx["frozen"] == rx["frozen"] == run
    files = [HERE/(name+".npz") for name in ("observations","margins")]
    assert not any(f.exists() for f in files)
    data,audit = extract()
    a,b = data["sender"], data["receiver"]
    seed = secrets.randbits(62)
    primary = infer(a,b,seed)
    assert primary.shape==(FITS,8,28,4,4)
    assert np.array_equal(primary,infer(a,b,seed ^ 5478))
    np.savez_compressed(files[0], a=a,b=b)
    np.savez_compressed(files[1], h=primary)
    emit("scores",source=pins("score_windows.py","features_horizon.py","../blind/observe.py"),
         frozen=run,tx=tx["receipt_sha256"],rx=rx["receipt_sha256"], seed=seed,
         observations=sha256_file(files[0]), margins=sha256_file(files[1]),
         cells=primary.size,ties=int((primary==0).sum()),reorder_max=0,numpy=np.__version__,**audit)


if __name__ == "__main__":
    score()
