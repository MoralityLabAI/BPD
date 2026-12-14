"""Post hoc finite numerical witness for metric-aware ridge and LMS transport."""
import json
import numpy as np


def norm(w,g,h):
    return np.sqrt(max(0.,np.trace(np.linalg.solve(h,w.T@g@w))))


def update(w,f,y,g,h):
    v=np.linalg.solve(g,f)
    delta=.6*np.outer(v,y-f@w)/(.1+f@v)
    delta*=min(1.,.25/max(1e-14,norm(delta,g,h)))
    new=w+delta
    return new*min(1.,5/max(1e-14,norm(new,g,h)))


def run():
    rows=[]
    for seed in range(26128000,26128064):
        rng=np.random.default_rng(seed)
        F=rng.normal(size=(24,7));Y=rng.normal(size=(24,4))
        def transform(d):
            U=np.linalg.qr(rng.normal(size=(d,d)))[0]
            V=np.linalg.qr(rng.normal(size=(d,d)))[0]
            return U@np.diag(np.geomspace(.25,4,d))@V
        P,Q=transform(7),transform(4)
        G,H=np.eye(7),np.eye(4);gp=P.T@G@P;hp=Q.T@H@Q
        w=np.linalg.solve(F.T@F+.1*G,F.T@Y)
        fp,yp=F@P,Y@Q
        wp=np.linalg.solve(fp.T@fp+.1*gp,fp.T@yp)
        bad=np.linalg.solve(fp.T@fp+.1*np.eye(7),fp.T@yp)
        ridge=float(np.max(np.abs(fp@wp-F@w@Q)))
        naive=float(np.max(np.abs(fp@bad-F@w@Q)))
        err=0.
        for f,y in zip(F,Y):
            w=update(w,f,y,G,H);wp=update(wp,f@P,y@Q,gp,hp)
            err=max(err,float(np.max(np.abs(F@P@wp-F@w@Q))))
        assert ridge<1e-10 and err<1e-10
        rows.append(dict(seed=seed,ridge_error=ridge,naive_error=naive,lms_error=err))
    return dict(roots=len(rows),updates=24*len(rows),max_ridge=max(r['ridge_error'] for r in rows),max_lms=max(r['lms_error'] for r in rows),mean_naive=float(np.mean([r['naive_error'] for r in rows])),rows=rows)

if __name__=='__main__':print(json.dumps(run(),sort_keys=True,separators=(',',':')))
