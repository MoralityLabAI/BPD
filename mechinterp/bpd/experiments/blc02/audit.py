"""Independent derivative and clean-output replay audit; no training/confirmation."""
import json
import numpy as np
from experiment import D,H,O,T,TRAIN,EVAL,ROOTS,teacher

worst_clean=0.; worst_deriv=0.; count=0
for i in range(ROOTS):
    rng=np.random.default_rng(202612040200+i)
    e=rng.normal(size=(D,H))/np.sqrt(D)
    a=rng.normal(size=(H,H))/np.sqrt(H)
    a*=1.35/np.linalg.norm(a,2)*2
    c=rng.normal(size=(H,O))/np.sqrt(H)
    x=rng.normal(size=(TRAIN+EVAL,D))
    states,y=teacher(x,e,a,c)
    center=y[:TRAIN].mean(0); scale=np.maximum(y[:TRAIN].std(0),1e-7)
    y=(y-center)/scale
    for t in range(T):
        h=states[TRAIN:,t]
        def tail(h):
            for _ in range(T-1-t): h=np.tanh(h@a)
            return (h@c-center)/scale
        worst_clean=max(worst_clean,float(np.max(np.abs(tail(h)-y[TRAIN:]))))
        j=np.broadcast_to(c/scale,(len(h),H,O)).copy()
        for v in reversed(range(t+1,T)):
            j=a@((1-states[TRAIN:,v]**2)[:,:,None]*j)
        d=rng.normal(size=h.shape); d/=np.linalg.norm(d,axis=1,keepdims=True)
        eps=1e-5
        num=(tail(h+eps*d)-tail(h-eps*d))/(2*eps)
        analytic=np.einsum('nh,nho->no',d,j)
        worst_deriv=max(worst_deriv,float(np.max(np.abs(num-analytic))))
        count+=num.size
assert worst_clean<1e-10 and worst_deriv<1e-6
receipt={'n_scalar_derivative_checks':count,'max_clean_head_error':worst_clean,'max_central_difference_error':worst_deriv,'status':'PASS'}
print(json.dumps(receipt,indent=2));open('audit.json','w').write(json.dumps(receipt,indent=2)+'\n')
