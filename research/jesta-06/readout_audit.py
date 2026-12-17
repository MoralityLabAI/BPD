"""Post hoc static state-estimation audit of the frozen analytic baselines."""
import json
import numpy as np
from run import R,D,dataset,linear_fit,mm

def main():
    train=np.arange(R*4).reshape(R,4)+26131000
    dev=np.arange(R).reshape(R,1)+26134000
    (X,U,C,O),_=dataset(train,2)
    (x,u,c,o),_=dataset(dev,4)
    lin=linear_fit(O,X);p=mm(o,lin)
    P=np.stack([np.random.default_rng(26130000+i+500000).normal(0,1/np.sqrt(D),(D,4)) for i in range(R)])
    tr=np.tanh(mm(O,P));z=np.tanh(mm(o,P));readout=linear_fit(tr,X)
    rows={'linear':((p-x)**2).mean((1,2,3)).tolist(),'random':((mm(z,readout)-x)**2).mean((1,2,3)).tolist(),'zero':(x*x).mean((1,2,3)).tolist()}
    print(json.dumps(dict(aggregate={k:float(np.mean(v)) for k,v in rows.items()},rows=rows),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
