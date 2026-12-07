"""MRD-02: read-only coupled-state representation study.

No latent edits, policy training, reward optimization, or confirmation data.
Fit pairwise linear probes on frozen Sudoku states; report development only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import random
import resource
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from Manifold.gym.mrd01_v2 import native_ci as v2
from Manifold.gym.mrd01_v3 import native_ci as v3

VISITS = (1, 2, 3)
RIDGE = 0.10
READOUT_MIN = 0.70
GAIN_MIN = 0.10
SHUFFLES = 16
FEATURES = ("h_cell", "l_cell", "joint_cell", "h_all", "l_all", "joint_all", "joint_context")


def manifest(nfit, ndev):
    seen = set()
    old = []
    for split,n in (("fit",192),("dev",96),("v3-fit",96),("v3-dev",96)):
        for i in range(n):
            old.append(v2.root(split,i,seen)["orbit_invariant_sha256"])
    assert len(seen)==480 and len(set(old))==480
    # v1 used 40 holes; these roots have 50, so clue-count separates them.
    groups={s:[v3.pair(v2.root("mrd02-"+s,i,seen)) for i in range(n)]
            for s,n in (("fit",nfit),("dev",ndev))}
    new=[p[0]["orbit_invariant_sha256"] for group in groups.values() for p in group]
    assert len(seen)==480+nfit+ndev
    assert len(set(new))==nfit+ndev and not set(new)&set(old)
    for group in groups.values():
        for a,b in group:
            assert a["label"]==1 and b["label"]==2
            assert a["cell"]==b["cell"] and a["orbit_invariant_sha256"]==b["orbit_invariant_sha256"]
            assert a["question"].translate(str.maketrans("12","21"))==b["question"]
    return groups,old


def board_order(cell):
    # Target first, row, column, remaining box peers, all remaining cells.
    r,c=divmod(cell,9)
    groups=[[cell],[9*r+j for j in range(9) if j!=c],
            [9*j+c for j in range(9) if j!=r],
            [9*(r//3*3+a)+c//3*3+b for a in range(3) for b in range(3)],
            list(range(81))]
    order=[]
    for group in groups:
        for j in group:
            if j not in order: order.append(j)
    assert len(order)==81 and order[0]==cell
    return order


def digest_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@torch.inference_mode()
def capture(model,root):
    started=time.monotonic()
    assert model.h_cycles==3 and model.seq_len==81
    order=board_order(root["cell"])
    prefix=model.puzzle_emb_len
    idx=[prefix+j for j in order]+list(range(prefix))
    question=root["question"]
    tokens=v2.trm.encode_questions([question],"cpu")
    x=model.encode_inputs(tokens)
    h,l=model.init_states(1)
    arrays={}
    def take(name,state):
        a=state[0,idx,:].contiguous().cpu().numpy().copy()
        if a.dtype!=np.float32 or not np.isfinite(a).all(): raise RuntimeError("invalid activation")
        arrays[name]=a
    take("input_embedding",x)
    arrays["input_onehot"]=np.eye(10,dtype=np.float32)[[0 if question[j]=="." else int(question[j]) for j in order]]
    diag={}
    for hc in VISITS:
        for _ in range(model.l_cycles):
            l=model.run_l_level(l,h+x)
        h=model.run_l_level(h,l)
        take(f"{hc}/h",h)
        take(f"{hc}/l",l)
        logits=model.digit_logits(h)[0]
        if not torch.isfinite(logits).all(): raise RuntimeError("invalid native logits")
        pred="".join(str(int(d)+1) for d in logits.argmax(-1))
        m=float((logits[root["cell"],0]-logits[root["cell"],1]).double())
        diag[str(hc)]={"digit1_minus_digit2":m,
                       "selected_cell_correct":pred[root["cell"]]==str(root["label"]),
                       "board_valid":v2.verify_sudoku(question,pred),
                       "selected_digit":pred[root["cell"]]}
    # A fresh native recurrence on the same immutable input must match both states and logits.
    h0,l0=model.init_states(1)
    hn,ln=model.act_step(h0,l0,x)
    if not (torch.equal(h,hn) and torch.equal(l,ln) and
            torch.equal(model.digit_logits(h),model.digit_logits(hn))):
        raise RuntimeError("native H/L/logit parity failed")
    receipt={"id":root["id"],"label":root["label"],"cell":root["cell"],
             "native_parity":True,"shape":[model.total_len,model.hidden_size],
             "features":{k:{"shape":list(a.shape),"sha256":digest_array(a)} for k,a in arrays.items()},
             "native_head":diag,"seconds":time.monotonic()-started,
             "child_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return arrays,receipt


def worker(conn,model,root):
    try: conn.send((True,capture(model,root)))
    except BaseException: conn.send((False,traceback.format_exc()))
    finally: conn.close()


def bounded(model,root):
    ctx=mp.get_context("fork")
    read,write=ctx.Pipe(duplex=False)
    proc=ctx.Process(target=worker,args=(write,model,root))
    start=time.monotonic()
    proc.start(); write.close()
    try:
        if not read.poll(max(0,25-(time.monotonic()-start))):
            raise TimeoutError("read-only capture exceeds 25 s")
        ok,payload=read.recv()
        proc.join(max(0,25-(time.monotonic()-start)))
        elapsed=time.monotonic()-start
        if proc.is_alive() or elapsed>25: raise TimeoutError("capture exceeded 25 s")
        if not ok: raise RuntimeError(payload)
        if proc.exitcode!=0: raise RuntimeError(f"capture worker exit {proc.exitcode}")
        arrays,receipt=payload
        receipt["wall_seconds"]=elapsed
        return arrays,receipt
    finally:
        read.close()
        if proc.is_alive(): proc.kill()
        proc.join()


def gram(deltas,sl,nfit):
    # All original coordinates in the specified slice contribute to the exact
    # linear Gram matrix (FP64 accumulation, no random sketch or feature selection).
    D=np.stack([a[sl,:].reshape(-1) for a in deltas]).astype(np.float64)
    K=D@D.T
    scale=float(np.trace(K[:nfit,:nfit])/nfit)
    if not math.isfinite(scale) or scale<=0:
        raise RuntimeError("degenerate fit kernel")
    K=K/scale
    if not np.isfinite(K).all() or not np.allclose(K,K.T,atol=1e-10,rtol=1e-10):
        raise RuntimeError("invalid kernel")
    return K,scale


def kernels(deltas,nfit):
    K={}; scales={}
    def add(key,source,sl):
        K[key],scales[key]=gram(deltas[source],sl,nfit)
    add("input_embedding","input_embedding",slice(None))
    add("input_onehot","input_onehot",slice(None))
    for v in VISITS:
        for role in ("h","l"):
            for suffix,sl in (("cell",slice(0,1)),("all",slice(None)),("context",slice(1,None))):
                add(f"v{v}_{role}_{suffix}",f"{v}/{role}",sl)
        for scope in ("cell","all","context"):
            K[f"v{v}_joint_{scope}"]=(K[f"v{v}_h_{scope}"]+K[f"v{v}_l_{scope}"])/2
    return K,scales


def shuffled_labels(nfit):
    rng=np.random.default_rng(20261207)
    y=np.ones((nfit,SHUFFLES+1),dtype=np.float64)
    for k in range(1,SHUFFLES+1):
        sign=np.concatenate((np.ones(nfit//2),-np.ones(nfit//2)))
        y[:,k]=rng.permutation(sign)
    return y


def score_kernel(K,nfit,y):
    train=K[:nfit,:nfit]
    reg=RIDGE*float(np.trace(train)/nfit)
    alpha=np.linalg.solve(train+reg*np.eye(nfit),y)
    train_scores=train@alpha
    dev_scores=K[nfit:,:nfit]@alpha
    if not np.isfinite(dev_scores).all(): raise RuntimeError("nonfinite probe scores")
    acc=(dev_scores>0).mean(axis=0)
    return {"fit_accuracy":float((train_scores[:,0]>0).mean()),
            "paired_accuracy":float(acc[0]),
            "paired_correct":int((dev_scores[:,0]>0).sum()),
            "dev_scores":dev_scores[:,0].tolist(),
            "shuffled_accuracies":acc[1:].tolist(),
            "shuffled_mean":float(acc[1:].mean()),"shuffled_max":float(acc[1:].max())}


def evaluate(K,nfit):
    labels=shuffled_labels(nfit)
    return {k:score_kernel(K[k],nfit,labels) for k in sorted(K)}


def summarize(scores,dev,nfit):
    input_keys=("input_embedding","input_onehot")
    controls={k:scores[k]["paired_accuracy"] for k in input_keys}
    best=max(controls.values())
    visits={}
    for v in VISITS:
        entry={f:scores[f"v{v}_{f}"]["paired_accuracy"] for f in FEATURES}
        head=[]; variants=[]; head_order=[]; boards=[]
        for a,b in dev:
            a1,b1=a["native_head"][str(v)],b["native_head"][str(v)]
            ma,mb=a1["digit1_minus_digit2"],b1["digit1_minus_digit2"]
            head += [ma>0,mb<0]
            variants += [a1["selected_cell_correct"],b1["selected_cell_correct"]]
            boards += [a1["board_valid"],b1["board_valid"]]
            head_order.append(ma>mb)
        s=scores[f"v{v}_joint_all"]
        primary=np.asarray(s["dev_scores"])>0
        gains={k:v2.bootstrap_mean((primary.astype(float)-(np.asarray(scores[k]["dev_scores"])>0)).tolist(),700+v)
               for k in input_keys}
        entry.update(native_head_pair_accuracy=sum(head_order)/len(head_order),
                     native_head_binary_accuracy=sum(head)/len(head),
                     native_selected_cell_accuracy=sum(variants)/len(variants),
                     native_board_validity=sum(boards)/len(boards),
                     primary_shuffled_mean=s["shuffled_mean"],primary_shuffled_max=s["shuffled_max"],
                     primary_paired_gain_vs_input=gains,
                     primary_gate_pass=bool(s["paired_accuracy"]>=READOUT_MIN and
                         s["paired_accuracy"]-best>=GAIN_MIN-1e-12 and
                         s["paired_accuracy"]>s["shuffled_max"]))
        visits[str(v)]=entry
    gate=all(visits[str(v)]["primary_gate_pass"] for v in (1,2))
    return {"protocol":"MRD02-read-only-v1","fit_roots":nfit,"development_roots":len(dev),
            "development_variants":2*len(dev),"input_controls":controls,"visits":visits,
            "readout_minimum":READOUT_MIN,"input_gain_minimum":GAIN_MIN,
            "early_readout_gate_pass":gate,
            "allocation":"REVIEW_READOUT_ONLY" if gate else "STOP_READOUT_SERIES",
            "independence":"mask-orbit separation; population sampling independence unaudited",
            "confirmation_generated":False,"confirmation_scored":False,
            "claim_boundary":"Pair ordering on synthetic Sudoku digit renamings only. Read-only linear probe; no causal, motivated-reasoning or external authorization inference."}


def self_test():
    # Exact linear kernel recovers a planted readout; label shuffles are fit-only.
    D=np.array([[1.,0.],[1.,1.],[1.,-1.],[1.,0.],[1.,.5],[1.,-.5]])
    K=D@D.T
    s=score_kernel(K,4,shuffled_labels(4))
    assert s["paired_correct"]==2
    for j in range(81):
        order=board_order(j)
        assert order[0]==j and sorted(order)==list(range(81))
    # A simple equal-norm joint kernel averages independently fit-scaled blocks.
    a=[np.array([[1.,0.],[2.,1.]],np.float32),np.array([[1.,1.],[0.,1.]],np.float32)]
    k,scale=gram(a,slice(None),2)
    assert np.allclose(k, np.stack([z.ravel() for z in a])@np.stack([z.ravel() for z in a]).T/scale)
    assert abs(float(np.trace(k))/2-1)<1e-12


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--fit",type=int,default=128)
    p.add_argument("--dev",type=int,default=96)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test(); print("MRD02 synthetic kernel and ordering checks passed"); return
    if a.out is None or a.fit<4 or a.fit%2 or a.dev<2: p.error("need output, even fit >=4 and dev >=2")
    a.out.mkdir(parents=True,exist_ok=True)
    status={"stage":"started","protocol":"MRD02-read-only-v1","confirmation_generated":False,"confirmation_scored":False}
    v2.save(a.out/"status.json",status)
    try:
        self_test()
        status["hard_memory_cap_bytes"]=v2.hard_cap()
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        model,digest=v2.trm.load_trm_checkpoint("gaoxin492","cpu",dtype=torch.float32)
        status.update(checkpoint_sha256=digest,torch_version=torch.__version__,numpy_version=np.__version__,
                      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        roots,old=manifest(a.fit,a.dev)
        v2.save(a.out/"root_manifest.json",{"pairs":roots,"excluded_orbit_hashes":old})
        deltas={}; receipts={"fit":[],"dev":[]}
        for split in ("fit","dev"):
            status["stage"]="capture_"+split; v2.save(a.out/"status.json",status)
            for n,(r1,r2) in enumerate(roots[split]):
                x,rx=bounded(model,r1)
                y,ry=bounded(model,r2)
                assert x.keys()==y.keys() and rx["label"]==1 and ry["label"]==2
                for key in x:
                    deltas.setdefault(key,[]).append((x[key]-y[key])*np.float32(.5))
                receipts[split].append([rx,ry])
                if (n+1)%8==0 or n+1==len(roots[split]):
                    v2.save(a.out/"capture_receipts.json",receipts)
                    print(f"{split}: {n+1}/{len(roots[split])} base roots",flush=True)
        status["stage"]="kernel_fit"; v2.save(a.out/"status.json",status)
        K,scales=kernels(deltas,a.fit)
        np.savez_compressed(a.out/"linear_grams.npz",**K)
        v2.save(a.out/"kernel_scales.json",scales)
        scores=evaluate(K,a.fit)
        v2.save(a.out/"scores.json",scores)
        summary=summarize(scores,receipts["dev"],a.fit)
        v2.save(a.out/"summary.json",summary)
        status["stage"]="development_complete"; v2.save(a.out/"status.json",status)
        print(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False),flush=True)
    except BaseException:
        status["stage"]="blocked"; status["error"]=traceback.format_exc()
        v2.save(a.out/"status.json",status)
        raise


if __name__=="__main__":
    main()
