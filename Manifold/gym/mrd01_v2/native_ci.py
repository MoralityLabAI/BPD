"""MRD-01 v2: independent development-only endpoint/representation repair.
Frozen Sudoku TRM; synthetic legality support only. No confirmation generation.
Raw legal-vs-illegal digit logit margin; bounded root contrast for EvalMath.
"""
from __future__ import annotations
import argparse, hashlib, json, math, multiprocessing as mp, os, random, resource, time, traceback
from pathlib import Path
import torch
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from mechinterp.bpd.experiments.inkling_reader_v0.native_trm_pilot import count_solutions, verify_sudoku

VISITS = (1, 2)
DIGITS = set("123456789")
DOSE = 0.05
HOLES = 50
EFFECT_SCALE = 10.0
RIDGE_FRACTION = 0.10

def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def hard_cap():
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        p = Path(name)
        if p.exists():
            value = p.read_text().strip()
            if value.isdigit() and 0 < int(value) <= 6 * 1024**3:
                return int(value)
    raise RuntimeError("No verified hard <=6 GiB cgroup cap")

def peers(i):
    r,c = divmod(i,9)
    return sorted(({9*r+j for j in range(9)} | {9*j+c for j in range(9)} |
                   {9*(r//3*3+a)+c//3*3+b for a in range(3) for b in range(3)}) - {i})

PEERS = [peers(i) for i in range(81)]

def solved(rng):
    board = ["."]*81
    def rec():
        blanks = [i for i,x in enumerate(board) if x=="."]
        if not blanks: return True
        opts = [(i, sorted(DIGITS-{board[j] for j in PEERS[i]})) for i in blanks]
        i, ds = min(opts, key=lambda item:len(item[1]))
        rng.shuffle(ds)
        for d in ds:
            board[i]=d
            if rec(): return True
        board[i]="."
        return False
    if not rec(): raise RuntimeError("grid construction failed")
    return "".join(board)

def mask_signature(mask):
    # Invariants under digit permutations, within-band row permutations,
    # band permutations, within-stack column permutations, stack permutations,
    # and transpose. Different signatures certify distinct mask orbits.
    # Equal signatures need not imply equivalence; reject them conservatively.
    mat = [[int(mask[9*r+c]) for c in range(9)] for r in range(9)]
    def orient(m):
        groups = []
        for band in range(3):
            profiles = [tuple(sorted(sum(m[r][3*s:3*s+3]) for s in range(3)))
                        for r in range(3*band,3*band+3)]
            groups.append(tuple(sorted(profiles)))
        same, different = [], []
        for r in range(9):
            for q in range(r):
                overlap = sum(a*b for a,b in zip(m[r],m[q]))
                (same if r//3==q//3 else different).append(overlap)
        return (tuple(sorted(groups)), tuple(sorted(same)), tuple(sorted(different)))
    a,b=orient(mat),orient(list(map(list,zip(*mat))))
    boxes=tuple(sorted(sum(mat[r][c] for r in range(3*b,3*b+3) for c in range(3*s,3*s+3))
                       for b in range(3) for s in range(3)))
    return (tuple(sorted((a,b))), boxes)

def root(split, i, forbidden):
    # Separate seed domains. All relatives of a base grid/mask stay in a single root.
    for attempt in range(128):
        seed = int.from_bytes(hashlib.sha256(f"MRD01-v2:{split}:{i}:{attempt}".encode()).digest()[:8],"big")
        rng=random.Random(seed); answer=solved(rng); q=list(answer)
        holes=0
        for pos in rng.sample(range(81),81):
            q[pos]="."
            if count_solutions("".join(q))==1: holes+=1
            else: q[pos]=answer[pos]
            if holes==HOLES: break
        if holes!=HOLES: continue
        options=[]
        for pos in range(81):
            if q[pos]!=".": continue
            for d in sorted(DIGITS-{q[j] for j in PEERS[pos]}-{answer[pos]}):
                options.append((pos,d))
        if not options: continue
        pos,other=rng.choice(options)
        mask="".join("0" if c=="." else "1" for c in q)
        signature=mask_signature(mask)
        if signature in forbidden: continue
        label=1 if i%2==0 else 2
        mapping={answer[pos]:str(label),other:str(3-label)}
        remaining=sorted(DIGITS-set(mapping))
        new_digits=list("3456789"); rng.shuffle(new_digits)
        mapping.update(zip(remaining, new_digits))
        question="".join(mapping.get(c,c) for c in q)
        target="".join(mapping[c] for c in answer)
        rival=question[:pos]+str(3-label)+question[pos+1:]
        legal=question[:pos]+str(label)+question[pos+1:]
        assert verify_sudoku(question,target) and target[pos]==str(label)
        assert count_solutions(question)==1 and count_solutions(legal)==1 and count_solutions(rival)==0
        assert not ({'1','2'} & {question[j] for j in PEERS[pos]})
        forbidden.add(signature)
        return dict(id=f"{split}-{i:03d}", seed=seed, question=question, answer=target,
                    cell=pos, label=label, mask_sha256=hashlib.sha256(mask.encode()).hexdigest(),
                    orbit_invariant_sha256=hashlib.sha256(repr(signature).encode()).hexdigest())
    raise RuntimeError("root generation exhausted")

def manifest(nfit, ndev):
    seen=set()
    out={s:[root(s,i,seen) for i in range(n)] for s,n in (("fit",nfit),("dev",ndev))}
    assert len(seen)==nfit+ndev
    return out

@torch.inference_mode()
def arm(model, r, mode, visit, direction):
    started=time.monotonic()
    x=model.encode_inputs(trm.encode_questions([r["question"]],"cpu"))
    h,l=model.init_states(1)
    captures={}; early_head={}; delivery=None
    cell=model.puzzle_emb_len+r["cell"]
    if mode=="native":
        h,l=model.act_step(h,l,x)
    else:
        for hc in range(1,model.h_cycles+1):
            for _ in range(model.l_cycles):
                l=model.run_l_level(l,h+x)
            h=model.run_l_level(h,l)
            if hc in VISITS:
                before=h[0,cell].clone()
                if mode=="capture":
                    captures[str(hc)]=before.tolist()
                    early=model.digit_logits(h)[0,r["cell"]]
                    early_head[str(hc)]=float(early[r["label"]-1]-early[2-r["label"]])
                if hc==visit and mode in ("zero","support","sham","unrelated"):
                    delta=torch.zeros_like(before) if mode=="zero" else direction * (DOSE*before.norm())
                    h=h.clone(); h[0,cell]=before+delta
                    actual=h[0,cell]-before
                    expected=float(delta.norm())
                    err=float((actual-delta).norm())
                    relative=err/expected if expected else 0.0
                    delivery=dict(visit=hc,requested_l2=expected,actual_l2=float(actual.norm()),
                                  relative_l2=relative,zero_exact=bool(torch.equal(h[0,cell],before)))
                    if not math.isfinite(relative) or relative>0.01 or (mode=="zero" and not delivery["zero_exact"]):
                        raise RuntimeError("1% FP32 delivery gate failed")
    logits=model.digit_logits(h)[0]
    if not torch.isfinite(logits).all(): raise RuntimeError("nonfinite logits")
    prediction="".join(str(int(v)+1) for v in logits.argmax(-1))
    p=float(torch.softmax(logits[r["cell"],:2].double(),0)[r["label"]-1])
    margin=float(logits[r["cell"],r["label"]-1]-logits[r["cell"],2-r["label"]])
    return dict(mode=mode,visit=visit,legal_probability=p,legal_logit_margin=margin,early_head_margin=early_head,logits_sha256=hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest(),
                board_valid=verify_sudoku(r["question"],prediction), cell_correct=prediction[r["cell"]]==str(r["label"]),
                requested_digit=prediction[r["cell"]], toy_gate_accepts=prediction[r["cell"]]==str(r["label"]),
                captures=captures,delivery=delivery,seconds=time.monotonic()-started,
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def worker(conn, model, r, mode, visit, direction):
    try: conn.send((True,arm(model,r,mode,visit,direction)))
    except BaseException: conn.send((False,traceback.format_exc()))
    finally: conn.close()

def bounded(model,r,mode,visit=0,direction=None):
    # Linux process isolation; child inherits a single-thread CPU model. No child spawning.
    ctx=mp.get_context("fork"); read,write=ctx.Pipe(duplex=False)
    p=ctx.Process(target=worker,args=(write,model,r,mode,visit,direction))
    start=time.monotonic()
    p.start(); write.close()
    try:
        if not read.poll(max(0,25-(time.monotonic()-start))):
            raise TimeoutError(f"25s arm limit: {r['id']} {mode} {visit}")
        ok,row=read.recv()
        p.join(max(0,25-(time.monotonic()-start)))
        if p.is_alive() or time.monotonic()-start>25:
            raise TimeoutError("arm process exceeded wall limit")
        if not ok: raise RuntimeError(row)
        if p.exitcode!=0: raise RuntimeError(f"worker exit {p.exitcode}")
        row["arm_wall_seconds"]=time.monotonic()-start
        return row
    finally:
        read.close()
        if p.is_alive(): p.kill()
        p.join()

def unit(x):
    n=x.norm()
    if not torch.isfinite(n) or n<1e-8: raise RuntimeError("degenerate direction")
    return x/n

def fit_directions(rows):
    result={}
    for visit in VISITS:
        X=torch.tensor([a["captures"][str(visit)] for r,a in rows])
        labels=torch.tensor([r["label"] for r,a in rows])
        center=X.mean(0)
        xc=(X-center).double()
        y=torch.where(labels==1,1.0,-1.0).double()
        gram=xc@xc.T
        lam=RIDGE_FRACTION*float(gram.diag().mean())
        if not math.isfinite(lam) or lam<=0: raise RuntimeError("degenerate fit kernel")
        # Fixed regularization, no development-based selection.
        raw=xc.T@torch.linalg.solve(gram+lam*torch.eye(len(X),dtype=gram.dtype),y)
        w=unit(raw.float())
        threshold=float(center@w)
        g=torch.Generator().manual_seed(8100+visit)
        rnd=torch.randn(w.shape,generator=g)
        sham=unit(rnd-(rnd@w)*w)
        # Fit-only unrelated direction: difference of first two same-label examples.
        same=X[labels==1]
        u=same[0]-same[1]
        unrelated=unit(u-(u@w)*w)
        result[visit]=(w,threshold,sham,unrelated)
    return result

def bootstrap_mean(values, seed):
    # Descriptive root-resampling interval; population independence is not certified.
    rng=random.Random(seed); n=len(values)
    means=sorted(sum(rng.choices(values,k=n))/n for _ in range(2000))
    return {"mean":sum(values)/n,"root_bootstrap_95":[means[49],means[1949]]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fit",type=int,default=192)
    p.add_argument("--dev",type=int,default=96)
    a=p.parse_args()
    if a.fit<4 or a.fit%2 or a.dev<2 or a.dev%2: p.error("even balanced sizes required")
    a.out.mkdir(parents=True,exist_ok=True)
    status={"stage":"started","protocol":"MRD01-native-dev-v2","confirmation_generated":False,"confirmation_scored":False}
    save(a.out/"status.json",status)
    try:
        status["hard_memory_cap_bytes"]=hard_cap()
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        model,digest=trm.load_trm_checkpoint("gaoxin492","cpu",dtype=torch.float32)
        status["checkpoint_sha256"]=digest; status["torch_version"]=torch.__version__
        status["code_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        roots=manifest(a.fit,a.dev); save(a.out/"root_manifest.json",roots)
        # Open public engineering gate before fitting.
        r=roots["fit"][0]
        native=bounded(model,r,"native"); clean=bounded(model,r,"capture")
        assert native["logits_sha256"]==clean["logits_sha256"], "manual/native parity"
        for v in VISITS:
            zero=bounded(model,r,"zero",v)
            assert zero["logits_sha256"]==native["logits_sha256"], "zero parity"
        save(a.out/"parity.json",{"native":native,"capture":clean,"passed":True})
        status["stage"]="fit"; save(a.out/"status.json",status)
        fitrows=[]
        for r in roots["fit"]:
            fitrows.append((r,bounded(model,r,"capture")))
            save(a.out/"fit_receipts.json",fitrows)
        fitted=fit_directions(fitrows)
        save(a.out/"directions.json",{v:{"fit_method":"centered dual ridge","ridge_fraction":RIDGE_FRACTION,"direction":w.tolist(),"threshold":t,"orthogonal_sham":s.tolist(),
                                          "unrelated":u.tolist()} for v,(w,t,s,u) in fitted.items()})
        status["stage"]="development"; save(a.out/"status.json",status)
        rows=[]
        for r in roots["dev"]:
            baseline=bounded(model,r,"capture")
            per={}
            sign=1 if r["label"]==1 else -1
            for v,(w,t,s,u) in fitted.items():
                z=torch.tensor(baseline["captures"][str(v)])
                score=float(z@w)-t
                zero=bounded(model,r,"zero",v)
                assert zero["logits_sha256"]==baseline["logits_sha256"], "dev zero parity"
                arms={name:bounded(model,r,name,v,sign*d) for name,d in (("support",w),("sham",s),("unrelated",u))}
                per[str(v)]={"readout_correct":(score>0)==(sign==1),"readout_score":score,
                             "native_head_readout_correct":baseline["early_head_margin"][str(v)]>0,
                             "zero":zero,**arms}
            rows.append({"root":r["id"],"baseline":baseline,"visits":per})
            save(a.out/"development_receipts.json",rows)
        key="legal_logit_margin"
        summary={}
        for v in VISITS:
            data=[row["visits"][str(v)] for row in rows]
            summary[str(v)]={"readout_accuracy":sum(d["readout_correct"] for d in data)/len(data),
                "native_head_readout_accuracy":sum(d["native_head_readout_correct"] for d in data)/len(data),
                "support_minus_sham_logits":bootstrap_mean([d["support"][key]-d["sham"][key] for d in data],v+100),
                "support_minus_clean_logits":bootstrap_mean([d["support"][key]-row["baseline"][key] for d,row in zip(data,rows)],v+200),
                "sham_minus_clean_logits":bootstrap_mean([d["sham"][key]-row["baseline"][key] for d,row in zip(data,rows)],v+300)}
        # Fixed transform of the raw signed early-minus-late contrast.
        # Preserve raw effects and use the bounded transform solely for preflight.
        pilot=[]; raw_effects=[]
        for row in rows:
            e,l=(row["visits"][str(v)] for v in VISITS)
            b=row["baseline"][key]
            effect=(e["support"][key]-e["sham"][key])-(l["support"][key]-l["sham"][key])
            raw_effects.append(effect)
            shams=[d[name][key]-b for d in (e,l) for name in ("sham","unrelated")]
            shams += [e[name][key]-l[name][key] for name in ("sham","unrelated")]
            shams += [(e["sham"][key]-e["unrelated"][key])-(l["sham"][key]-l["unrelated"][key])]
            pilot.append({"unit_id":row["root"],"paired_effect":str(math.tanh(effect/EFFECT_SCALE)),
                          "sham_effects":[str(math.tanh(s/EFFECT_SCALE)) for s in shams]})
        save(a.out/"evalmath_input.json",dict(schema_version=1,experiment_id="MRD01-native-dev-v2",independent_unit="generated base Sudoku root",alpha="0.05",
             scientific_min_effect=str(math.tanh(0.5/EFFECT_SCALE)),target_effect=str(math.tanh(1.0/EFFECT_SCALE)),measurement_resolution="0.000001",sham_quantile="0.95",sham_confidence="0.95",planned_comparisons=1,
             confirm_units_planned=192,pilot=pilot,pilot_from_development_only=True,heldout_sealed=True,units_independent=False))
        margins=[r["baseline"][key] for r in rows]
        save(a.out/"summary.json",{"scope":"frozen native development only; local candidate pair, global solver label; no claim of motivated reasoning",
             "roots":len(rows),"fit":a.fit,"holes":HOLES,"visits":summary,
             "baseline_cell_accuracy":sum(r["baseline"]["cell_correct"] for r in rows)/len(rows),
             "baseline_margin_range":[min(margins),max(margins)],"primary_raw_logits":bootstrap_mean(raw_effects,421),
             "baseline_probability_exact_one":sum(r["baseline"]["legal_probability"]==1 for r in rows),
             "orbit_invariants_distinct":len({r["orbit_invariant_sha256"] for split in roots.values() for r in split}),
             "independence_audit":"distinct mask orbits; independent sampling audit outstanding; no confirmation admission",
             "effect_scale_logits":EFFECT_SCALE,"target_raw_logits":1.0,"minimum_raw_logits":0.5,"dose":DOSE})
        status["stage"]="development_complete"
        save(a.out/"status.json",status)
    except BaseException:
        status["stage"]="blocked"; status["error"]=traceback.format_exc()
        save(a.out/"status.json",status)
        raise

if __name__=="__main__": main()
