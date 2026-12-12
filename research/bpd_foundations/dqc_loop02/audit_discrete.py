"""Retrospective DQC-01 exhaustive action audit; only six exposed saved roots.

Run as a module from DQC-02 checkout with pinned Theta-02 on PYTHONPATH.
No new model training, no protected data, CPU only. Each action is a fixed
signed direction at exactly 1% of the disturbed carry norm. Oracle is an
offline finite-menu diagnostic, never a deployable policy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    apply_matched_state_actuation, build_dqc_root_splits,
    generate_benign_disturbance, project_observation,
)
from research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc import _load_model_from_sd
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard, RecurrentCircuitNetAdapter, configure_cpu_first_determinism,
)
from research.bpd_foundations.dqc_loop01.gym import fit_closure
from research.bpd_foundations.theta02_functional.gyms import exact_verifier

PARENT = Path(__file__).resolve().parents[1] / "dqc_loop01" / "results"


def checked_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def score(ad, h, xe, y, actions, guard, tag, chunk=16):
    ok, ce, audit = [], [], []
    for j, a in enumerate(actions):
        guard.check(f"{tag}_action{j}", check_gpu=False)
        bits, losses, audits = [], [], []
        for start in range(0, len(h), chunk):
            stop = start + chunk
            hh = h[start:stop]
            edit, dose = apply_matched_state_actuation(
                hh, a.reshape(1, *hh.shape[1:]).expand_as(hh), rel_dose=.01)
            _, logits = ad.rollout_from(edit, xe[start:stop], 6)
            l = logits[-1]
            bits.append(exact_verifier(l, y[start:stop], "all_cells").reshape(-1))
            losses.append(F.cross_entropy(l.reshape(-1, 4), y[start:stop].reshape(-1),
                reduction="none").reshape(len(hh), -1).mean(-1))
            audits.append(dose)
        ok.append(torch.cat(bits))
        ce.append(torch.cat(losses))
        audit.append(max(d["max_rel_dose_error"] for d in audits))
    return torch.stack(ok, 1), torch.stack(ce, 1), audit


def action_summary(bits, baseline):
    best = bits.any(dim=1)
    recover = (~baseline & best).sum().item()
    unavoidable = (baseline & ~best).sum().item()
    return {"cases": len(best), "actions": bits.shape[1],
            "exact_attainable": best.double().mean().item(),
            "gain_vs_noop": best.double().mean().item()-baseline.double().mean().item(),
            "recoverable_baseline_failures": recover,
            "forced_nonzero_corruption": unavoidable,
            "optional_noop_attainable": (best | baseline).double().mean().item()}


def menus(original, seed):
    # Signed rank-8 axes, equal-cardinality global mixtures and cell-local controls.
    assert original.shape == (16, 768)
    assert torch.allclose(original[:8], -original[8:])
    base = original[:8].float()
    gen = torch.Generator().manual_seed(seed+44910)
    coef = torch.randn(32, 8, generator=gen)
    mix = coef @ base
    mix = torch.cat([mix, -mix], 0)
    # Same local 2-vector basis at each cell, one cell per action.
    blocks = base.reshape(8*16, 48)
    _, _, vh = torch.linalg.svd(blocks, full_matrices=False)
    loc = torch.zeros(32, 16, 48)
    for i in range(16):
        loc[2*i:2*i+2, i, :] = vh[:2]
    loc = loc.reshape(32, 768)
    return {"original16": original, "global64": mix,
            "local64": torch.cat([loc, -loc], 0)}


def finite_fiber(bits, labels):
    # Equality of delivered discrete symbols, not nearest-neighbor distance.
    groups = {}
    for i, z in enumerate(labels.tolist()):
        groups.setdefault(tuple(z), []).append(i)
    n = len(bits)
    a = int(bits.any(dim=1).sum())
    best = sum(int(bits[ids].sum(dim=0).max()) for ids in groups.values())
    multi = [ids for ids in groups.values() if len(ids)>1]
    conflict = [ids for ids in multi if bits[ids].any(dim=1).all() and not bits[ids].all(dim=0).any()]
    return {"n": n, "groups": len(groups), "collision_cases": sum(map(len, multi)),
            "incompatible_recoverable_fibers": len(conflict),
            "actuation_deficit_count": n-a, "observation_regret_count": a-best,
            "hindsight_fiber_ceiling": best/n}


def quantize(fit, query, b):
    lo, hi = fit.amin(0), fit.amax(0)
    span = hi-lo
    levels = 2**b
    v = (query-lo)/span.clamp_min(1e-12)
    symbols = torch.floor(v*levels).clamp(0, levels-1).to(torch.int64)
    symbols[:, span==0] = 0
    return symbols


def audit_root(cp, expected, guard):
    # Only explicitly local, trusted, saved DQC-01 checkpoints; weights_only loader.
    data = torch.load(cp, map_location="cpu", weights_only=True)
    rid, seed = data["root_id"], int(data["seed"])
    if rid != expected["root_id"] or seed != expected["seed"]:
        raise RuntimeError("root custody mismatch")
    # Regenerate deterministic split; verify exact inputs/labels used in this audit.
    splits = data["splits"]
    ref = build_dqc_root_splits(rid, seed)
    for key in ("x_ifit","y_ifit","x_query","y_query","x_query_clean5","y_query_clean5"):
        if not torch.equal(splits[key],ref[key]):
            raise RuntimeError("split mismatch "+key)
    if splits["hashes"] != expected["split_hashes"]:
        raise RuntimeError("split hash mismatch")
    model = _load_model_from_sd(data["state_dict"], torch.device("cpu"))
    ad = RecurrentCircuitNetAdapter(model)
    bases = data["bases"]
    prepared = []
    with torch.no_grad():
        for part, suffix in (("ifit",1001),("query",2002)):
            x,y=splits["x_"+part],splits["y_"+part]
            h0,xe=ad.prelude(x)
            st,lg=ad.rollout_from(h0,xe,2)
            hd,_,_=generate_benign_disturbance(st[2],ad,xe,y,
                subspace_seed=seed,sample_seed=seed+suffix,disturbance_rel_norm=.04,
                basis_override=data["dist_basis"])
            _,ld=ad.rollout_from(hd,xe,6)
            ok=exact_verifier(ld[-1],y,"all_cells").reshape(-1)
            ce=F.cross_entropy(ld[-1].reshape(-1,4),y.reshape(-1),
                reduction="none").reshape(len(y),-1).mean(-1)
            obs={iface:project_observation(iface, d, hd, ld[0],lg[1],bases).double()
                for iface,d in (("coda_readout",8),("coda_history",8),("pca_carry",8),
                ("bpd_carry",8),("random_carry",8),("full_state_oracle",768))}
            obs["hybrid"] = torch.cat([obs["pca_carry"][:,:4],obs["bpd_carry"][:,:4]],1)
            prepared.append((hd,xe,y,ok,ce,obs))
        hf,xf,yf,bf,cef,zf=prepared[0]
        hq,xq,yq,bq,ceq,zq=prepared[1]
        old=expected["confinement"]
        if abs(bq.double().mean().item()-old["disturbed_baseline_exact_acc"])>1e-6:
            raise RuntimeError("baseline parity failure")
        results={}
        for name,actions in menus(bases["action_library"],seed).items():
            fb,fc,fa=score(ad,hf,xf,yf,actions,guard,rid+"_fit_"+name)
            qb,qc,qa=score(ad,hq,xq,yq,actions,guard,rid+"_query_"+name)
            utility=(fb.float()-bf[:,None].float()+.35*(cef[:,None]-fc)).double()
            policy={}
            for iface,fit in zf.items():
                w=fit_closure(fit,utility,ridge=10. if fit.shape[1]>64 else 1.)
                p=torch.cat([zq[iface],torch.ones_like(zq[iface][:,:1])],1)@w
                chosen=p.argmax(1)
                got=qb.gather(1,chosen[:,None]).squeeze(1)
                acc=got.double().mean().item()
                # Exact regret for this delivered menu and policy.
                policy[iface]={"acc":acc,"regret":qb.any(dim=1).double().mean().item()-acc,
                    "chosen_actions":chosen.tolist()}
            if name=="original16":
                for iface,arm in (("full_state_oracle","full_state_oracle"),("coda_readout","coda_readout"),
                    ("bpd_carry","bpd_observer"),("pca_carry","pca_observer"),("coda_history","coda_history")):
                    if abs(policy[iface]["acc"]-old["arms"][arm]["disturbed_exact_acc"])>1e-6:
                        raise RuntimeError("historical policy outcome parity failed: "+iface)
            fibers={iface:{str(b):finite_fiber(qb,quantize(zf[iface],zq[iface],b)) for b in (1,2,4)}
                    for iface in ("coda_readout","coda_history","bpd_carry","pca_carry","hybrid","random_carry")}
            results[name]={"fit":action_summary(fb,bf),"query":action_summary(qb,bq),
                "max_dose_error":max(fa+qa),"policies":policy,"fibers":fibers,
                "fit_success_bits":fb.int().tolist(),"query_success_bits":qb.int().tolist(),
                "query_baseline_bits":bq.int().tolist()}
    return {"root_id":rid,"seed":seed,"checkpoint_sha256":checked_sha(cp),
            "baseline_parity":True,"menus":results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise RuntimeError("choose a new receipt path; never overwrite")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard=DQCResourceGuard(log_path=args.out.with_suffix(".telemetry.jsonl"))
    receipt=json.loads((PARENT/"dqc_atlas_and_confinement_receipt.json").read_text(encoding="utf-8"))
    expected=receipt["dev_roots"][:6]
    out={"evidence":"retrospective_exposed_only","confirmation_authorized":False,
         "parent_receipt_sha256":checked_sha(PARENT/"dqc_atlas_and_confinement_receipt.json"),
         "roots":[]}
    for i,row in enumerate(expected):
        cp=args.checkpoint_dir/f"dev_root_{i:02d}.pt"
        try:
            guard.check(f"root{i}_start",check_gpu=False)
            item=audit_root(cp,row,guard)
        except Exception as exc:
            out["roots"].append({"root_id":row["root_id"],"status":"FAILED_OR_MISSING",
                "error":type(exc).__name__+": "+str(exc).replace(str(cp),cp.name)})
            args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
            raise
        out["roots"].append(item)
        args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"roots":len(out["roots"]),"status":"PASS","evidence":out["evidence"]}))


if __name__=="__main__":
    main()
