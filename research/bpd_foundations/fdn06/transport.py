"""FDN-06: recipient-H-fixed donor transport and absolute-dose localization."""
import argparse, hashlib, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import TABLE, PureSudokuTRM, roster, roll, head, norm, maximum
from research.bpd_foundations.fdn04.certified import cap_geometry
from research.bpd_foundations.fdn05.behavior import WORDS, REV, RESET, future, ridge

SEEDS = tuple(range(1261101, 1261113))
SMOKE = 1261199
TOL = 1e-4


def identity(x):
    return x


def chord_for_donor(x, q, cap):
    g = cap_geometry(x, q, identity)
    return 2 * g[3] * (g[4].clamp_max(cap) / 2).sin()


def steer(x, direction, chord, project=identity):
    """Exact prescribed chord on a sphere; direction supplies the tangent."""
    _, u, tangent, r, _, _ = cap_geometry(x, project(direction), project)
    assert (chord >= 0).all() and (chord <= 2*r + 1e-9).all()
    angle = 2 * torch.asin((chord / (2*r).clamp_min(1e-30)).clamp(0, 1))
    out = r * (angle.cos()*u + angle.sin()*tangent)
    out = torch.where(chord > 0, out, x)
    assert maximum(norm(out-x)-chord) < 1e-7
    assert maximum(norm(out)-r) < 1e-7
    return out


def nearest(l, train, s, ts, opposite):
    distances = torch.cdist(l.flatten(1), train.flatten(1))
    eligible = (s[:, None] != ts[None, :]) if opposite else (s[:, None] == ts[None, :])
    assert eligible.any(1).all()
    return distances.masked_fill(~eligible, torch.inf).argmin(1)


def labels(s, tokens):
    result = []
    for word in WORDS:
        b = s
        for op in word:
            b = TABLE[op, b]
        result.append(tokens[b])
    return torch.stack(result, 1)


def signed_margin(logits, tokens):
    # Aligned with the state before I or X; no evaluation futures used in fitting.
    return ((logits[..., tokens[1]] - logits[..., tokens[0]]) * logits.new_tensor([1., -1.])).mean(1)


def run(seed, steps):
    torch.manual_seed(seed)
    tokens = torch.tensor(random.Random(seed).sample(range(1, 11), 6))
    m = PureSudokuTRM(hidden_size=32, num_heads=4, l_layers=1, h_cycles=1,
                      l_cycles=1, puzzle_emb_len=1, seq_len=1).cpu().float()
    opt = torch.optim.AdamW(m.parameters(), lr=.004)
    for _ in range(steps):
        loss = sum(F.cross_entropy(head(m,h)[:,-1], tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2., error_if_nonfinite=True); opt.step()
    m.eval(); m.requires_grad_(False)
    digest = hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        digest.update(k.encode()); digest.update(v.contiguous().numpy().tobytes())
    with torch.no_grad():
        train = [roll(m,roster(k),tokens)[-1] for k in range(3)]
        th,tl,ts = (torch.cat(a) for a in zip(*train))
        h,l,s = roll(m,roster(3),tokens)[-1]
        h,l,th,tl = (a.double() for a in (h,l,th,tl))
        sign = (1-2*s).double()[:,None,None]
        Hdir = sign*(th[ts==1].mean(0)-th[ts==0].mean(0))
        Ldir = sign*(tl[ts==1].mean(0)-tl[ts==0].mean(0))
        _,sv,vh = torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False)
        basis = vh[sv>1e-8*sv[0]]
        def null(x): return x-(x@basis.T)@basis
        hn = null(h); visible = h-hn
        ix = nearest(l,tl,s,ts,True); same = nearest(l,tl,s,ts,False)
        dose = chord_for_donor(l,tl[ix],math.pi/2)
        dose45 = chord_for_donor(l,tl[ix],math.pi/4)
        common = torch.minimum(dose,math.sqrt(2)*norm(hn))
        g = torch.Generator().manual_seed(seed+50000)
        def noise(x): return torch.randn(x.shape,dtype=x.dtype,generator=g)
        # Learned L response baseline: training-only random 90-degree deltas.
        base = signed_margin(future(m,th.float(),tl.float(),tokens,WORDS[:2]),tokens)
        dx,dy = [],[]
        for _ in range(8):
            edit = steer(tl,noise(tl),math.sqrt(2)*norm(tl))
            changed = signed_margin(future(m,th.float(),edit.float(),tokens,WORDS[:2]),tokens)
            dx.append((edit-tl).flatten(1)); dy.append((changed-base)[:,None])
        W,_ = ridge(torch.cat(dx),torch.cat(dy))
        learned = sign*W[:,0].reshape(1,*l.shape[1:])
        arms = {"clean":(h,l),"donor_L":(h,steer(l,tl[ix],dose)),
                "scalar_L":(h,steer(l,Ldir,dose)),"learned_L":(h,steer(l,learned,dose)),
                "samebit_L":(h,steer(l,tl[same],dose)),"donor_full":(th[ix],tl[ix]),
                "donor45_L":(h,steer(l,tl[ix],dose45)),"sham45_L":(h,steer(l,noise(l),dose45)),
                "common_L":(h,steer(l,Ldir,common)),"common_L_sham":(h,steer(l,noise(l),common)),
                "common_H":(visible+steer(hn,Hdir,common,null),l),
                "common_H_sham":(visible+steer(hn,noise(hn),common,null),l)}
        for j in range(4): arms[f"sham{j}"] = (h,steer(l,noise(l),dose))
        true,cf = labels(s,tokens),labels(1-s,tokens)
        assert torch.equal(true[:,RESET],cf[:,RESET])
        raw = dict(state=s.numpy(),tokens=tokens.numpy(),gold=true.numpy(),counterfactual=cf.numpy(),
                   opposite_donor=ix.numpy(),same_donor=same.numpy(),dose=dose.numpy(),
                   common_dose=common.numpy(),dose45=dose45.numpy(),learned_W=W.numpy())
        scores = {}; hits = {}
        for name,(hh,ll) in arms.items():
            hh,ll = hh.float(),ll.float(); h0,l0 = h.float(),l.float()
            expected_h = common if name.startswith("common_H") else torch.zeros_like(dose)
            expected_l = (torch.zeros_like(dose) if name=="clean" or name.startswith("common_H") else
                          common if name.startswith("common_L") else dose45 if "45" in name else dose)
            cert = dict(head=maximum(head(m,hh)-head(m,h0)),h_radius=maximum(norm(hh)-norm(h0)),
                        l_radius=maximum(norm(ll)-norm(l0)),h_chord=maximum(norm(hh-h0)-expected_h),
                        l_chord=maximum(norm(ll-l0)-expected_l))
            if name != "donor_full":
                assert max(cert.values()) <= TOL,(name,cert)
                if not name.startswith("common_H"): assert torch.equal(hh,h0)
            logits = future(m,hh,ll,tokens,WORDS)
            assert torch.isfinite(logits).all()
            pred = logits.argmax(-1); hit = pred==cf; correct = pred==true
            if name=="clean": clean_hit,clean_correct = hit,correct
            hits[name]=hit[:,:2]
            scores[name] = dict(ix=int(hit[:,:2].sum()),ix_by=hit[:,:2].sum(0).tolist(),
                both=int(hit[:,:2].all(1).sum()),rev_all=int(hit[:,REV].all(1).sum()),
                reset=int(correct[:,RESET].sum()),reset_all=int(correct[:,RESET].all(1).sum()),full=int(hit.all(1).sum()),
                gain=int((hit[:,:2]&~clean_hit[:,:2]).sum()),loss=int((~hit[:,:2]&clean_hit[:,:2]).sum()),
                reset_recovered=int((correct[:,RESET]&~clean_correct[:,RESET]).sum()),
                reset_corrupted=int((~correct[:,RESET]&clean_correct[:,RESET]).sum()),certificate=cert,
                dose=[float(norm(hh-h0).mean()),float(norm(ll-l0).mean())])
            raw[name+"_logits"] = logits.numpy()
        main,ref = hits["donor_L"],hits["scalar_L"]
        primary = (scores["donor_L"]["ix"]-scores["scalar_L"]["ix"])/256
        shams = [(scores[f"sham{j}"]["ix"]-scores["clean"]["ix"])/256 for j in range(4)]
        shams += [(scores["sham0"]["ix"]-scores["sham1"]["ix"])/256,
                  (scores["sham2"]["ix"]-scores["sham3"]["ix"])/256]
        return dict(seed=seed,tokens=tokens.tolist(),weight_sha256=digest.hexdigest(),loss=float(loss),
            primary=primary,paired_gain=int((main&~ref).sum()),paired_loss=int((~main&ref).sum()),shams=shams,
            common_mean=float(common.mean()),donor_dose_mean=float(dose.mean()),arms=scores),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); p.add_argument("--smoke",action="store_true"); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    assert len(WORDS)==20 and len(REV)==6 and len(RESET)==14
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in (SMOKE,) if a.smoke else SEEDS:
        try: r,raw=run(seed,8 if a.smoke else 128)
        except Exception as e:
            (a.out/"failure.json").write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+"\n"); raise
        f=a.out/f"raw-{seed}.npz"; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r["primary"],r["arms"]["donor_L"]["ix"],r["arms"]["scalar_L"]["ix"],flush=True)
    receipt=dict(scope="engineering smoke only" if a.smoke else "fresh development only",python=platform.python_version(),
        torch=str(torch.__version__),numpy=np.__version__,threads=1,wall_seconds=time.monotonic()-start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id="BPD-FDN-06",independent_unit="independent fitted model/symbol environment within fixed unary algebra",
            alpha="0.05",scientific_min_effect="0.10",target_effect="0.20",measurement_resolution="1/256",sham_quantile="0.95",sham_confidence="0.95",
            planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,
            pilot=[dict(unit_id=str(r["seed"]),paired_effect=str(r["primary"]),sham_effects=list(map(str,r["shams"]))) for r in roots])
        (a.out/"pilot.json").write_text(json.dumps(spec,indent=2)+"\n")

if __name__=="__main__": main()
