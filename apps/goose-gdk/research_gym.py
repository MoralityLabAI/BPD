"""BPD-GDK-GYM-01: native causal selection under two explicit budgets.

CPU-only, public synthetic development. No held-out dataset, model provider,
checkpoint download, or automatic promotion. Fixed-update results are
deterministic within a runtime; CPU-budget results are hardware-dependent.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import torch
from torch.nn import functional as F
import native_pilots as p

TASKS = ("delayed_xor", "parity", "overwrite", "pointer2")
ARMS = ("uniform", "loss", "head_grad", "bpd_raw", "bpd_net", "shuffled_net")
ROOTS = (911, 1009, 1103, 1201, 1301, 1409, 1511, 1601)
PASS_INDICES = (1, 2, 3)
BATCH = 8
POOL = 256
DEV = 128
SELECT = 128
FIXED_UPDATES = 16
ATOL = 3e-6


class Loop(p.TinyLoop):
    """Same physical parameters at every depth, including OOD continuations."""
    def forward(self, x, trace=False):
        h = x.new_full((len(x), p.H), 0.1)
        states, logits = {}, {}
        for t in range(x.shape[1]):
            h = torch.tanh(self.input(x[:, t]) + self.shared(h))
            states[t] = h.unsqueeze(1)
            logits[t] = self.head(h).unsqueeze(1)
        return (states, logits) if trace else logits[x.shape[1]-1][:, 0]


def task_data(task, seed, n, depth):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, depth, 4, generator=g)
    bits = x > 0
    if task == "delayed_xor":
        y = bits[:, 0, 0] ^ bits[:, -1, 1]
    elif task == "parity":
        y = (bits[:, :, 0].sum(1) % 2).bool()
    elif task == "overwrite":
        x[:, 0, 0] = x[:, 0, 0].abs() + 0.01
        y = x[:, 0, 1] > 0
        for t in range(1, depth):
            y = torch.where(x[:, t, 0] > 0, x[:, t, 1] > 0, y)
    elif task == "pointer2":
        pointer = bits[:, 0, 0].long()
        pointer = bits[:, depth//2, :2].gather(1, pointer[:, None])[:, 0].long()
        y = bits[:, -1, :2].gather(1, pointer[:, None])[:, 0]
    else:
        raise ValueError("unknown task")
    return x, y.long()


def data_digest(x, y):
    return hashlib.sha256(x.contiguous().numpy().tobytes()
                          + y.contiguous().numpy().tobytes()).hexdigest()


def assert_disjoint(splits):
    seen = set()
    for x, _ in splits:
        rows = {v.contiguous().numpy().tobytes() for v in x}
        if len(rows) != len(x) or seen & rows:
            raise ValueError("duplicate or overlapping task examples")
        seen.update(rows)


@torch.no_grad()
def native_loss(model, x, y, head_grad=False):
    states, logits = model.eval()(x, trace=True)
    h = states[3][:, 0]
    z = logits[3][:, 0]
    if not head_grad:
        return F.cross_entropy(z, y, reduction="none")
    # Exact per-example gradient norm for final affine head, including bias.
    residual = z.softmax(-1) - F.one_hot(y, 2)
    return residual.norm(dim=-1) * (h.square().sum(-1) + 1).sqrt()


@torch.no_grad()
def causal_scores(model, x, y, seed, use_sham):
    """Single-pass target and sham edits on identical incoming trajectories.

    Target subtracts a native BPD component write. Sham preserves each
    example's L2 displacement and uses a seeded orthogonal output direction.
    No all-pass dose-equivalence claim, no sphere-rescaling, no learned factors.
    """
    bpd = p.wrap(model)
    clean, parity = p.parity(model, bpd, x)
    wrapper = bpd.wrappers[p.MODULE]
    base = F.cross_entropy(clean.readouts[3][:, 0], y, reduction="none")
    g = torch.Generator().manual_seed(seed)
    raw, null = [], []
    max_error = 0.
    max_target_error = 0.
    max_dose = 0.
    n_forward = 2  # native and instrumented parity
    for c in range(p.C):
        u = wrapper.U[c].detach().float()
        u_unit = u / u.norm().clamp_min(1e-12)
        sham_u = torch.randn(u.shape, generator=g)
        sham_u -= (sham_u @ u_unit) * u_unit
        sham_u = sham_u / sham_u.norm().clamp_min(1e-12)
        for t in PASS_INDICES:
            incoming = clean.module_inputs[p.MODULE][:, t, 0]
            act = incoming @ wrapper.V[:, c]
            target_delta = -act[:, None] * u
            sham_delta = -act[:, None] * u.norm() * sham_u
            dose = target_delta.norm(dim=-1)
            max_dose = max(max_dose, float(dose.max()))
            # Use actual BPD ablation for the target, and record its realized
            # write change against the identical clean affine output.
            realized = []
            def observe(module, args, output):
                if module.calls - 1 == t:
                    if not torch.allclose(args[0], incoming, atol=ATOL, rtol=0):
                        raise ValueError("target incoming state diverged")
                    plain = F.linear(args[0], module.W_target, module.bias)
                    realized.append(output - plain)
            handle = wrapper.register_forward_hook(observe)
            try:
                with bpd.intervene(p.MODULE, c, passes={t}, mode="ablate"):
                    pert = p.capture(bpd, x)
            finally:
                handle.remove()
            n_forward += 1
            if len(realized) != 1:
                raise ValueError("target intervention call count")
            max_target_error = max(max_target_error,
                                   float((realized[0]-target_delta).abs().max()))
            raw.append(F.cross_entropy(pert.readouts[3][:, 0], y, reduction="none") - base)
            if use_sham:
                observed = []
                def add_sham(module, args, output):
                    if module.calls - 1 != t:
                        return output
                    if not torch.allclose(args[0], incoming, atol=ATOL, rtol=0):
                        raise ValueError("sham incoming state diverged")
                    edited = output + sham_delta
                    observed.append((edited-output).norm(dim=-1))
                    return edited
                handle = wrapper.register_forward_hook(add_sham)
                try:
                    sham = p.capture(bpd, x)
                finally:
                    handle.remove()
                n_forward += 1
                if len(observed) != 1:
                    raise ValueError("sham intervention call count")
                max_error = max(max_error, float((observed[0]-realized[0].norm(dim=-1)).abs().max()))
                null.append(F.cross_entropy(sham.readouts[3][:, 0], y,
                                            reduction="none") - base)
    restored = p.capture(bpd, x)
    n_forward += 1
    restore = max(p.delta(clean.boundary_states, restored.boundary_states),
                  p.delta(clean.readouts, restored.readouts))
    if (max(parity, restore, max_error, max_target_error) > ATOL
            or wrapper.intervention is not None):
        raise ValueError("parity, dose or restoration failed")
    raw = torch.stack(raw).mean(0)
    sham = torch.stack(null).mean(0) if use_sham else None
    score = raw-sham if use_sham else raw
    if not torch.isfinite(score).all():
        raise ValueError("nonfinite causal score")
    receipt = {"native_forward_batches": n_forward, "clean_max_abs": parity,
               "restore_max_abs": restore, "target_delta_max_abs_error": max_target_error,
               "matched_dose_max_abs_error": max_error if use_sham else None,
               "max_target_l2_dose": max_dose, "tolerance": ATOL,
               "mean_raw_delta": float(raw.mean()),
               "mean_sham_delta": float(sham.mean()) if use_sham else None,
               "mean_score": float(score.mean())}
    receipt["target_interventions"] = p.C * len(PASS_INDICES)
    receipt["matched_sham_interventions"] = p.C * len(PASS_INDICES) if use_sham else 0
    return score, receipt


def select(model, x, y, arm, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x), generator=g)
    receipt = {"native_forward_batches": 0}
    if arm == "uniform":
        ids = perm[:SELECT]
    else:
        if arm in ("loss", "head_grad"):
            score = native_loss(model, x, y, head_grad=arm == "head_grad")
            receipt["native_forward_batches"] = 1
        else:
            score, receipt = causal_scores(model, x, y, seed+1, arm != "bpd_raw")
            if arm == "shuffled_net":
                score = score[torch.randperm(len(x), generator=g)]
        ids = torch.argsort(score, descending=True, stable=True)[:SELECT]
    # Same positional shuffle for every arm: avoid score-sorted curricula.
    pos = torch.randperm(SELECT, generator=torch.Generator().manual_seed(seed+2))
    ids = ids[pos]
    assert len(torch.unique(ids)) == SELECT
    return ids, receipt


def run_arm(warm, x, y, arm, seed, protocol, budget, eval_sets):
    start = time.process_time()
    wall = time.perf_counter()
    model = copy.deepcopy(warm)
    ids, scoring = select(model, x, y, arm, seed)
    scoring_cpu = time.process_time()-start
    model.train()
    opt_start = time.process_time()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    opt_cpu = time.process_time() - opt_start
    updates = 0
    # CPU budget includes model cloning, candidate scoring, optimizer setup,
    # training. Shared warmup and evaluation are separately accounted.
    last_update_cpu = 0.
    while updates < (FIXED_UPDATES if protocol == "presentations" else 8192):
        if protocol == "cpu" and time.process_time()-start + last_update_cpu >= budget:
            break
        t0 = time.process_time()
        j = (updates * BATCH) % SELECT
        batch = ids[j:j+BATCH]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite fit")
        loss.backward()
        opt.step()
        updates += 1
        last_update_cpu = time.process_time()-t0
    elapsed = time.process_time()-start
    training_wall = time.perf_counter()-wall
    status = ("BUDGET_EXHAUSTED_BEFORE_UPDATE" if protocol == "cpu" and updates == 0
              else "BUDGET_OVERRUN" if protocol == "cpu" and elapsed > budget*1.05
              else "UPDATE_CAP_REACHED" if protocol == "cpu" and updates == 8192
              else "COMPLETE")
    if protocol == "presentations" and updates != FIXED_UPDATES:
        raise ValueError("fixed-update mismatch")
    eval_start = time.process_time()
    results = {str(d): p.evaluate(model, *xy) for d, xy in eval_sets.items()}
    return {"arm": arm, "status": status, "updates": updates,
            "presentations": updates*BATCH, "selection_sha256": p.digest_ids(ids),
            "selected_ids": ids.tolist(),
            "selected_class_counts": [int((y[ids] == label).sum()) for label in (0, 1)],
            "scoring": scoring, "selection_cpu_s": scoring_cpu, "optimizer_setup_cpu_s": opt_cpu,
            "arm_cpu_s": elapsed, "arm_wall_s": training_wall,
            "eval_cpu_s": time.process_time()-eval_start,
            "budget_cpu_s": budget if protocol == "cpu" else None,
            "budget_slack_s": budget-elapsed if protocol == "cpu" else None,
            "evaluation": results}


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode() + b"\x00")
        h.update(str(value.dtype).encode() + b"\x00")
        h.update(json.dumps(list(value.shape)).encode() + b"\x00")
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def cell(task, root, protocol, budget):
    seed = root*100 + 10*TASKS.index(task)
    warm = task_data(task, seed+1, 128, 4)
    pool = task_data(task, seed+2, POOL, 4)
    dev = {d: task_data(task, seed+3+i, DEV, d) for i,d in enumerate((4,8,12))}
    assert_disjoint([warm,pool,*dev.values()])
    torch.manual_seed(root)
    model = Loop()
    start = time.process_time()
    warm_updates = p.fit(model, *warm, torch.arange(len(warm[1])))
    warm_cpu = time.process_time()-start
    g = torch.Generator().manual_seed(seed+9)
    arm_order = [ARMS[i] for i in torch.randperm(len(ARMS), generator=g)]
    results = {arm:run_arm(model,*pool,arm,seed+20,protocol,budget,dev)
               for arm in arm_order}
    return {"task":task,"root":root,"protocol":protocol,
            "warm_updates":warm_updates,"warm_cpu_s":warm_cpu,
            "warmup_sha256":data_digest(*warm), "warm_state_sha256":state_digest(model),
            "pool_sha256":data_digest(*pool),
            "development_sha256":{str(d):data_digest(*v) for d,v in dev.items()},
            "arm_order":arm_order,"arms":results}


def summary(rows):
    # Root-level differences by task and budget, including all failed arms.
    output = {}
    for protocol in sorted({r["protocol"] for r in rows}):
        for task in sorted({r["task"] for r in rows}):
            subset = [r for r in rows if r["protocol"]==protocol and r["task"]==task]
            if not subset:
                continue
            key = protocol+"/"+task
            arms = {}
            for arm in ARMS:
                values = [r["arms"][arm] for r in subset]
                arms[arm] = {"roots":len(values),
                             "statuses":{k:sum(v["status"]==k for v in values)
                                         for k in sorted({v["status"] for v in values})},
                             "mean_cpu_s":sum(v["arm_cpu_s"] for v in values)/len(values),
                             "mean_updates":sum(v["updates"] for v in values)/len(values),
                             "depth_accuracy":{str(d):sum(v["evaluation"][str(d)]["correct"] for v in values)/(DEV*len(values)) for d in (4,8,12)}}
            paired = {}
            for ctrl in ARMS:
                if ctrl=="bpd_net":
                    continue
                pairs = [{"root":r["root"],
                          "valid_budget":all(r["arms"][a]["status"]=="COMPLETE" for a in ("bpd_net",ctrl)),
                          "accuracy_delta":{str(d):(r["arms"]["bpd_net"]["evaluation"][str(d)]["correct"]-r["arms"][ctrl]["evaluation"][str(d)]["correct"])/DEV for d in (4,8,12)},
                          "nll_gain":{str(d):r["arms"][ctrl]["evaluation"][str(d)]["nll"]-r["arms"]["bpd_net"]["evaluation"][str(d)]["nll"] for d in (4,8,12)}} for r in subset]
                paired[ctrl]=pairs
            output[key]={"arms":arms,"paired":paired}
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=("smoke","development"),default="smoke")
    ap.add_argument("--protocol",choices=("presentations","cpu","both"),default="both")
    ap.add_argument("--cpu-s",type=float,default=2.)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if not math.isfinite(a.cpu_s) or not .1<=a.cpu_s<=25:
        ap.error("CPU budget must be between 0.1 and 25 seconds per arm")
    if a.out.exists():
        ap.error("output already exists")
    a.out = a.out.resolve()
    if p.ROOT in (a.out, *a.out.parents):
        ap.error("write outputs outside the source checkout")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root=p.ROOT
    git=lambda *args:subprocess.run(["git",*args],cwd=root,check=True,text=True,
                                     capture_output=True).stdout.strip()
    rev=git("rev-parse","HEAD")
    paths=[Path(__file__).resolve(),Path(p.__file__).resolve()]
    paths += [root/"mechinterp/bpd"/f for f in ("components.py","analysis.py","config.py","nulls.py","losses.py")]
    rel=[x.relative_to(root).as_posix() for x in paths]
    if git("status","--porcelain","--untracked-files=all","--",*rel):
        ap.error("commit or clean source files before executing")
    hashes={k:hashlib.sha256(x.read_bytes()).hexdigest() for k,x in zip(rel,paths)}
    tasks=TASKS if a.mode=="development" else TASKS[:2]
    roots=ROOTS if a.mode=="development" else ROOTS[:1]
    protocols=("presentations","cpu") if a.protocol=="both" else (a.protocol,)
    a.out.mkdir(parents=True)
    rows=[]
    with (a.out/"cells.jsonl").open("x",encoding="utf-8") as fp:
        for task in tasks:
            for r in roots:
                for protocol in protocols:
                    try:
                        v=cell(task,r,protocol,a.cpu_s)
                    except Exception as exc:
                        with (a.out/"failure.json").open("x",encoding="utf-8") as error_file:
                            json.dump({"task":task,"root":r,"protocol":protocol,
                                       "completed_cells":len(rows),"revision":rev,
                                       "error_type":type(exc).__name__,"error":str(exc)},
                                      error_file,sort_keys=True,indent=2)
                        raise
                    rows.append(v)
                    fp.write(json.dumps(v,allow_nan=False,sort_keys=True)+"\n")
                    fp.flush()
                    print(task,r,protocol,flush=True)
    if git("rev-parse","HEAD")!=rev or git("status","--porcelain","--untracked-files=all","--",*rel) or hashes!={k:hashlib.sha256(x.read_bytes()).hexdigest() for k,x in zip(rel,paths)}:
        raise ValueError("source changed")
    manifest={"schema":"bpd.gdk.gym01.v1","scope":"public_synthetic_development",
              "promotion":"PILOT_ONLY","held_out_access":False,"revision":rev,
              "source_sha256":hashes,"cells_sha256":hashlib.sha256((a.out/"cells.jsonl").read_bytes()).hexdigest(),
              "mode":a.mode,"tasks":list(tasks),"roots":list(roots),"protocols":list(protocols),
              "cpu_s_per_arm":a.cpu_s,"arms":list(ARMS),"completed_cells":len(rows),
              "expected_cells":len(tasks)*len(roots)*len(protocols),
              "device":"cpu","threads":1,"torch":str(torch.__version__),"python":platform.python_version(),
              "cpu_budget_scope":"copy, selection, optimizer, training; warmup/eval separate; soft deadline",
              "limitations":["SVD factors, not learned BPD decomposition",
                  "Single-pass equal realized L2 edits, not all-pass equal dose",
                  "Same hidden width and shared weight; toy tasks",
                  "Development roots only, no inferential promotion",
                  "CPU timing is machine-dependent; overrun and zero-update arms are retained"],
              "summary":summary(rows)}
    with (a.out/"summary.json").open("x",encoding="utf-8") as fp:
        json.dump(manifest,fp,allow_nan=False,sort_keys=True,indent=2)
    print(json.dumps({"cells":len(rows),"mode":a.mode,"promotion":"PILOT_ONLY"}))


if __name__=="__main__":
    main()
