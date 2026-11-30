"""Independent stdlib audit of BPD-GDK-GYM-01 receipts. No Torch imports.

Checks exact frozen coverage, source and JSONL hashes, arm ledgers, selected
IDs, budgets, measured intervention errors and depth-wise evaluations.
Bootstrap resamples whole model-root blocks; exploratory, no promotion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys

TASKS = ("delayed_xor", "parity", "overwrite", "pointer2")
ROOTS = (911, 1009, 1103, 1201, 1301, 1409, 1511, 1601)
ARMS = ("uniform", "loss", "head_grad", "bpd_raw", "bpd_net", "shuffled_net")
DEPTHS = ("4", "8", "12")
CONTROLS = tuple(a for a in ARMS if a != "bpd_net")
SOURCE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATHS = {
    "apps/goose-gdk/research_gym.py", "apps/goose-gdk/native_pilots.py",
    *("mechinterp/bpd/" + x for x in (
        "components.py", "analysis.py", "config.py", "nulls.py", "losses.py")),
}
CAUSAL = {"bpd_raw", "bpd_net", "shuffled_net"}
SHAM = {"bpd_net", "shuffled_net"}
TOL = 3e-6
DRAW_COUNT = 4096


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    def bad(value):
        raise ValueError("nonfinite JSON constant " + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hex_digest(value, size=64):
    return isinstance(value, str) and len(value) == size and all(
        c in "0123456789abcdef" for c in value)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def nonnegative(x):
    return number(x) and x >= 0


def integer(x):
    return type(x) is int


def load(path, source_root=SOURCE_ROOT):
    m = parse((path / "summary.json").read_text(encoding="utf-8"))
    raw = (path / "cells.jsonl").read_bytes()
    require(not (path / "failure.json").exists(), "partial failure receipt")
    require(m["schema"] == "bpd.gdk.gym01.v1", "unknown schema")
    require(m["scope"] == "public_synthetic_development" and
            m["promotion"] == "PILOT_ONLY" and m["held_out_access"] is False,
            "scope or promotion violation")
    require(m["device"] == "cpu" and m["threads"] == 1, "device contract")
    require(hex_digest(m["revision"], 40), "invalid revision")
    require(m["cells_sha256"] == sha(raw), "cell ledger hash mismatch")
    require(set(m["source_sha256"]) == SOURCE_PATHS, "source hash coverage")
    for rel, expected in m["source_sha256"].items():
        require(hex_digest(expected) and sha((source_root / rel).read_bytes()) == expected,
                "source bytes mismatch: " + rel)
    if m["mode"] == "development":
        require(m["tasks"] == list(TASKS) and m["roots"] == list(ROOTS),
                "development plan mismatch")
    elif m["mode"] == "smoke":
        require(m["tasks"] == list(TASKS[:2]) and m["roots"] == list(ROOTS[:1]),
                "smoke plan mismatch")
    else:
        raise ValueError("unknown mode")
    require(m["protocols"] in [["cpu"], ["presentations"], ["presentations","cpu"]],
            "protocol plan mismatch")
    require(m["arms"] == list(ARMS) and number(m["cpu_s_per_arm"]) and
            .1 <= m["cpu_s_per_arm"] <= 25, "arm/budget plan mismatch")
    rows = [parse(line) for line in raw.decode("utf-8").splitlines()]
    expected = list(itertools.product(m["tasks"],m["roots"],m["protocols"]))
    actual = [(r["task"],r["root"],r["protocol"]) for r in rows]
    require(actual == expected and m["completed_cells"] == m["expected_cells"] == len(rows),
            "missing, duplicate or reordered cells")
    return m, rows


def audit_arm(arm, v, protocol, budget):
    require(v["arm"] == arm, "arm mismatch")
    require(integer(v["updates"]) and 0 <= v["updates"] <= 8192
            and v["presentations"] == 8 * v["updates"], "presentation count")
    for field in ("selection_cpu_s","optimizer_setup_cpu_s","arm_cpu_s","arm_wall_s","eval_cpu_s"):
        require(nonnegative(v[field]), "invalid time: " + field)
    require(v["selection_cpu_s"] + v["optimizer_setup_cpu_s"] <= v["arm_cpu_s"]+1e-6,
            "selection/setup exceeds arm compute")
    ids = v["selected_ids"]
    require(len(ids) == 128 and all(integer(i) and 0 <= i < 256 for i in ids)
            and len(set(ids)) == 128, "invalid selected IDs")
    require(v["selection_sha256"] == sha(json.dumps(ids,separators=(",",":")).encode()),
            "selection digest mismatch")
    counts = v["selected_class_counts"]
    require(len(counts) == 2 and all(integer(x) and x >= 0 for x in counts)
            and sum(counts) == 128, "invalid class histogram")
    if protocol == "presentations":
        require(v["updates"] == 16 and v["status"] == "COMPLETE"
                and v["budget_cpu_s"] is None and v["budget_slack_s"] is None,
                "fixed presentations mismatch")
    else:
        require(v["budget_cpu_s"] == budget and number(v["budget_slack_s"])
                and abs(v["budget_slack_s"] - (budget-v["arm_cpu_s"])) < 1e-8,
                "CPU budget ledger mismatch")
        expected = ("BUDGET_EXHAUSTED_BEFORE_UPDATE" if v["updates"] == 0 else
                    "BUDGET_OVERRUN" if v["arm_cpu_s"] > budget*1.05 else
                    "UPDATE_CAP_REACHED" if v["updates"] == 8192 else "COMPLETE")
        require(v["status"] == expected, "CPU status mismatch")
    s = v["scoring"]
    expected_batches = 0 if arm == "uniform" else 1 if arm in ("loss","head_grad") else (
        21 if arm in SHAM else 12)
    require(s["native_forward_batches"] == expected_batches, "scoring forward count")
    if arm in CAUSAL:
        require(s["target_interventions"] == 9 and
                s["matched_sham_interventions"] == (9 if arm in SHAM else 0),
                "intervention count")
        require(s["tolerance"] == TOL and nonnegative(s["max_target_l2_dose"]),
                "dose metadata")
        for k in ("clean_max_abs","restore_max_abs","target_delta_max_abs_error"):
            require(nonnegative(s[k]) and s[k] <= TOL, "failed " + k)
        for k in ("mean_raw_delta","mean_score"):
            require(number(s[k]), "nonfinite score")
        if arm in SHAM:
            require(nonnegative(s["matched_dose_max_abs_error"])
                    and s["matched_dose_max_abs_error"] <= TOL
                    and number(s["mean_sham_delta"]), "sham dose mismatch")
            require(abs(s["mean_score"]-(s["mean_raw_delta"]-s["mean_sham_delta"])) < 1e-6,
                    "net score arithmetic")
        else:
            require(s["matched_dose_max_abs_error"] is None and
                    s["mean_sham_delta"] is None
                    and abs(s["mean_score"]-s["mean_raw_delta"]) < 1e-7,
                    "raw score mismatch")
    require(set(v["evaluation"]) == set(DEPTHS), "evaluation depth coverage")
    for d in DEPTHS:
        q = v["evaluation"][d]
        require(integer(q["correct"]) and q["total"] == 128 and 0 <= q["correct"] <= 128
                and nonnegative(q["nll"]), "invalid evaluation outcome")


def audit_rows(m, rows):
    seen = {}
    for row in rows:
        task, root, protocol = row["task"], row["root"], row["protocol"]
        require(row["warm_updates"] == 16 and nonnegative(row["warm_cpu_s"]),
                "warmup ledger mismatch")
        require(set(row["arms"]) == set(ARMS) and sorted(row["arm_order"]) == sorted(ARMS),
                "arm coverage")
        require(set(row["development_sha256"]) == set(DEPTHS), "dev digest coverage")
        digests = [row["warmup_sha256"],row["pool_sha256"],*row["development_sha256"].values()]
        require(all(hex_digest(x) for x in digests) and len(set(digests)) == len(digests)
                and hex_digest(row["warm_state_sha256"]), "split/checkpoint digest")
        for arm in ARMS:
            audit_arm(arm,row["arms"][arm],protocol,m["cpu_s_per_arm"])
        # The net and shuffled arms recompute the identical score vector, before shuffling.
        net, shuffled = (row["arms"][a]["scoring"] for a in ("bpd_net","shuffled_net"))
        for k in ("mean_raw_delta","mean_sham_delta","mean_score"):
            require(abs(net[k]-shuffled[k]) <= 1e-7, "shuffled selector score bank changed")
        fingerprint = (digests,row["warm_state_sha256"],row["arm_order"],
                       {a:row["arms"][a]["selection_sha256"] for a in ARMS})
        key = (task,root)
        if key in seen:
            require(fingerprint == seen[key], "budget protocols differ before training")
        seen[key] = fingerprint
    return {"cells":len(rows),"arms":len(rows)*len(ARMS),"all_source_hashes_match":True,
            "all_treatment_ledgers_pass":True}


def sign_summary(values):
    if not values:
        return None
    n = len(values)
    rng = random.Random(20261201)
    draws = sorted(statistics.mean(rng.choices(values,k=n)) for _ in range(DRAW_COUNT))
    return {"roots":n,"mean":statistics.mean(values),"median":statistics.median(values),
            "positive":sum(x>0 for x in values),"negative":sum(x<0 for x in values),
            "ties":sum(x==0 for x in values),
            "root_bootstrap_95": ([draws[int(.025*DRAW_COUNT)],
                                   draws[min(DRAW_COUNT-1,int(.975*DRAW_COUNT))]] if n>1 else None)}


def paired(rows, protocol, ctrl, depth, metric):
    by_root = defaultdict(list)
    valid = defaultdict(list)
    task_values = defaultdict(list)
    covered = 0
    for row in rows:
        if row["protocol"] != protocol:
            continue
        a, b = (row["arms"][x] for x in ("bpd_net",ctrl))
        av,bv = a["evaluation"][depth],b["evaluation"][depth]
        delta = bv["nll"]-av["nll"] if metric=="nll" else (av["correct"]-bv["correct"])/128
        by_root[row["root"]].append(delta)
        task_values[row["task"]].append(delta)
        if a["status"]==b["status"]=="COMPLETE":
            valid[row["root"]].append(delta)
            covered += 1
    roots = sorted(by_root)
    # Complete root blocks only for valid-budget sensitivity, avoiding partial task weighting.
    valid_roots = [r for r in roots if len(valid[r])==len(by_root[r])]
    return {"all_observed":sign_summary([statistics.mean(by_root[r]) for r in roots]),
            "complete_budget_root_blocks":sign_summary([statistics.mean(valid[r]) for r in valid_roots]),
            "valid_cells":covered,"all_cells":sum(map(len,by_root.values())),
            "by_task":{k:sign_summary(v) for k,v in sorted(task_values.items())}}


def compare_summary(m, rows):
    # Independently reproduce every runner-reported task/arm count and mean.
    require(set(m["summary"]) == {p+"/"+t for p in m["protocols"] for t in m["tasks"]},
            "summary group coverage")
    for protocol, task in itertools.product(m["protocols"],m["tasks"]):
        subset = [r for r in rows if r["protocol"]==protocol and r["task"]==task]
        summary = m["summary"][protocol+"/"+task]
        for arm in ARMS:
            values = [r["arms"][arm] for r in subset]
            v = summary["arms"][arm]
            require(v["roots"] == len(values) and
                    v["statuses"] == dict(Counter(q["status"] for q in values)),
                    "summary status/count discrepancy")
            for key, actual in (
                ("mean_cpu_s",statistics.mean(q["arm_cpu_s"] for q in values)),
                ("mean_updates",statistics.mean(q["updates"] for q in values))):
                require(abs(v[key]-actual)<1e-8,"summary "+key)
            for d in DEPTHS:
                correct=sum(q["evaluation"][d]["correct"] for q in values)
                require(abs(v["depth_accuracy"][d]-correct/(128*len(values)))<1e-10,
                        "summary accuracy")
        for ctrl in CONTROLS:
            pairs=summary["paired"][ctrl]
            require(len(pairs)==len(subset),"paired row count")
            for row,pair in zip(subset,pairs):
                a,b=(row["arms"][k] for k in ("bpd_net",ctrl))
                require(pair["root"]==row["root"] and
                        pair["valid_budget"]==(a["status"]==b["status"]=="COMPLETE"),
                        "paired root/status")
                for d in DEPTHS:
                    av,bv=a["evaluation"][d],b["evaluation"][d]
                    require(abs(pair["accuracy_delta"][d]-(av["correct"]-bv["correct"])/128)<1e-10,
                            "paired accuracy discrepancy")
                    require(abs(pair["nll_gain"][d]-(bv["nll"]-av["nll"]))<1e-10,
                            "paired NLL discrepancy")


def report(m,rows):
    coverage=audit_rows(m,rows)
    compare_summary(m,rows)
    result={}
    for protocol in m["protocols"]:
        subset=[r for r in rows if r["protocol"]==protocol]
        result[protocol]={"comparisons":{ctrl:{d:{metric:paired(rows,protocol,ctrl,d,metric)
                   for metric in ("nll","accuracy")} for d in DEPTHS} for ctrl in CONTROLS},
            "compute":{arm:{"statuses":dict(Counter(r["arms"][arm]["status"] for r in subset)),
                "mean_arm_cpu_s":statistics.mean(r["arms"][arm]["arm_cpu_s"] for r in subset),
                "mean_selection_cpu_s":statistics.mean(r["arms"][arm]["selection_cpu_s"] for r in subset),
                "mean_updates":statistics.mean(r["arms"][arm]["updates"] for r in subset),
                "total_presentations":sum(r["arms"][arm]["presentations"] for r in subset),
                "mean_selected_class1_fraction":statistics.mean(
                    r["arms"][arm]["selected_class_counts"][1]/128 for r in subset),
                "mean_selection_jaccard_vs_net":statistics.mean(
                    len(set(r["arms"][arm]["selected_ids"]) & set(r["arms"]["bpd_net"]["selected_ids"]))/
                    len(set(r["arms"][arm]["selected_ids"]) | set(r["arms"]["bpd_net"]["selected_ids"]))
                    for r in subset)} for arm in ARMS}}
    primary=result.get("cpu",{}).get("comparisons",{}).get("head_grad",{}).get("4",{}).get("nll")
    return {"schema":"bpd.gdk.gym01.audit.v1","revision":m["revision"],
            "cells_sha256":m["cells_sha256"],"audit_source_sha256":sha(Path(__file__).read_bytes()),
            "coverage":coverage,"mode":m["mode"],"promotion":"PILOT_ONLY",
            "primary_exploratory_endpoint":primary,"protocols":result,
            "bootstrap":{"draws":DRAW_COUNT,"unit":"whole model-root block with tasks averaged",
                         "seed":20261201,"interval":"percentile; descriptive, not a promotion gate"},
            "limitations":["Receipt and source integrity checks are not independent numerical reruns.",
                "Class counts are ledger-reported; task generator reconstruction is a separate audit.",
                "CPU budget is soft and runtime-dependent. Include all observed outcomes and valid-block sensitivity."]}


def fixed_fingerprint(rows):
    # Keep all fixed-update numerical fields; discard elapsed time fields only.
    def strip(v):
        if isinstance(v,dict):
            return {k:strip(x) for k,x in v.items() if not k.endswith("_s")}
        if isinstance(v,list):
            return [strip(x) for x in v]
        return v
    return strip([r for r in rows if r["protocol"]=="presentations"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--compare-fixed",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    m,rows=load(args.run)
    result=report(m,rows)
    if args.compare_fixed:
        other,again=load(args.compare_fixed)
        audit_rows(other,again)
        require(m["revision"]==other["revision"] and m["source_sha256"]==other["source_sha256"],
                "repeat source mismatch")
        fixed=fixed_fingerprint(rows)
        require(bool(fixed) and fixed==fixed_fingerprint(again), "fixed repeat numerical mismatch")
        result["fixed_repeat"]="PASS"
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
    print(json.dumps({"coverage":result["coverage"],"primary":result["primary_exploratory_endpoint"],
                      "fixed_repeat":result.get("fixed_repeat"),"promotion":"PILOT_ONLY"},
                     sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
