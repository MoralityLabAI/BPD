"""Execute the pinned SGD-03 development protocol and retain every bounded attempt."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, process_time

STARTED = monotonic(), process_time()
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", BPD_SGD03_WORKER="bounded")

import numpy as np

from mechinterp.bpd.experiments.bpd_sgd_01.windows_worker import run
from mechinterp.bpd.experiments.bpd_sgd_02.design import digest_file, pairs, read_json, write_json

from .protocol import ALLOCATIONS, ARMS, FITS, assess, physical_edits
from .roster import make_roster, select_assessment

EXPERIMENT = Path(__file__).resolve().parent
PARENT = EXPERIMENT.with_name("bpd_sgd_02")
MODULE = "mechinterp.bpd.experiments.bpd_sgd_03"
REGISTRATION = "08bc61cfad521ad2e92ec68924ab1120deec7d32"
PARENT_COMMIT = "a212ae9e6008e1f59b5961aabf57d00f03d4c8ef"
BASES = {
    270301207: (270201207, "090eb039079d221734fce7a2f5f5936f1eeab942c8031e60781411d8e2674aa0"),
    270302207: (270202207, "7ba4f4750d2e94d5aead7f2ee58c7ebb3ec7716747164597e49637fe2bcba6ec"),
}


def verify_inputs(checkpoint, factors):
    def checked(path, expected):
        if digest_file(path) != expected:
            raise ValueError(f"provenance mismatch for {path.name}")
        return expected

    draft = f"{REGISTRATION}:mechinterp/bpd/experiments/bpd_sgd_03/README.md"
    draft_bytes = subprocess.check_output(["git", "show", draft])
    prior = read_json(PARENT / "receipts/provenance.json")
    first = EXPERIMENT.with_name("bpd_sgd_01")
    inherited = {
        "checkpoint": checked(checkpoint, prior["checkpoint_sha256"]),
        "factors": checked(factors, prior["factors_sha256"]),
        "trm": checked(EXPERIMENT.parents[2] / "loopscope02/scripts/trm_sudoku.py", prior["trm_source_sha256"]),
    }
    for name in ("native.py", "readouts.py", "windows_worker.py"):
        inherited["sgd01/" + name] = checked(first / name, prior["parent_source_sha256"][name])
    for name in ("parity.json", "upstream-parity.json"):
        path = first / "receipts" / name
        field = "parent_zero_hook_receipt" if name == "parity.json" else "parent_upstream_parity_receipt"
        inherited[name] = checked(path, prior[field])
        if not read_json(path)["passed"]:
            raise ValueError("parent parity failed")
    prior_sources = read_json(PARENT / "receipts/source-fingerprints.json")
    for name in ("native.py", "subspace.py", "design.py"):
        data = (PARENT / name).read_bytes().replace(b"\r\n", b"\n")
        actual = hashlib.sha256(data).hexdigest()
        if actual != prior_sources[name]["repository_lf_sha256"]:
            raise ValueError(f"SGD-02 source mismatch for {name}")
        inherited["sgd02/" + name] = actual
    bases = {}
    for seed, (old, expected) in BASES.items():
        archive = PARENT / "receipts" / f"fit-{old}/directions.npz"
        checked(archive, expected)
        with np.load(archive, allow_pickle=False) as data:
            e = data["basis"]
        if e.shape != (512 * 512, 8) or not np.isfinite(e).all() or not np.allclose(
            e.T @ e, np.eye(8), atol=1e-10, rtol=0,
        ):
            raise ValueError(f"invalid inherited basis for {seed}")
        bases[seed] = e
    source = {p.name: digest_file(p) for p in sorted(EXPERIMENT.glob("*.py"))}
    return bases, {
        "draft_commit": REGISTRATION, "draft_sha256": hashlib.sha256(draft_bytes).hexdigest(),
        "parent_commit": PARENT_COMMIT, "artifact_and_parent_source_sha256": inherited,
        "source_sha256": source, "inherited_bases": {s: {"seed": old, "archive_sha256": h}
                                                    for s, (old, h) in BASES.items()},
    }


class Pilot:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=False)
        self.workers = self.out / "workers"
        self.workers.mkdir()
        self.ledger = []
        self.remaining = ALLOCATIONS.copy()

    def launch(self, name, bucket, spec):
        if self.remaining[bucket] <= 0 or len(self.ledger) >= 32:
            raise ValueError(f"worker allocation exceeded for {bucket}")
        self.remaining[bucket] -= 1
        dest = self.workers / name
        dest.mkdir()
        job = dest / "job.json"
        write_json(job, spec)
        entry = {"worker": name, "bucket": bucket, "stage": spec["stage"], "job_sha256": digest_file(job),
                 "index": len(self.ledger) + 1, "status": "admitted"}
        self.ledger.append(entry)
        write_json(self.out / "ledger.json", self.ledger)
        try:
            receipt = run([sys.executable, "-m", f"{MODULE}.native", "--checkpoint", str(self.args.checkpoint),
                           "--factors", str(self.args.factors), "--job", str(job), "--results", str(dest)])
        except (OSError, RuntimeError, ValueError) as error:
            receipt = {"exit_code": 125, "enforcement_error": str(error)}
        write_json(dest / "resources.json", receipt)
        entry.update(
            status="passed" if receipt["exit_code"] == 0 and (dest / "worker.json").is_file() else "failed",
            exit_code=receipt["exit_code"], timed_out=receipt.get("timed_out", False),
            completed_units=len(list(dest.glob("unit-*.json"))),
            cpu_seconds=receipt.get("cpu_seconds", 0), wall_seconds=receipt.get("elapsed_seconds", 0),
            peak_commit_bytes=receipt.get("peak_job_commit_bytes", 0),
        )
        write_json(self.out / "ledger.json", self.ledger)
        print(entry["index"], name, entry["status"], entry["completed_units"], entry["wall_seconds"], flush=True)
        if "enforcement_error" in receipt:
            raise RuntimeError(receipt["enforcement_error"])
        return dest, entry["status"] == "passed"

    def screen(self, candidates):
        complete = {}
        for i in range(0, len(candidates), 8):
            batch = [r for r in candidates[i:i+8] if "failure" not in r]
            dest, _ = self.launch(f"screen-{i//8}", "screen", {"stage": "screen", "pairs": pairs(batch)})
            error = read_json(dest / "error.json")
            if error:
                raise RuntimeError(f"screen worker failed: {error['reason']}")
            for path in sorted(dest.glob("unit-*.json")):
                for row in read_json(path):
                    if max(row["parity_max_abs_by_visit"]) > 1e-5:
                        raise RuntimeError("screening zero-edit parity failure")
                    complete[row["id"]] = row
        if not complete:
            raise RuntimeError("no roots passed screening parity")
        write_json(self.out / "screen-summary.json", {
            "scored": len(complete), "missing": [r["id"] for r in candidates if r["id"] not in complete],
            "wrong": sum(not r["correct"] for r in complete.values()),
            "clean": sum(r["correct"] for r in complete.values()),
            "max_abs_parity": max(max(r["parity_max_abs_by_visit"]) for r in complete.values()),
        })
        return complete

    def fit(self, seed, rows, basis):
        dest = self.out / f"fit-{seed}"
        dest.mkdir()
        fit_receipts, gradients, reserve = [], [], True
        for i, root in enumerate(rows):
            if "failure" in root:
                continue
            spec = {"stage": "fit", "root": root, "fit_seed": seed}
            worker, ok = self.launch(f"fit-{seed}-{i}", "fit", spec)
            if not ok and reserve:
                reserve = False
                worker, ok = self.launch(f"fit-reserve-{seed}-{i}", "fit_reserve", spec | {"remat": True})
            if ok:
                m = read_json(worker / "gradient.json")
                p = worker / "gradient.npy"
                if digest_file(p) != m["gradient_sha256"] or m["root"] != root["id"] or m["visit"] != 42:
                    raise ValueError("fit gradient receipt mismatch")
                fit_receipts.append(m)
                gradients.append(np.load(p, allow_pickle=False))
        if len(gradients) != 3:
            result = {"available": False, "fit_seed": seed, "received_gradients": fit_receipts}
            write_json(dest / "fit.json", result)
            return result
        weight_norm = fit_receipts[0]["weight_norm"]
        if any(m["weight_norm"] != weight_norm for m in fit_receipts):
            raise ValueError("different frozen weights across fit roots")
        g = np.mean(gradients, axis=0, dtype=np.float64)
        dose = 0.005 * weight_norm
        vectors, norm, projected, angle = physical_edits(basis, g, dose)
        edits = {"edit_" + a: v.astype(np.float32) for a, v in vectors.items() if v is not None}
        arrays = dest / "directions.npz"
        np.savez_compressed(arrays, mean_gradient=g, **edits)
        result = {
            "available": True, "fit_seed": seed, "fit_roots": fit_receipts,
            "directions_sha256": digest_file(arrays), "weight_norm": weight_norm,
            "gradient_norm": norm, "projected_gradient_norm": projected, "angle_degrees": angle,
            "arms": {a: {"available": vectors[a] is not None, "dose": 0 if a == "no_op" else dose,
                         "first_order_loss_change": float(g @ edits["edit_" + a].astype(np.float64))
                         if vectors[a] is not None else None} for a in ARMS},
        }
        write_json(dest / "fit.json", result)
        return result

    def audit(self, seed, fit, root):
        both = ("full_site", "enriched")
        if not fit["available"] or "failure" in root or any(not fit["arms"][a]["available"] for a in both):
            return {"passed": False, "missing": list(both), "arms": {}}
        spec = {"stage": "audit", "fit_seed": seed, "root": root, "arms": list(both),
                "construction": f"../../fit-{seed}/directions.npz", "construction_sha256": fit["directions_sha256"]}
        dest, _ = self.launch(f"audit-{seed}", "audit", spec)
        records = {r["arm"]: r for r in [read_json(p) for p in dest.glob("unit-*.json")]}
        missing = [a for a in both if a not in records]
        if missing and self.remaining["reserve"]:
            retry = spec | {"arms": missing}
            gradient_data = read_json(dest / "gradient.json")
            if gradient_data:
                retry.update(gradient=f"../{dest.name}/gradient.npy",
                             gradient_sha256=gradient_data["gradient_sha256"])
            else:
                retry["remat"] = True
            recovery, _ = self.launch(f"audit-reserve-{seed}", "reserve", retry)
            for path in recovery.glob("unit-*.json"):
                row = read_json(path)
                records[row["arm"]] = row
        return {
            "passed": all(records.get(a, {}).get("passed", False) for a in both),
            "missing": [a for a in both if a not in records], "arms": records,
        }

    def score(self, freeze, roots, clean, fits, tasks):
        def score_shard(name, bucket, seed, work):
            ids = sorted({rid for item in work for rid in item["roots"]})
            dest, _ = self.launch(name, bucket, {
                "stage": "score", "fit_seed": seed, "tasks": work, "roots": {rid: roots[rid] for rid in ids},
                "clean": {rid: clean[roots[rid]["screen_id"]] for rid in ids},
                "freeze": "../../assessment-freeze.json", "freeze_sha256": digest_file(freeze),
                "construction": f"../../fit-{seed}/directions.npz",
                "construction_sha256": fits[seed]["directions_sha256"],
            })
            rows = [read_json(p) for p in sorted(dest.glob("unit-*.json"))]
            completed = {r["task_id"] for r in rows}
            results.extend(rows)
            return [task for task in work if task["task_id"] not in completed]

        results, unfinished = [], {s: [] for s in FITS}
        for seed in FITS:
            for i in range(6):
                batch = tasks[seed][i::6]
                if batch:
                    unfinished[seed].extend(score_shard(f"score-{seed}-{i}", "score", seed, batch))
        reserve_id = 0
        while any(unfinished.values()) and self.remaining["reserve"]:
            seed = max(FITS, key=lambda s: len(unfinished[s]))
            batch, unfinished[seed] = unfinished[seed][:4], unfinished[seed][4:]
            unfinished[seed].extend(score_shard(f"score-reserve-{reserve_id}", "reserve", seed, batch))
            reserve_id += 1
        return results, unfinished

    def execute(self):
        bases, provenance = verify_inputs(self.args.checkpoint, self.args.factors)
        write_json(self.out / "provenance.json", provenance)
        roster = make_roster(EXPERIMENT)
        write_json(self.out / "roots.json", roster)
        clean = self.screen(roster["screen"])
        fits = {s: self.fit(s, roster["fit"][str(s)], bases[s]) for s in FITS}
        audit = {s: self.audit(s, fits[s], root) for s, root in zip(FITS, roster["audit"])}
        write_json(self.out / "audits.json", audit)
        assessment = select_assessment(roster["screen"], clean)
        by_id = {r["evaluation_id"]: r for r in roster["screen"]}
        roots = {r["id"]: by_id[r["id"]] | r for r in assessment}
        tasks = {
            s: [{"task_id": f"{s}-{i:02}-{arm}", "arm": arm, "sign": 1,
                 "roots": [r["id"] for r in group], "expected_dose": fit["arms"][arm]["dose"]}
                for i, group in enumerate(pairs(assessment)) for arm in ARMS
                if fit["available"] and fit["arms"][arm]["available"]]
            for s, fit in fits.items()
        }
        freeze = self.out / "assessment-freeze.json"
        source_now = {p.name: digest_file(p) for p in sorted(EXPERIMENT.glob("*.py"))}
        if source_now != provenance["source_sha256"]:
            raise ValueError("experiment source changed before assessment freeze")
        write_json(freeze, {
            "roots": assessment, "roots_sha256": digest_file(self.out / "roots.json"),
            "fits": fits, "scoring": tasks, "source_sha256": source_now,
            "screen_sha256": {p.relative_to(self.out).as_posix(): digest_file(p)
                              for p in sorted(self.workers.glob("screen-*/unit-*.json"))},
        })
        units, unfinished = self.score(freeze, roots, clean, fits, tasks)
        analysis = assess(assessment, units, {s: a["passed"] for s, a in audit.items()})
        analysis.update(unfinished=unfinished, freeze_sha256=digest_file(freeze),
                        evalmath={"performed": False, "reason": "requires separate matched-sham calibration"},
                        confirmation_workers=0)
        write_json(self.out / "analysis.json", analysis)
        print("Enrichment:", analysis["advance_enrichment"], "Full site:", analysis["full_site_viable"], flush=True)

    def account(self):
        parent_cpu = process_time() - STARTED[1]
        worker_cpu = sum(r.get("cpu_seconds", 0) for r in self.ledger)
        write_json(self.out / "resources.json", {
            "workers": len(self.ledger), "allowance": ALLOCATIONS,
            "used": {k: ALLOCATIONS[k] - self.remaining[k] for k in ALLOCATIONS},
            "confirmation_workers": 0, "worker_cpu_seconds": worker_cpu, "parent_cpu_seconds": parent_cpu,
            "total_measured_cpu_seconds": worker_cpu + parent_cpu, "parent_wall_seconds": monotonic() - STARTED[0],
            "total_worker_wall_seconds": sum(r.get("wall_seconds", 0) for r in self.ledger),
            "peak_worker_commit_bytes": max((r.get("peak_commit_bytes", 0) for r in self.ledger), default=0),
            "deadline_seconds": 25, "memory_limit_bytes": 6 * 1024**3,
            "time_limit_terminations": sum(r.get("timed_out", False) for r in self.ledger),
            "accounting_scope": "Windows job CPU plus controller and roster CPU; excludes interpreter bootstrap",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    pilot = Pilot(parser.parse_args())
    try:
        pilot.execute()
    except Exception as error:
        write_json(pilot.out / "failure.json", {"type": type(error).__name__, "reason": str(error)})
        raise
    finally:
        pilot.account()


if __name__ == "__main__":
    main()
