"""Execute the registered SGD-02 experiment within the 32-worker ceiling."""

import argparse
import os
import sys
from pathlib import Path
from time import monotonic, process_time

PARENT_STARTED = monotonic(), process_time()
for thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_env] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", BPD_SGD02_WORKER="bounded")

from mechinterp.bpd.experiments.bpd_sgd_01.windows_worker import run

from .design import (
    ARMS, FIT_SEEDS, SCREEN_CLUES, allocate, choose_assessment, digest_file, digest_text,
    make_roster, pairs, previous_contamination, read_json, write_json,
)
from .fit_audit import audit_fit, freeze_fit
from .outcomes import assess

MODULE = "mechinterp.bpd.experiments.bpd_sgd_02"
EXPERIMENT = Path(__file__).resolve().parent
PARENT = EXPERIMENT.with_name("bpd_sgd_01")
PINS = {
    "registration": "3b926886ba8659e506ef44611c436046c6cfd7cd",
    "parent_commit": "6e9a6fe4c152cf24588edce3a38e5e3a5ae9a485",
}
CAP = {"curvature": 8, "repair": 24}


def verify_inputs(checkpoint, factors):
    provenance = read_json(PARENT / "receipts/provenance.json")
    checkpoint_sha, factors_sha = digest_file(checkpoint), digest_file(factors)
    if checkpoint_sha != provenance["checkpoint"]["sha256"] or factors_sha != provenance["factors"]["sha256"]:
        raise ValueError("checkpoint or factors SHA-256 mismatch")
    prior = {name: digest_file(PARENT / name) for name in ("native.py", "readouts.py", "windows_worker.py")}
    for name, observed in prior.items():
        if observed != provenance["working_source_sha256"][name]:
            raise ValueError(f"SGD-01 source differs from the verified archive: {name}")
    if not read_json(PARENT / "receipts/parity.json")["passed"] or not read_json(PARENT / "receipts/upstream-parity.json")["passed"]:
        raise ValueError("parent native parity unverified")
    model_source = EXPERIMENT.parents[2] / "loopscope02/scripts/trm_sudoku.py"
    return PINS | {
        "checkpoint_sha256": checkpoint_sha, "factors_sha256": factors_sha,
        "parent_source_sha256": prior, "trm_source_sha256": digest_file(model_source),
        "parent_zero_hook_receipt": digest_file(PARENT / "receipts/parity.json"),
        "parent_upstream_parity_receipt": digest_file(PARENT / "receipts/upstream-parity.json"),
        "source_sha256": {p.name: digest_file(p) for p in sorted(EXPERIMENT.glob("*.py"))},
        "confirmation_workers": 0,
    }


def validate_roster(roster):
    fit = [r for seed in FIT_SEEDS for r in roster["fit_roots"][str(seed)]]
    screen, audits = roster["screening"], roster["audit_roots"]
    if len(fit) != 4 or len(audits) != 2 or tuple(b["clues"] for b in screen) != SCREEN_CLUES:
        raise ValueError("roster does not match the predeclared design")
    ids, questions, solutions = previous_contamination(PARENT / "receipts")
    for row in [*fit, *audits, *screen]:
        if "failure" in row:
            if row in fit or row in audits:
                raise ValueError("mandatory construction or audit root could not be generated")
            continue
        i, q, s = row["id"], row["question_sha256"], row["solution_sha256"]
        if i in ids or q in questions or s in solutions:
            raise ValueError(f"overlapping roster root: {i}")
        if digest_text(row["question"]) != q or digest_text(row["solution"]) != s:
            raise ValueError(f"invalid roster fingerprint: {i}")
        ids.add(i)
        questions.add(q)
        solutions.add(s)


class Pilot:
    def __init__(self, arguments):
        self.args = arguments
        self.out = arguments.out
        self.out.mkdir(parents=True, exist_ok=False)
        self.jobs = self.out / "workers"
        self.jobs.mkdir()
        self.entries = []

    def limit_left(self, bucket):
        return CAP[bucket] - sum(r["bucket"] == bucket for r in self.entries)

    def launch(self, label, bucket, job):
        if self.limit_left(bucket) <= 0 or len(self.entries) >= 32:
            raise RuntimeError(f"Registered worker cap reached: {bucket}")
        directory = self.jobs / label
        directory.mkdir()
        specification = directory / "job.json"
        write_json(specification, job)
        entry = {
            "index": len(self.entries) + 1, "worker": label, "bucket": bucket, "stage": job["stage"],
            "job_sha256": digest_file(specification), "status": "admitted",
        }
        self.entries.append(entry)
        write_json(self.out / "ledger.json", self.entries)
        try:
            resources = run([
                sys.executable, "-m", f"{MODULE}.native", "--checkpoint", str(self.args.checkpoint),
                "--factors", str(self.args.factors), "--job", str(specification), "--results", str(directory),
            ])
        except (OSError, ValueError, RuntimeError) as error:
            resources = {"exit_code": 125, "enforcement_error": str(error)}
        write_json(directory / "resources.json", resources)
        done = len(list(directory.glob("unit-*.json")))
        status = "passed" if resources["exit_code"] == 0 else "failed"
        if resources["exit_code"] == 0 and not (directory / "worker.json").is_file():
            status = "missing_worker_receipt"
        entry.update(status=status, exit_code=resources["exit_code"], completed_units=done,
                     timed_out=resources.get("timed_out", False),
                     worker_commit_bytes=resources.get("peak_job_commit_bytes"),
                     worker_wall_seconds=resources.get("elapsed_seconds"),
                     worker_cpu_seconds=resources.get("cpu_seconds"))
        write_json(self.out / "ledger.json", self.entries)
        print(entry["index"], label, entry["status"], "units", done,
              "wall", entry["worker_wall_seconds"], flush=True)
        if "enforcement_error" in resources:
            raise RuntimeError(resources["enforcement_error"])
        return directory, status == "passed"

    def screen(self, roster):
        clean = {}
        for begin in range(0, len(roster), 8):
            group = [r for r in roster[begin:begin + 8] if "failure" not in r]
            directory, passed = self.launch(f"screen-{begin // 8}", "repair",
                                            {"stage": "screen", "pairs": pairs(group)})
            if read_json(directory / "error.json"):
                raise RuntimeError("screening worker failed; check its parity and error receipts")
            for file in sorted(directory.glob("unit-*.json")):
                for row in read_json(file):
                    if max(row["parity_max_abs_by_visit"]) > 1e-5:
                        raise RuntimeError(f"screened-root native parity failed: {row['id']}")
                    clean[row["id"]] = row
            if not passed and not (directory / "resources.json").is_file():
                raise RuntimeError("missing screening supervisor receipt")
        screening = {
            "scored": len(clean), "unscreened": [r["id"] for r in roster if r["id"] not in clean],
            "baseline_wrong": sum(not row["correct"] for row in clean.values()),
            "baseline_correct": sum(row["correct"] for row in clean.values()),
            "parity_max_abs": max((max(r["parity_max_abs_by_visit"]) for r in clean.values()), default=None),
        }
        write_json(self.out / "screen-summary.json", screening)
        if not clean:
            raise RuntimeError("screened-root native parity evidence unavailable")
        return clean

    def construction(self, roster):
        audited, fits = [], {}
        for j, seed in enumerate(FIT_SEEDS):
            destination = self.out / f"fit-{seed}"
            destination.mkdir()
            paths = []
            for i, row in enumerate(roster["fit_roots"][str(seed)]):
                spec = {"stage": "fit", "root": row, "fit_seed": seed, "save_controls": i == 0}
                if i == 1:
                    spec.update(controls=f"../fit-{j}-0/controls.npz",
                                controls_sha256=digest_file(paths[0] / "controls.npz"))
                result, passed = self.launch(f"fit-{j}-{i}", "curvature", spec)
                if not passed:
                    raise RuntimeError(f"Native fit worker failed: {result.name}")
                paths.append(result)
            fits[seed] = lock = freeze_fit(paths, destination)
            blocks, passed = [], []
            for n in range(2):
                result, ok = self.launch(f"audit-{j}-{n}", "curvature", {
                    "stage": "audit", "fit_seed": seed, "root": roster["audit_roots"][j],
                    "block_start": n * 4, "block_stop": (n + 1) * 4,
                    "construction": f"../../fit-{seed}/directions.npz",
                    "construction_sha256": lock["directions_sha256"],
                })
                blocks.append(result)
                passed.append(ok)
            if all(passed):
                audited.append(audit_fit(blocks, paths[0] / "controls.npz", lock, destination))
            else:
                write_json(destination / "audit.json", {"closure_passed": False, "missing_blocks": [
                    p.name for p, ok in zip(blocks, passed) if not ok
                ]})
        return fits, audited

    def score(self, evaluation, clean, fits, frozen):
        results, retries = [], {}
        # Only frozen root and arm assignments enter workers. Timing-based retries
        # can reschedule missing units within the reserved repair-side slots.
        def launch(seed, label, tasks):
            ids = {rid for task in tasks for rid in task["roots"]}
            group = {rid: evaluation[rid] for rid in sorted(ids)}
            directory, _ = self.launch(label, "repair", {
                "stage": "score", "fit_seed": seed, "tasks": tasks, "roots": group,
                "clean": {rid: clean[evaluation[rid]["screen_id"]] for rid in group},
                "freeze": "../../assessment-freeze.json", "freeze_sha256": digest_file(frozen),
                "construction": f"../../fit-{seed}/directions.npz",
                "construction_sha256": fits[seed]["directions_sha256"],
            })
            seen = set()
            for path in sorted(directory.glob("unit-*.json")):
                outcome = read_json(path)
                results.append(outcome)
                seen.add(outcome["task_id"])
            return [task for task in tasks if task["task_id"] not in seen]

        plan = read_json(frozen)["scoring_units"]
        for j, seed in enumerate(FIT_SEEDS):
            retries[seed] = []
            for n, shard in enumerate(allocate(plan[str(seed)])):
                retries[seed].extend(launch(seed, f"score-{j}-{n:02}", shard))
        index = 0
        while any(retries.values()) and self.limit_left("repair") > 0:
            seed = max(FIT_SEEDS, key=lambda s: len(retries[s]))
            chunk, retries[seed] = retries[seed][:10], retries[seed][10:]
            retries[seed].extend(launch(seed, f"reserve-{index}", chunk))
            index += 1
        return results, retries

    def execute(self):
        provenance = verify_inputs(self.args.checkpoint, self.args.factors)
        write_json(self.out / "provenance.json", provenance)
        measured_roster = monotonic(), process_time()
        if self.args.prepared_roster:
            roster = read_json(self.args.prepared_roster)
            prep = read_json(self.args.prepared_roster.with_name("roster.resources.json"))
            if prep:
                write_json(self.out / "roster-preparation.resources.json", prep)
        else:
            roster = make_roster(PARENT / "receipts")
        # JSON keys are made stable whether the same process generated the roster or loaded it.
        roster["fit_roots"] = {str(k): v for k, v in roster["fit_roots"].items()}
        validate_roster(roster)
        write_json(self.out / "roots.json", roster)
        write_json(self.out / "roster-admission.resources.json", {
            "parent_cpu_seconds": process_time() - measured_roster[1],
            "elapsed_seconds": monotonic() - measured_roster[0],
        })
        baseline = self.screen(roster["screening"])
        fits, audits = self.construction(roster)
        admitted = choose_assessment(roster["screening"], baseline)
        by_id = {r["evaluation_id"]: r for r in roster["screening"]}
        evaluation = {
            r["id"]: {**by_id[r["id"]], **r} for r in admitted
        }
        task_plan = {}
        for seed in FIT_SEEDS:
            task_plan[seed] = [
                {"task_id": f"{seed}-{j:02}-{arm}-{sign}", "arm": arm, "sign": sign,
                 "roots": [r["id"] for r in root_pair], "expected_dose": arm_info["expected_dose"]}
                for j, root_pair in enumerate(pairs(admitted))
                for arm, arm_info in fits[seed]["arms"].items() if arm_info["available"]
                for sign in (1, -1)
            ]
        frozen = self.out / "assessment-freeze.json"
        source_now = {p.name: digest_file(p) for p in sorted(EXPERIMENT.glob("*.py"))}
        if provenance["source_sha256"] != source_now:
            raise RuntimeError("source changed before scoring")
        write_json(frozen, {
            "roots": admitted, "roots_sha256": digest_file(self.out / "roots.json"),
            "clean_scan_sha256": {p.parent.name + "/" + p.name: digest_file(p)
                                   for p in sorted(self.jobs.glob("screen-*/unit-*.json"))},
            "fits": fits, "source_sha256": source_now, "scoring_units": task_plan,
            "primary": "expanded vs raw_rankmatched, signed +1",
            "specificity_rule": "expanded must beat full-site gradient by paired repair counts on each fit",
        })
        units, unscored = self.score(evaluation, baseline, fits, frozen)
        outcome = assess(admitted, units, audits, {seed: fits[seed]["arms"] for seed in FIT_SEEDS})
        outcome.update(
            assessment_freeze_sha256=digest_file(frozen), unscored_tasks=unscored,
            evalmath={"required_by_gate": outcome["advance"], "performed": False,
                      "reason": "requires separate sham calibration" if outcome["advance"] else "advancement criteria failed"},
        )
        write_json(self.out / "analysis.json", outcome)
        return outcome

    def account(self):
        prep = read_json(self.out / "roster-preparation.resources.json") or {}
        native_cpu = sum(e["worker_cpu_seconds"] or 0 for e in self.entries)
        parent_cpu = process_time() - PARENT_STARTED[1]
        prep_cpu = prep.get("parent_cpu_seconds", 0)
        write_json(self.out / "resources.json", {
            "native_worker_limit": sum(CAP.values()), "caps": CAP,
            "workers": len(self.entries), "workers_by_bucket": {k: CAP[k] - self.limit_left(k) for k in CAP},
            "confirmation_workers": 0, "native_cpu_seconds": native_cpu,
            "worker_elapsed_total_seconds": sum(e["worker_wall_seconds"] or 0 for e in self.entries),
            "parent_cpu_seconds": parent_cpu, "separate_roster_preparation_cpu_seconds": prep_cpu,
            "total_measured_cpu_seconds": native_cpu + parent_cpu + prep_cpu,
            "parent_wall_seconds": monotonic() - PARENT_STARTED[0],
            "peak_worker_commit_bytes": max((e["worker_commit_bytes"] or 0 for e in self.entries), default=0),
            "worker_deadline_seconds": 25, "worker_commit_limit_bytes": 6 * 1024**3,
            "time_limit_terminations": sum(e["timed_out"] for e in self.entries),
            "scope": "Windows worker job CPU and parent preparation/execution CPU; shell and interpreter bootstrap excluded",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prepared-roster", type=Path)
    pilot = Pilot(parser.parse_args())
    try:
        verdict = pilot.execute()
        print("advancement", verdict["advance"], "closure", verdict["closure_gate_passed"], flush=True)
    except Exception as error:
        write_json(pilot.out / "failure.json", {"type": type(error).__name__, "reason": str(error)})
        raise
    finally:
        pilot.account()


if __name__ == "__main__":
    main()
