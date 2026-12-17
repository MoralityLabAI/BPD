import hashlib
import json
from pathlib import Path

p = Path(__file__).resolve().with_name("receipts")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(name):
    return read(p / f"{name}.json")


def successful(prefix):
    return [
        read(f) for f in p.glob(f"{prefix}-*.json")
        if not f.name.endswith(".resources.json") and read(f.with_suffix(".resources.json"))["exit_code"] == 0
    ]


manifest = load("SHA256SUMS")
assert set(manifest) == {f.name for f in p.iterdir() if f.name != "SHA256SUMS.json"}
assert all(hashlib.sha256((p / f).read_bytes()).hexdigest() == h for f, h in manifest.items())
assert len(load("synthetic-local")["gates"]) == 8 and all(load("synthetic-local")["gates"].values())
assert all(load("recurrence-fixtures")["gates"].values())
assert load("upstream-parity")["max_abs"] == 0.0
assert load("parity")["passed"] and not load("parity")["optimizer_state_available"]
fits = successful("fit")
assert len(fits) == 2 and all(len(f["roots"]) == 8 for f in fits)
fit_ids = {row["question_sha256"] for f in fits for row in f["roots"]}
assert len(fit_ids) == 16
assert all(cs["covariance_min_eigenvalue"] >= 0 for f in fits for cs in f["summaries"].values())
assert len(successful("hvp")) == 8
repairs = successful("repair")
assert len(repairs) == 24 and all(r["passed"] and len(r["roots"]) == 1 for r in repairs)
dev = {r["roots"][0]["question_sha256"] for r in repairs}
assert len(dev) == 12 and not dev.intersection(fit_ids)
assert all(r["forward_budget_per_arm"] == 2 for r in repairs)
restarts = successful("restart")
assert len(restarts) == 8
restart_hash = {
    step["root"]["question_sha256"]
    for r in restarts for trail in r["trajectories"] for run in trail["runs"] for step in run["steps"]
}
assert len(restart_hash) == 32 and not restart_hash.intersection(dev | fit_ids)
assert len(successful("jvp")) == 9 and len(successful("interval")) == 4
assert len(successful("uncertainty")) == 14
assert all(r["fit_error_roots"] == 0 for r in load("analysis")["uncertainty"].values())
assert load("evalmath-result")["pilot_worlds"] == 12
assert load("evalmath-result")["decision"] == "REDESIGN_OR_PILOT_ONLY"
assert load("resource-totals")["deadline_terminations"] == 5
assert load("resource-totals")["successful_workers_including_probe"] == 72
for f in p.glob("*.resources.json"):
    r = read(f)
    assert r["limit_commit_bytes"] == 6 * 1024**3 and r["peak_job_commit_bytes"] < r["limit_commit_bytes"]
    assert r["deadline_seconds"] == 25 and r["reserved_active_process_slots"] == 1
    if r["exit_code"] == 0:
        assert r["elapsed_seconds"] < 25
print(len(manifest), "receipt checksums and all expected stage counts verified")
