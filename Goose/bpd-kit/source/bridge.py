"""Operator-only BPD public development receipt generation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
APP = Path(__file__).resolve().parent
CORE = Path("mechinterp/bpd")
COL = CORE / "experiments/collatz_observability"
INK = CORE / "experiments/inkling_component_flow"
MAX_PACKET = 32_768
PROFILES = ("collatz", "ink-source", "schedule", "intervene", "train-pilot")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    cp = subprocess.run(command, cwd=ROOT, env=env, check=True,
                        capture_output=True, text=True, timeout=180)
    return cp.stdout.strip()


def profile_sources(profile):
    common = [APP / "bridge.py"]
    if profile == "collatz":
        return common + [ROOT / COL / x for x in (
            "audit.py", "collatz_core.py", "results/exact_receipt.json")]
    if profile == "ink-source":
        return common + [ROOT / CORE / x for x in ("components.py", "config.py")] + [
            ROOT / INK / x for x in ("factor_flow.py", "run_source_audit.py",
                "test_factor_flow.py", "evidence/source_fixture.json")]
    if profile == "schedule":
        return common + [APP / "schedule_fixture.py"] + [
            ROOT / CORE / x for x in ("analysis.py", "ci.py", "components.py", "config.py")]
    if profile in ("intervene", "train-pilot"):
        return common + [APP / "native_pilots.py"] + [
            ROOT / CORE / x for x in ("analysis.py", "ci.py", "components.py",
                                     "config.py", "losses.py", "nulls.py")]
    raise ValueError("unknown profile")


def repository_state():
    if run(["git", "status", "--porcelain", "--untracked-files=all", "--",
            CORE.as_posix(), (APP / "bridge.py").relative_to(ROOT).as_posix(),
            (APP / "schedule_fixture.py").relative_to(ROOT).as_posix(),
            (APP / "native_pilots.py").relative_to(ROOT).as_posix()]):
        raise ValueError("commit or clean changes to BPD source and kit before replay")
    rev = run(["git", "rev-parse", "HEAD"])
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise ValueError("expected a full git revision")
    return rev


def summarize(profile, data):
    if profile == "collatz":
        if data["schema"] != "BPD-COL-01/exact-finite-observability/v1":
            raise ValueError("unexpected exact audit schema")
        if (data["aggregate"]["roots"], data["aggregate"]["states"]) != (172, 44204):
            raise ValueError("unexpected arithmetic domain")
        return ("EXACT_FINITE_DEVELOPMENT", "retained_receipt_replayed",
                {k: data[k] for k in ("specification", "aggregate", "d13_fixture",
                                      "control_fixtures")})
    if profile == "ink-source":
        if (data["schema"] != "bpd/ink-bpd06-source-fixture/v1"
                or data["evidence_class"] != "SOURCE_INSTRUMENT_ONLY"
                or data["training_updates"] != 0
                or data["independent_trained_model_roots"] != 0
                or data["task_outcomes_scored"] != 0
                or data["full_transformer_continuation"] is not False
                or data["constructed_invocations"] != 2 or len(data["cases"]) != 2):
            raise ValueError("unexpected source fixture scope")
        return ("SOURCE_INSTRUMENT_ONLY", "retained_receipt_replayed",
                {k: data[k] for k in ("scope", "training_updates",
                    "independent_trained_model_roots", "task_outcomes_scored",
                    "constructed_invocations", "full_transformer_continuation",
                    "runtime", "fixture_note", "cases")})
    if profile == "schedule" and data["schema"] == "bpd.goose.schedule_fixture.v1":
        return ("CONSTRUCTED_SCHEDULE", "analytic_fixture_checks_passed", data)
    if profile == "intervene" and data["schema"] == "bpd.goose.intervention.v1":
        if data["training_updates"] != 0 or data["task_outcomes_scored"] != 0:
            raise ValueError("intervention fixture scope changed")
        return ("UNTRAINED_INTERVENTION_PILOT", "native_parity_checks_passed", data)
    if profile == "train-pilot" and data["schema"] == "bpd.goose.train-pilot.v1":
        if (data["trained_model_roots"] != 4 or data["promotion"] != "PILOT_ONLY"
                or len(data["trials"]) != 4):
            raise ValueError("training pilot scope changed")
        return ("TOY_TRAINED_DEVELOPMENT", "native_pilot_completed", data)
    raise ValueError("unsupported receipt")


def make_packet(profile):
    rev = repository_state()
    sources = profile_sources(profile)
    before = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    with tempfile.TemporaryDirectory(prefix="bpd-gdk-") as td:
        target = Path(td) / "receipt.json"
        if profile == "collatz":
            target = ROOT / COL / "results/exact_receipt.json"
            run([sys.executable, "-B", "-S", str(ROOT / COL / "audit.py"),
                 "--check", str(target)])
        elif profile == "ink-source":
            run([sys.executable, "-B", "-m",
                 "mechinterp.bpd.experiments.inkling_component_flow.run_source_audit",
                 "--check", str(ROOT / INK / "evidence/source_fixture.json"),
                 "--out", str(target)])
        elif profile == "schedule":
            run([sys.executable, "-B", str(APP / "schedule_fixture.py"), str(target)])
        elif profile in ("intervene", "train-pilot"):
            run([sys.executable, "-B", str(APP / "native_pilots.py"), profile, str(target)])
        else:
            raise ValueError("unknown profile")
        raw = target.read_bytes()
        evidence_class, verification, summary = summarize(profile, json.loads(raw))
    if repository_state() != rev or before != {
            p.relative_to(ROOT).as_posix(): sha(p) for p in sources}:
        raise ValueError("source changed during replay")
    return {"schema": "bpd.goose.evidence.v1", "scope": "public_development_only",
            "held_out_access": False, "trained_model_roots": 4 if profile == "train-pilot" else 0,
            "profile": profile, "evidence_class": evidence_class,
            "verification": verification,
            "source": {"revision": rev, "sha256": before,
                       "receipt_sha256": hashlib.sha256(raw).hexdigest()},
            "summary": summary}


def write_packet(packet, out):
    raw = (json.dumps(packet, sort_keys=True, separators=(",", ":"), allow_nan=False)
           + "\n").encode("utf-8")
    if len(raw) > MAX_PACKET:
        raise ValueError("evidence exceeds 32 KiB; no silent truncation")
    with out.open("xb") as fp:
        fp.write(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("output already exists")
    if ROOT in (args.out.resolve(), *args.out.resolve().parents):
        p.error("write receipts outside the repository checkout")
    write_packet(make_packet(args.profile), args.out)
    print(f"PASS: {args.profile}: {args.out}")


if __name__ == "__main__":
    main()
