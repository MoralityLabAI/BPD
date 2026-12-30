"""Generate/verify LF-canonical SHA256SUMS.json and bit-exact CPU replay audit for RAM-CYBORG-BLC-01."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(HERE), str(CYBORG02_DIR), str(CYBORG03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import interface_24d as io24  # noqa: E402
import run_ram_cyborg_blc as runner  # noqa: E402

MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(
        (
            p for p in bundle.rglob("*")
            if p.is_file()
            and not any(part in {"__pycache__", ".pytest_cache"} for part in p.relative_to(bundle).parts)
            and p.suffix != ".pyc"
            and p.name != MANIFEST
        ),
        key=lambda p: p.relative_to(bundle).as_posix(),
    )


def make_manifest(bundle: Path) -> dict[str, Any]:
    return {
        "schema": "RAM-CYBORG-BLC-01/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict[str, Any]:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "RAM-CYBORG-BLC-01/SHA256-manifest/v1":
        raise ValueError("unsupported manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def replay_verify(bundle: Path, *, full_all_roots: bool = False) -> dict[str, Any]:
    """Verify manifest and bit-exact CPU replay against saved development_evaluation.json."""
    t0 = time.perf_counter()
    manifest_res = verify_manifest(bundle)
    reg = json.loads((bundle / "REGISTRATION.json").read_text(encoding="utf-8"))
    eval_data = json.loads((bundle / "results" / "development_evaluation.json").read_text(encoding="utf-8"))
    tau_v2 = float(reg["gold_free_gate_calibration"]["tau_v2"])
    tau_v3 = float(reg["gold_free_gate_calibration"]["tau_v3"])

    targets = (
        [(r["cohort"], r["architecture"], r["treatment"], r["seed"]) for r in eval_data["roots"]]
        if full_all_roots
        else [
            ("tied_v1_causal_iit", "tied", "v1_causal_iit", 101),
            ("untied_v1_causal_iit", "untied", "v1_causal_iit", 101),
            ("tied_task_only", "tied", "task_only", 101),
        ]
    )
    checked = 0
    for cohort_id, arch, treatment, seed in targets:
        saved = next(r for r in eval_data["roots"] if r["cohort"] == cohort_id and r["seed"] == seed)
        recomputed = runner.evaluate_one_root((cohort_id, arch, treatment, seed, tau_v2, tau_v3))
        if recomputed != saved:
            raise ValueError(f"Bit-exact replay mismatch on ({cohort_id}, seed={seed})")
        checked += 1

    return {
        "schema": "RAM-CYBORG-BLC-01/replay-verify/v1",
        **manifest_res,
        "roots_bit_exact_replayed": checked,
        "full_all_roots": full_all_roots,
        "exact_replay_passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--full-replay", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()

    if args.write_manifest:
        io24.write_json_lf(bundle / MANIFEST, make_manifest(bundle))
        print(json.dumps(verify_manifest(bundle), indent=2, sort_keys=True))
        return 0
    if args.verify_manifest and not (args.replay or args.full_replay):
        print(json.dumps(verify_manifest(bundle), indent=2, sort_keys=True))
        return 0
    if args.replay or args.full_replay:
        print(json.dumps(replay_verify(bundle, full_all_roots=args.full_replay), indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
