"""Generate/verify LF-canonical SHA256SUMS.json and bit-exact CPU replay for BPD-CYBORG-SCALE-CONF-01."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SCALE01_DIR = REPO_ROOT / "research" / "bpd-cyborg-scale-01"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SCALE01_DIR) not in sys.path:
    sys.path.insert(1, str(SCALE01_DIR))

from scale_interface import write_json_lf  # noqa: E402

MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(
        (
            p for p in bundle.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.relative_to(bundle).parts
            and p.suffix != ".pyc"
            and p.name != MANIFEST
        ),
        key=lambda p: p.relative_to(bundle).as_posix(),
    )


def make_manifest(bundle: Path) -> dict:
    return {
        "schema": "BPD-CYBORG-SCALE-CONF-01/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "BPD-CYBORG-SCALE-CONF-01/SHA256-manifest/v1":
        raise ValueError("unsupported manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def _strip_timing(root_rec: dict) -> dict:
    out = {k: v for k, v in root_rec.items() if k != "calibration_meta"}
    out["calibration_meta"] = {
        nk: {mk: mv for mk, mv in nv.items() if mk != "calibration_us_cpu"}
        for nk, nv in root_rec["calibration_meta"].items()
    }
    return out


def verify_replay(bundle: Path, eval_workers: int = 8) -> dict:
    with tempfile.TemporaryDirectory(prefix="cyborg_scale_conf01_replay_") as tmp:
        tmp_dir = Path(tmp)
        proc = subprocess.run(
            [
                sys.executable, str(bundle / "run_scale_conf01.py"),
                "--out-dir", str(tmp_dir), "--reuse-models", "--skip-benchmark",
                "--eval-workers", str(eval_workers),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Replay failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        orig_an = json.loads((bundle / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
        rep_an = json.loads((tmp_dir / "ANALYSIS.json").read_text(encoding="utf-8"))
        orig_ev = json.loads((bundle / "results" / "confirmation_evaluation.json").read_text(encoding="utf-8"))
        rep_ev = json.loads((tmp_dir / "confirmation_evaluation.json").read_text(encoding="utf-8"))
        for rid in orig_an["regimes"].keys():
            for k in ("visits", "all_replaced", "counterfactual_override", "diagnostics", "p_one_sided_raw", "p_one_sided_holm"):
                if orig_an["regimes"][rid][k] != rep_an["regimes"][rid][k]:
                    raise ValueError(f"ANALYSIS replay mismatch on {rid}.{k}")
            o_roots = orig_ev["regimes"][rid]["roots"]
            r_roots = rep_ev["regimes"][rid]["roots"]
            if len(o_roots) != len(r_roots):
                raise ValueError(f"Root count mismatch on {rid}")
            for o_r, r_r in zip(o_roots, r_roots):
                if _strip_timing(o_r) != _strip_timing(r_r):
                    raise ValueError(f"Per-root replay mismatch on {rid} seed={o_r['seed']}")
        return {
            "bit_exact_eval_replay": True,
            "regimes_verified": sorted(orig_an["regimes"].keys()),
            "n_confirm_roots_per_regime": {rid: orig_an["regimes"][rid]["n_confirm_roots"] for rid in orig_an["regimes"].keys()},
            "total_models_replayed": sum(orig_an["regimes"][rid]["n_confirm_roots"] for rid in orig_an["regimes"].keys()),
            "confirmation_evaluation_sha256": digest(bundle / "results" / "confirmation_evaluation.json"),
            "analysis_sha256": digest(bundle / "results" / "ANALYSIS.json"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--eval-workers", type=int, default=8)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.write_manifest:
        write_json_lf(bundle / MANIFEST, make_manifest(bundle))
        print(json.dumps(verify_manifest(bundle), indent=2))
        return 0
    if args.verify_manifest:
        print(json.dumps(verify_manifest(bundle), indent=2))
    if args.replay:
        print(json.dumps(verify_replay(bundle, eval_workers=args.eval_workers), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
