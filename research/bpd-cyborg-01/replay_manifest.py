"""Generate and verify the scrubbed SHA-256 manifest and replay saved BPD-CYBORG-01 artifacts on CPU.

Pure Python standard library; works identically across Windows and Linux via POSIX-normalized paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
for p in (str(HERE), str(LVMI02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402

MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(
        (
            p for p in bundle.rglob("*")
            if p.is_file()
            and not any(part in {"__pycache__", ".pytest_cache"} for part in p.relative_to(bundle).parts)
            and p.suffix not in {".pyc"}
            and p.name != MANIFEST
        ),
        key=lambda p: p.relative_to(bundle).as_posix(),
    )


def make_manifest(bundle: Path) -> dict[str, Any]:
    return {
        "schema": "BPD-CYBORG-01/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict[str, Any]:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "BPD-CYBORG-01/SHA256-manifest/v1":
        raise ValueError("unsupported manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def replay_verify(bundle: Path) -> dict[str, Any]:
    """Verify SHA-256 manifest and replay saved frozen FSM + alignment artifacts on dev seed 101."""
    t0 = time.perf_counter()
    manifest_res = verify_manifest(bundle)
    eval_data = json.loads((bundle / "results" / "development_evaluation.json").read_text(encoding="utf-8"))
    replayed = {}
    for arch in ("tied", "untied"):
        art = json.loads((bundle / "results" / "fitted_artifacts" / f"{arch}_artifacts.json").read_text(encoding="utf-8"))
        fsm = programs.BoundedFSMProgram(art["bounded_fsm"])
        align = programs.LinearAlignmentMap(art["alignment_map"])
        mdl_path = LVMI02_DIR / "results" / "development" / arch / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        mdl = json.loads(mdl_path.read_text(encoding="utf-8"))
        lvmi_model.validate_model(mdl)
        # Recompute Visit 2 and Visit 3 (direct & aligned) rev_sim on 32 prefixes and match saved development_evaluation.json!
        saved_row = next(
            r for r in eval_data["roots"]
            if r["architecture"] == arch and r["treatment"] == "v1_causal_iit" and r["seed"] == 101
        )["evaluation"]
        prefixes = [(s0, nu, op1, op2) for (s0, nu, op1) in lvmi_task.V1_PREFIXES for op2 in lvmi_task.DEV_REVERSIBLE_OPS]
        v2_ok = v3d_ok = v3a_ok = 0
        for p2 in prefixes:
            s2 = lvmi_task.v2_state_of(p2)
            h1 = lvmi_model.visit1_state(mdl, p2[:3])
            h2_nat = lvmi_model.step_visit(mdl, h1, p2[3], 1)
            x2_v2, op4_v2 = programs.extract_input_slice(h1, p2[3])
            h2_fsm = programs.unflatten_persistent(fsm.predict_24d(x2_v2, op4_v2))
            ok2 = ok3d = ok3a = True
            for op3 in lvmi_task.DEV_REVERSIBLE_OPS:
                target = lvmi_task.apply_op(s2, op3)
                if lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2_fsm, op3)) != target:
                    ok2 = False
                x2_v3, op4_v3 = programs.extract_input_slice(h2_nat, op3)
                h3_d = programs.unflatten_persistent(fsm.predict_24d(x2_v3, op4_v3))
                if lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_d)) != target:
                    ok3d = False
                x2_al = align.map_state_to_2d(h2_nat)
                h3_a = programs.unflatten_persistent(fsm.predict_24d(x2_al, op4_v3))
                if lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_a)) != target:
                    ok3a = False
            v2_ok += int(ok2)
            v3d_ok += int(ok3d)
            v3a_ok += int(ok3a)
        if v2_ok != saved_row["visit2_full_24d"]["bounded_fsm"]["rev_sim_correct"]:
            raise ValueError(f"{arch} seed 101 Visit-2 replay mismatch")
        if v3d_ok != saved_row["visit3_direct_full_24d"]["bounded_fsm"]["rev_sim_correct"]:
            raise ValueError(f"{arch} seed 101 Visit-3 direct replay mismatch")
        if v3a_ok != saved_row["visit3_aligned_full_24d"]["bounded_fsm"]["rev_sim_correct"]:
            raise ValueError(f"{arch} seed 101 Visit-3 aligned replay mismatch")
        replayed[arch] = {"seed": 101, "v2_rev_sim": v2_ok / 32, "v3_direct_rev_sim": v3d_ok / 32, "v3_aligned_rev_sim": v3a_ok / 32}
    return {
        "schema": "BPD-CYBORG-01/replay-verify/v1",
        **manifest_res,
        "replayed_seed_101": replayed,
        "exact_replay_passed": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.write_manifest:
        lvmi_model.write_json(bundle / MANIFEST, make_manifest(bundle))
        print(json.dumps(verify_manifest(bundle), indent=2, sort_keys=True))
        return 0
    if args.verify:
        res = replay_verify(bundle)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
