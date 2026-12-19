"""CPU Preflight for BPD-CYBORG-01.

Replays saved LVMI-02 transport_fit roots (seed 10 tied & untied) strictly on CPU
to verify unmodified integer inference, Visit-1 same-visit positive control, the
native state interface (4x8 tokens, minimal 24D upstream bundle, 2D designated slice),
and complement-leakage baselines BEFORE touching any development root [101..112].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
if str(LVMI02_DIR) not in sys.path:
    sys.path.insert(0, str(LVMI02_DIR))

import evaluate as lvmi_eval  # noqa: E402
import model as lvmi_model  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_preflight(out_path: Path) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    tf_dir = LVMI02_DIR / "results" / "transport_fit"
    reg_path = HERE / "REGISTRATION.json"
    proto_path = HERE / "PROTOCOL.md"

    replayed: dict[str, Any] = {}
    for arch in ("tied", "untied"):
        mdl_path = tf_dir / arch / "seed_10" / "final" / "model.json"
        tmap_path = tf_dir / f"{arch}_transport_map.json"
        mdl = json.loads(mdl_path.read_text(encoding="utf-8"))
        tmap = json.loads(tmap_path.read_text(encoding="utf-8"))
        lvmi_model.validate_model(mdl)
        ev = lvmi_eval.evaluate_model_full(mdl, tmap)

        # Verify Token-2 overwrite causal non-leakage on this saved root
        st_v2 = lvmi_model.visit2_state(mdl, lvmi_task.V2_RECIPIENTS[0])
        st_v2_alt = [row[:] for row in st_v2]
        st_v2_alt[2] = [999, -888, 777, -666, 555, -444, 333, -222]
        token2_invariant = all(
            lvmi_model.resume_from_v2_to_logits(mdl, st_v2, op)
            == lvmi_model.resume_from_v2_to_logits(mdl, st_v2_alt, op)
            for op in lvmi_task.DEV_OPS
        )

        # Verify native bypass baselines at V1, V2, V3 on V2_RECIPIENTS
        bypass_check: dict[str, float] = {}
        for v_label, v_idx in (("V1", 0), ("V2", 1), ("V3", 2)):
            for mode in ("zero_t3_02", "id_t3_02", "zero_bundle_24", "id_bundle_24"):
                rev_ok = 0
                for p2 in lvmi_task.V2_RECIPIENTS:
                    s0, nu, op1, op2 = p2
                    s2 = lvmi_task.v2_state_of(p2)
                    ok_all = True
                    for op3 in lvmi_task.DEV_REVERSIBLE_OPS:
                        h = lvmi_task.embed_init(s0, nu, mdl["scale"])
                        for vi, op in enumerate((op1, op2, op3)):
                            h_next = lvmi_model.step_visit(mdl, h, op, vi)
                            if vi == v_idx:
                                if mode == "zero_t3_02":
                                    h_next[3][0] = 0
                                    h_next[3][1] = 0
                                elif mode == "id_t3_02":
                                    h_next[3][0] = h[3][0]
                                    h_next[3][1] = h[3][1]
                                elif mode == "zero_bundle_24":
                                    h_next[0] = [0] * 8
                                    h_next[1] = [0] * 8
                                    h_next[3] = [0] * 8
                                elif mode == "id_bundle_24":
                                    h_next[0] = h[0][:]
                                    h_next[1] = h[1][:]
                                    h_next[3] = h[3][:]
                            h = h_next
                        if lvmi_model.argmax4(lvmi_model.head_logits(mdl, h)) != lvmi_task.apply_op(s2, op3):
                            ok_all = False
                    if ok_all:
                        rev_ok += 1
                bypass_check[f"{v_label}_{mode}"] = rev_ok / len(lvmi_task.V2_RECIPIENTS)

        v1_canon = [lvmi_model.visit1_state(mdl, p) for p in lvmi_task.V1_CANONICAL_4]
        replayed[arch] = {
            "seed": 10,
            "phase": "transport_fit_only",
            "model_relpath": mdl_path.relative_to(REPO_ROOT).as_posix(),
            "model_file_sha256": sha256_file(mdl_path),
            "model_canonical_sha256": lvmi_model.sha256_json(mdl),
            "parameter_count": 524 if arch == "tied" else 1500,
            "block_parameter_count": 488,
            "token2_overwrite_invariant": token2_invariant,
            "unmodified_clean_overall_acc": ev["clean_baseline"]["overall_acc"],
            "unmodified_clean_rev_sim_rate": ev["clean_baseline"]["rev_sim_rate"],
            "unmodified_clean_rst_sim_rate": ev["clean_baseline"]["rst_sim_rate"],
            "same_visit_v1_pos_ctrl_rev_sim": ev["same_visit_v1_positive_control"]["rev_sim_rate"],
            "same_visit_v1_pos_ctrl_rst_sim": ev["same_visit_v1_positive_control"]["rst_sim_rate"],
            "v1_canonical_token3_02": [h[3][:2] for h in v1_canon],
            "bypass_baselines_rev_sim": bypass_check,
        }

    receipt = {
        "schema": "BPD-CYBORG-01/cpu-preflight/v1",
        "device": "cpu",
        "cuda_used": False,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "fixture_used": "LVMI-02 small integer TRM (NOT 7.4 GiB Dory BF16)",
        "development_roots_touched": False,
        "sealed_or_confirmation_touched": False,
        "registration_sha256": sha256_file(reg_path) if reg_path.exists() else None,
        "protocol_sha256": sha256_file(proto_path) if proto_path.exists() else None,
        "evalmath_preflight_sha256": sha256_file(LVMI02_DIR / "vendor" / "evalmath_preflight.py"),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "replayed_fit_roots": replayed,
        "preflight_passed": all(
            r["token2_overwrite_invariant"]
            and r["unmodified_clean_overall_acc"] == 1.0
            and r["same_visit_v1_pos_ctrl_rev_sim"] == 1.0
            for r in replayed.values()
        ),
    }
    lvmi_model.write_json(out_path, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "preflight_receipt.json")
    args = parser.parse_args()
    receipt = run_preflight(args.out)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["preflight_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
