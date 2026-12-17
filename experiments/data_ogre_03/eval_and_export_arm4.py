"""Evaluate saved Arm 4 (`data-ogre-03-polished-champion-r32-final`) on the full 258-item
Dual Suite (18 ResearchBench + 240 Public v2), run blinded position-swapped A/B, check the
strict Dual-Suite Promotion Gate, export PEFT, and update `data_ogre_03_ledger.json`.

Strictly deletes ONLY the 4 exact already-downloaded `external_weights` paths created by this
DATA-OGRE-02/03 session to stay cleanly inside Tinker's free storage quota ($0.00).
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

EXP03_DIR = Path(__file__).resolve().parent
EXP02_DIR = EXP03_DIR.parent / "data_ogre_02"
for d in (str(EXP03_DIR), str(EXP02_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import bench
import public_suite_v2 as ps
import train_data_ogre_03 as t03
from tinker_utils import (
    FREE_MODEL,
    LocalInklingRenderer,
    TinkerModelClient,
    check_zero_spend,
    ensure_tinker_imports,
    export_tinker_adapter,
)

RECEIPTS_DIR = EXP03_DIR / "receipts"
EXPORT_ROOT = Path(r"C:\Users\patri\tools\data_ogre_03_exports")

ARM4_SAMPLER_PATH = "tinker://1acc6a57-6712-5ddc-a89d-0da7b0f8b4e0:train:1/sampler_weights/data-ogre-03-polished-champion-r32-final"
ARM4_STATE_PATH = "tinker://1acc6a57-6712-5ddc-a89d-0da7b0f8b4e0:train:1/weights/data-ogre-03-polished-champion-r32-state"

# Exact explicit paths created by THIS session that are already backed up locally / on HF
EXACT_OWN_EXT_TO_CLEAN = [
    "tinker://d575fff7-f684-5d53-a201-09c37fb184f3:train:1/external_weights/data-ogre-02-r32-sft-grpo-ext",
    "tinker://d575fff7-f684-5d53-a201-09c37fb184f3:train:0/external_weights/data-ogre-02-r8-sft-ext",
    "tinker://9d4fa2ec-6ce3-5980-8f92-9f52ae6ae739:train:2/external_weights/data-ogre-03-grpo-pure-r32-diag-ext",
    "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/external_weights/data-ogre-03-budgeted-grpo-r32-ext",
]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    print("=== Evaluating & Exporting DATA-OGRE-03 Arm 4 ($0.00 spend) ===", flush=True)
    tinker, types_mod = ensure_tinker_imports()
    rc = tinker.RestClient()

    # 1. Delete ONLY our 4 explicit already-backed-up external_weights paths (zero wildcards!)
    for p in EXACT_OWN_EXT_TO_CLEAN:
        try:
            rc.delete_checkpoint_from_tinker_path(p).result(timeout=60)
            print(f"  [cleaned own ext] {p}", flush=True)
        except Exception as e:
            print(f"  [skip clean] {p}: {type(e).__name__}", flush=True)

    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f} (ckpts={bill_before['checkpoint_count']})", flush=True)

    public_suite = ps.load_public_suite_v2(n_per_bench=40, seed=ps.DEFAULT_SEED)
    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)

    untuned_dual = json.loads((RECEIPTS_DIR / "baseline_untuned.json").read_text(encoding="utf-8"))
    ogre01_dual = json.loads((RECEIPTS_DIR / "baseline_data_ogre_01_response.json").read_text(encoding="utf-8"))

    # Fixed untuned judge
    tc_j = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    judge_samp = tc_j.save_weights_and_get_sampling_client(name="ogre03-arm4-eval-judge")
    judge_client = TinkerModelClient(judge_samp, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    # 2. Evaluate Arm 4 live sampler on full 258-item Dual Suite
    arm4_samp = sc.create_sampling_client(model_path=ARM4_SAMPLER_PATH).result(timeout=120)
    arm4_dual = t03.eval_dual_cached(
        "eval_arm4_polished_champion_r32", arm4_samp, renderer, types_mod, public_suite,
        model_name="data-ogre-03-polished-r32", effort=0.15, force=True,
    )
    arm4_gate = t03.evaluate_dual_promotion_gate(untuned_dual, arm4_dual)
    arm4_ab_untuned = bench.run_blinded_ab_judge(judge_client, untuned_dual["research_bench"], arm4_dual["research_bench"])
    arm4_ab_ogre01 = bench.run_blinded_ab_judge(judge_client, ogre01_dual["research_bench"], arm4_dual["research_bench"])

    arm4_dual["tinker_sampler_path"] = ARM4_SAMPLER_PATH
    arm4_dual["tinker_state_path"] = ARM4_STATE_PATH
    arm4_dual["promotion_gate"] = arm4_gate
    arm4_dual["blinded_ab_vs_untuned"] = arm4_ab_untuned
    arm4_dual["blinded_ab_vs_ogre01"] = arm4_ab_ogre01
    (RECEIPTS_DIR / "eval_arm4_polished_champion_r32.json").write_text(json.dumps(arm4_dual, indent=2), encoding="utf-8")

    print(
        f"\n[Arm 4 Gate] {arm4_gate}\n"
        f"[Arm 4 Blinded A/B] vs untuned={arm4_ab_untuned['candidate_win_rate']:.3f} ({arm4_ab_untuned['candidate_wins']}W/{arm4_ab_untuned['ties_or_splits']}T/{arm4_ab_untuned['incumbent_wins']}L) | "
        f"vs data-ogre-01={arm4_ab_ogre01['candidate_win_rate']:.3f} ({arm4_ab_ogre01['candidate_wins']}W/{arm4_ab_ogre01['ties_or_splits']}T/{arm4_ab_ogre01['incumbent_wins']}L)",
        flush=True,
    )

    # 3. Export Arm 4 PEFT weights locally via state -> save_weights_external, then clean up the temporary ext copy on Tinker
    tc_exp = sc.create_training_client_from_state(ARM4_STATE_PATH).result(timeout=180)
    export_meta = export_tinker_adapter(
        tinker, tc_exp,
        export_name="data-ogre-03-polished-r32-ext",
        export_dir=EXPORT_ROOT / "data-ogre-03-polished-r32",
    )
    # Remove the temporary external_weights copy on Tinker immediately after verified local download
    try:
        rc.delete_checkpoint_from_tinker_path(export_meta["tinker_uri"]).result(timeout=60)
        print(f"  [cleaned temp ext after verified download] {export_meta['tinker_uri']}", flush=True)
    except Exception:
        pass
    export_meta["champion"] = "data-ogre-03-polished-r32" if arm4_gate["promoted"] else None
    export_meta["tinker_sampler_path"] = ARM4_SAMPLER_PATH
    export_meta["tinker_state_path"] = ARM4_STATE_PATH

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    # 4. Update ledger
    ledger = json.loads((RECEIPTS_DIR / "data_ogre_03_ledger.json").read_text(encoding="utf-8"))
    ledger["timestamp_utc"] = _utc_now()
    ledger["spend_after_usd"] = spend_after
    ledger["zero_spend_verified"] = (spend_before == 0.0 and spend_after == 0.0)
    row4 = {
        "model": arm4_dual["model"],
        "dev_comp": arm4_dual["research_bench"]["summary"]["dev"]["composite"],
        "hold_comp": arm4_dual["research_bench"]["summary"]["holdout"]["composite"],
        "dev_A": f"{arm4_dual['research_bench']['summary']['dev']['track_A_passed']}/{arm4_dual['research_bench']['summary']['dev']['track_A_total']}",
        "hold_A": f"{arm4_dual['research_bench']['summary']['holdout']['track_A_passed']}/{arm4_dual['research_bench']['summary']['holdout']['track_A_total']}",
        "pub_macro_6": arm4_dual["public_suite_v2"]["macro_6"],
        "pub_macro_4_core": arm4_dual["public_suite_v2"]["macro_4_core"],
        "benchmarks": {k: v["accuracy"] for k, v in arm4_dual["public_suite_v2"]["benchmarks"].items()},
        "mean_math_think_chars": arm4_dual["public_suite_v2"]["benchmarks"]["MATH-500"]["mean_thinking_chars"],
        "gate": arm4_gate,
    }
    ledger["summary_table"] = [r for r in ledger["summary_table"] if r["model"] != arm4_dual["model"]] + [row4]
    if arm4_gate["promoted"]:
        ledger["champion_export"] = export_meta
    else:
        ledger["arm4_diagnostic_export"] = export_meta
    (RECEIPTS_DIR / "data_ogre_03_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Updated {RECEIPTS_DIR / 'data_ogre_03_ledger.json'}", flush=True)


if __name__ == "__main__":
    main()
