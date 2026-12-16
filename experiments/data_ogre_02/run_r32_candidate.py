"""Run Candidate 2 (data-ogre-02-r32-sft-grpo) with retry-safe batch_size=8 and finalize
receipts/hillclimb_ledger.json comparing r8-sft vs r32-sft-grpo against untuned control.
"""
from __future__ import annotations

import datetime
import json
import random
import time
from pathlib import Path
from typing import Any

import bench
import hillclimb as hc
from tinker_utils import (
    FREE_MODEL,
    LocalInklingRenderer,
    TinkerModelClient,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
    export_tinker_adapter,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
EXPORT_ROOT = Path(r"C:\Users\patri\tools\data_ogre_02_exports")


def run_sft_retry(tc, types_mod, renderer, sft_rows, *, epochs=2, batch_size=8, lr=1.2e-4, label="r32_sft"):
    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    logs = []
    rng = random.Random(42)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        order = list(sft_rows)
        rng.shuffle(order)
        steps = 0
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            datums = [hc.make_sft_datum(types_mod, renderer, r) for r in chunk]
            def _step(d=datums):
                fb = tc.forward_backward(d, loss_fn="cross_entropy")
                opt = tc.optim_step(adam)
                fb.result(timeout=300)
                opt.result(timeout=300)
            call_with_retry(_step, label=f"{label}_step")
            steps += 1
        ep_info = {"epoch": ep, "steps": steps, "n_examples": len(order), "wall_s": round(time.perf_counter() - t0, 2)}
        logs.append(ep_info)
        print(f"  [{label}] epoch {ep}/{epochs}: {steps} steps, {len(order)} examples, {ep_info['wall_s']}s", flush=True)
    return logs


def main() -> None:
    print("=== DATA-OGRE-02 Candidate 2: r32-sft-grpo ($0.00 spend) ===", flush=True)
    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    renderer = LocalInklingRenderer(tinker)

    untuned_eval = json.loads((RECEIPTS_DIR / "baseline_inkling_untuned.json").read_text(encoding="utf-8"))
    r8_eval = json.loads((RECEIPTS_DIR / "eval_data_ogre_02_r8_sft.json").read_text(encoding="utf-8"))

    # Create single rank-8 client: grab untuned judge sampler first, then train & export r8-sft
    tc_r8 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    judge_sampler = tc_r8.save_weights_and_get_sampling_client(name="data-ogre-02-judge-ctrl")
    judge_client = TinkerModelClient(judge_sampler, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    sft_rows = hc.load_balanced_sft()

    # Ensure r8-sft PEFT is saved & exported to disk first (exact rank-8 champion)
    r8_dir = EXPORT_ROOT / "data-ogre-02-r8-sft"
    if not (r8_dir / "adapter_model.safetensors").is_file():
        print("\n--- Persisting & exporting data-ogre-02-r8-sft (rank=8, 2ep balanced SFT) ---", flush=True)
        run_sft_retry(tc_r8, types_mod, renderer, sft_rows, epochs=2, batch_size=12, lr=1.5e-4, label="r8_sft_export")
        r8_export = export_tinker_adapter(tinker, tc_r8, export_name="data-ogre-02-r8-sft-ext", export_dir=r8_dir)
        print(f"  Exported r8-sft PEFT: {r8_export['adapter_bytes']} bytes, sha256={r8_export['adapter_sha256'][:16]}...", flush=True)

    print("\n--- Training & evaluating data-ogre-02-r32-sft-grpo (rank=32, 2ep SFT + 2rd Dev GRPO) ---", flush=True)
    tc_r32 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    sft_logs = run_sft_retry(tc_r32, types_mod, renderer, sft_rows, epochs=2, batch_size=8, lr=1.2e-4, label="r32_sft")
    r32_warm = tc_r32.save_weights_and_get_sampling_client(name="data-ogre-02-r32-sft-warm")
    r32_final, grpo_logs = hc.run_dev_grpo_rounds(
        tc_r32, r32_warm, types_mod, renderer, rounds=2, num_rollouts=4, lr=6e-5, label="data-ogre-02-r32-grpo"
    )
    r32_client = TinkerModelClient(r32_final, renderer, types_mod, name="data-ogre-02-r32-sft-grpo", effort=0.15)
    r32_eval = bench.evaluate_model(r32_client, verbose=True)
    r32_ab = bench.run_blinded_ab_judge(judge_client, untuned_eval, r32_eval)
    r32_gate = hc.check_promotion_gate(untuned_eval, r32_eval)
    r32_eval["blinded_ab_vs_untuned"] = r32_ab
    r32_eval["promotion_gate"] = r32_gate
    (RECEIPTS_DIR / "eval_data_ogre_02_r32_sft_grpo.json").write_text(json.dumps(r32_eval, indent=2), encoding="utf-8")
    print(f"[r32-sft-grpo] dev={r32_eval['summary']['dev']} | hold={r32_eval['summary']['holdout']}", flush=True)
    print(f"[r32-sft-grpo] blinded A/B={r32_ab['candidate_win_rate']:.3f} | gate={r32_gate}", flush=True)

    # Select champion between r8-sft and r32-sft-grpo
    r8_score = 0.5 * r8_eval["summary"]["dev"]["composite"] + 0.5 * r8_eval["summary"]["holdout"]["composite"]
    r32_score = 0.5 * r32_eval["summary"]["dev"]["composite"] + 0.5 * r32_eval["summary"]["holdout"]["composite"]
    if r32_gate["promoted"] and r32_score > r8_score:
        champ_name = "data-ogre-02-r32-sft-grpo"
        export_meta = export_tinker_adapter(tinker, tc_r32, export_name="data-ogre-02-r32-sft-grpo-ext", export_dir=EXPORT_ROOT / champ_name)
        export_meta["champion"] = champ_name
    else:
        champ_name = "data-ogre-02-r8-sft"
        st = EXPORT_ROOT / champ_name / "adapter_model.safetensors"
        import hashlib
        export_meta = {
            "exported": st.is_file(),
            "champion": champ_name,
            "export_dir": str(EXPORT_ROOT / champ_name),
            "adapter_bytes": st.stat().st_size if st.is_file() else 0,
            "adapter_sha256": hashlib.sha256(st.read_bytes()).hexdigest() if st.is_file() else "",
        }

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f} | Champion: {champ_name}", flush=True)

    ledger = {
        "experiment": "DATA-OGRE-02-hillclimb",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "free_model": FREE_MODEL,
        "spend_before_usd": spend_before,
        "spend_after_usd": spend_after,
        "zero_spend_verified": (spend_before == 0.0 and spend_after == 0.0),
        "untuned_control": {
            "name": untuned_eval["model"],
            "dev": untuned_eval["summary"]["dev"],
            "holdout": untuned_eval["summary"]["holdout"],
        },
        "candidates": [
            {
                "candidate": "data-ogre-02-r8-sft",
                "rank": 8,
                "method": "balanced_sft_2ep",
                "dev": r8_eval["summary"]["dev"],
                "holdout": r8_eval["summary"]["holdout"],
                "blinded_ab": r8_eval.get("blinded_ab_vs_data_ogre_01", {}),
                "gate": r8_eval.get("promotion_gate", {}),
            },
            {
                "candidate": "data-ogre-02-r32-sft-grpo",
                "rank": 32,
                "method": "balanced_sft_2ep_plus_dev_grpo_2rd",
                "train_logs": {"sft": sft_logs, "grpo": grpo_logs},
                "dev": r32_eval["summary"]["dev"],
                "holdout": r32_eval["summary"]["holdout"],
                "blinded_ab": r32_ab,
                "gate": r32_gate,
            },
        ],
        "champion_export": export_meta,
    }
    (RECEIPTS_DIR / "hillclimb_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Wrote {RECEIPTS_DIR / 'hillclimb_ledger.json'}", flush=True)


if __name__ == "__main__":
    main()
