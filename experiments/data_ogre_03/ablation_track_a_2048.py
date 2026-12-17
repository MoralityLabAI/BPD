"""Diagnostic Ablation: Track A (6 executable tasks) at max_tokens=2048 vs max_tokens=1024.

Tests whether Arm 1 / Arm 3 / Arm 4 misses on Track A at max_tokens=1024 were 100%
thinking-budget truncation vs actual code errors. $0.00 verified Tinker spend.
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
from tinker_utils import FREE_MODEL, LocalInklingRenderer, call_with_retry, check_zero_spend, ensure_tinker_imports

RECEIPTS_DIR = EXP03_DIR / "receipts"

SAMPLERS = [
    ("inkling-2-mini-untuned", None),
    ("capspike05-specialist", "tinker://53a615f3-6dcb-5845-b483-ec2df2df5092:train:0/sampler_weights/capspike05-vpd-tracefixer-research-bench-final"),
    ("data-ogre-03-grpo-pure-r32", "tinker://9d4fa2ec-6ce3-5980-8f92-9f52ae6ae739:train:2/sampler_weights/data-ogre-03-grpo-pure-r32-final"),
    ("data-ogre-03-budgeted-grpo-r32", "tinker://5ce9043c-592a-5266-8d62-16c6794a7271:train:0/sampler_weights/data-ogre-03-budgeted-grpo-r32-final"),
    ("data-ogre-03-polished-r32", "tinker://1acc6a57-6712-5ddc-a89d-0da7b0f8b4e0:train:1/sampler_weights/data-ogre-03-polished-champion-r32-final"),
]


def main() -> None:
    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)
    track_a = [t for t in bench.TASKS if t.track == "A"]

    tc_u = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    untuned_samp = tc_u.save_weights_and_get_sampling_client(name="ogre03-ablation-untuned")

    results = {}
    for name, path in SAMPLERS:
        samp = untuned_samp if path is None else sc.create_sampling_client(model_path=path).result(timeout=120)
        futs = []
        for task in track_a:
            inp = renderer.build_generation_prompt(
                [{"role": "system", "content": bench.SYSTEM_PROMPT_BASE}, {"role": "user", "content": task.prompt}],
                effort=0.15,
            )
            sp = types_mod.SamplingParams(max_tokens=2048, temperature=0.0, stop=renderer.get_stop_sequences())
            futs.append((task, call_with_retry(lambda inp=inp, sp=sp: samp.sample(prompt=inp, num_samples=1, sampling_params=sp), label=f"{name}_{task.task_id}")))
        rows = []
        dev_pass = hold_pass = 0
        for task, fut in futs:
            resp = fut.result(timeout=300)
            seq = resp.sequences[0]
            txt, t_ch, comp = renderer.parse_response(seq.tokens)
            sc_res = bench.score_task(task, txt)
            ok = bool(sc_res["passed"])
            if task.split == "dev": dev_pass += int(ok)
            else: hold_pass += int(ok)
            rows.append({
                "task_id": task.task_id, "split": task.split, "passed": ok,
                "output_tokens": len(seq.tokens), "thinking_chars": t_ch, "completed": comp, "error": sc_res.get("error", "")[:120],
            })
        results[name] = {"dev_A_2048": f"{dev_pass}/4", "hold_A_2048": f"{hold_pass}/2", "total_A_2048": f"{dev_pass+hold_pass}/6", "rows": rows}
        print(f"  [{name:<32}] Track A @ 2048 tok: Dev={dev_pass}/4, Hold={hold_pass}/2, Total={dev_pass+hold_pass}/6", flush=True)
        for r in rows:
            if not r["passed"]:
                print(f"      MISS: {r['task_id']} tok={r['output_tokens']} comp={r['completed']} err={r['error']}", flush=True)

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_tokens": 2048,
        "effort": 0.15,
        "spend_before_usd": float(bill_before["billing_window_cost_usd"]),
        "spend_after_usd": float(bill_after["billing_window_cost_usd"]),
        "results": results,
    }
    (RECEIPTS_DIR / "ablation_track_a_2048.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {RECEIPTS_DIR / 'ablation_track_a_2048.json'} | spend=${out['spend_after_usd']:.6f}")


if __name__ == "__main__":
    main()
