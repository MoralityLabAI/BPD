#!/usr/bin/env python3
"""Phase 0: Dev-Only Competence, KV-Cache Parity & Decode-Mode Physics Probe (`sealed_reads = 0`).

Strictly touches ONLY `mt_dev`, `db_fit`, and `mrmb_fit` (ZERO reads of `confirm` / `eval` splits!):
  1. Verifies exact `0.00e+00` KV+GDN cache parity on Qwen `100M_Q2_ord` and `30M_Q2_ord`.
  2. Benchmarks Qwen `100M_Q2_ord` & `30M_Q2_ord` multi-token greedy JSON competence on `MT-KVJSON-02` `mt_dev`,
     comparing `FULL_44v` vs `FIXED_REUSE_ALL`, `FIXED_REUSE_DECODE` (exact prefill + reused decode), and `FIXED_SKIP_DECODE`.
  3. Verifies 24-slot KV-cache parity on trained `Aleph-A-1B` (`scale06_ordinary_5m`), fits signed Pass-2 alphas
     on `db_fit` + `mrmb_fit`, and measures genuine multi-token JSON competence on `DistillBench-Fresh-02` (`db_fit`)
     and `MRMB_DEV` (`mrmb_fit`) across `FULL_24v`, `FIXED_REUSE_ALL`, `FIXED_REUSE_DECODE`, and `FIXED_SKIP_DECODE`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_02.aleph_fused_runner import (
    EXPECTED_ALEPH_PARENT_SHA,
    EXPECTED_SCALE06_ADAPTER_SHA,
    AlephFusedCaterpillarRunner,
)
from caterpillar_cache_02.cohorts import (
    generate_distillbench_fresh_02,
    generate_mt_kvjson_02,
    load_aleph_mrmb_dev_splits,
    verify_distillbench_output,
    verify_mrmb_output,
    verify_mt_kvjson_output,
)
from caterpillar_cache_02.qwen_fused_runner import (
    EXPECTED_QWEN_SHAS,
    QwenFusedCaterpillarRunner,
)

CKPT_ROOT = Path(r"D:\deli_overlay_02_ckpts")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
ALEPH_PARENT = Path(r"D:\aleph-500m-npu-work\checkpoints\exports\phase10_silico_overnight_20261223\s1_500m_rem_2k\final_step11344\s1_500m_rem_2k_final_step11344_weights.safetensors")
ALEPH_ADAPTER = Path.home() / ".gemini/antigravity/scratch/aleph_sft_scale_06/runs/ordinary_5m/scale06_ordinary_5m_final.safetensors"
ALEPH_TOK = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf")
MRMB_DEV_PATH = Path.home() / ".gemini/antigravity/scratch/MCPApps-recursive-ws/experiments/mcp-retrieval-mesh-bench/data/dev.jsonl"


def probe_qwen_mt_dev(ckpt_name: str, mt_dev_roots: list[dict[str, Any]], tok: Any) -> dict[str, Any]:
    print(f"\n=== [Phase 0] Qwen {ckpt_name} MT-KVJSON-02 `mt_dev` Probe (N=16 plays) ===", flush=True)
    runner = QwenFusedCaterpillarRunner(
        CKPT_ROOT / ckpt_name, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt_name],
    )
    plays = []
    for r in mt_dev_roots[:8]:  # 4 MT1 + 4 MT2 roots = 16 plays
        for pk in ("orig", "cf"):
            p = dict(r["plays"][pk])
            p["family"] = r["family"]
            p["root_id"] = r["root_id"]
            p["ids"] = tok.encode(p["chat_prompt"], add_special_tokens=False)
            plays.append(p)

    parity = runner.verify_zero_drift_parity(torch.tensor([plays[0]["ids"]], dtype=torch.long))
    print(f"  [{ckpt_name}] KV+GDN cache parity max|diff| = {parity:.2e}", flush=True)

    modes = [
        ("FULL_44v", "FULL", 0),
        ("FIXED_REUSE_DECODE_12v", "FIXED_REUSE_DECODE", 1),
        ("FIXED_SKIP_DECODE_12v", "FIXED_SKIP_DECODE", 1),
        ("FIXED_REUSE_DECODE_8v", "FIXED_REUSE_DECODE", 2),
        ("FIXED_SKIP_DECODE_8v", "FIXED_SKIP_DECODE", 2),
        ("FIXED_REUSE_ALL_12v", "FIXED_REUSE_ALL", 1),
        ("FIXED_REUSE_ALL_8v", "FIXED_REUSE_ALL", 2),
    ]
    out_modes: dict[str, Any] = {}
    full_ms = None
    full_texts: list[str] = []

    for tag, mode, fk in modes:
        # Warmup 1 play
        _ = runner.greedy_decode_live_fused(plays[0]["ids"], mode=mode, fixed_k=fk, max_new_tokens=36)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ms_list = []
        ok_all = ok_val = ok_key = ok_json = exact_str = 0
        tot_toks = tot_vis = 0
        by_fam: dict[str, list[int]] = {}
        texts = []
        for i, p in enumerate(plays):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            res = runner.greedy_decode_live_fused(p["ids"], mode=mode, fixed_k=fk, max_new_tokens=36)
            e1.record()
            torch.cuda.synchronize()
            ms_list.append(float(e0.elapsed_time(e1)))
            txt = tok.decode(res["gen_ids"], skip_special_tokens=True)
            texts.append(txt)
            v = verify_mt_kvjson_output(txt, p)
            ok_json += int(v["json_valid"])
            ok_key += int(v["key_ok"])
            ok_val += int(v["value_ok"])
            ok_all += int(v["all_exact"])
            by_fam.setdefault(p["family"], []).append(int(v["all_exact"]))
            if tag == "FULL_44v":
                exact_str += 1
            else:
                exact_str += int(txt.strip() == full_texts[i].strip())
            tot_toks += res["steps"]
            tot_vis += res["visits_executed"]
        if tag == "FULL_44v":
            full_texts = texts
            full_ms = float(np.mean(ms_list))
        m_ms = float(np.mean(ms_list))
        n = len(plays)
        rec = {
            "n_plays": n,
            "all_exact": round(ok_all / n, 4),
            "val_acc": round(ok_val / n, 4),
            "key_acc": round(ok_key / n, 4),
            "json_valid": round(ok_json / n, 4),
            "str_agr_vs_full": round(exact_str / n, 4),
            "by_family_all_exact": {f: round(float(np.mean(xs)), 4) for f, xs in sorted(by_fam.items())},
            "mean_visits_per_step": round(tot_vis / max(1, tot_toks), 2),
            "mean_cuda_ms": round(m_ms, 2),
            "real_cuda_speedup": round(full_ms / m_ms, 4),
            "sample_out": texts[0][:120],
        }
        out_modes[tag] = rec
        print(
            f"  [{ckpt_name}] {tag:24s} | all={rec['all_exact']*100:5.1f}% val={rec['val_acc']*100:5.1f}% "
            f"strAgr={rec['str_agr_vs_full']*100:5.1f}% | v/step={rec['mean_visits_per_step']:4.1f} | "
            f"{m_ms:6.1f}ms ({rec['real_cuda_speedup']:.3f}x) | {rec['by_family_all_exact']}",
            flush=True,
        )

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    return {"ckpt": ckpt_name, "kv_cache_parity": parity, "modes": out_modes}


def probe_aleph_competent_dev() -> dict[str, Any]:
    print("\n=== [Phase 0] Aleph-A-1B (`scale06_ordinary_5m`) Competent Multi-Token JSON Probe (`fit` ONLY!) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(ALEPH_TOK), local_files_only=True)
    arun = AlephFusedCaterpillarRunner(
        ALEPH_PARENT, adapter_path=ALEPH_ADAPTER, device="cuda",
        expected_parent_sha=EXPECTED_ALEPH_PARENT_SHA, expected_adapter_sha=EXPECTED_SCALE06_ADAPTER_SHA,
    )

    db_fresh = generate_distillbench_fresh_02()["splits"]["db_fit"]  # 48 fit roots (12 per family)
    mrmb_fit = load_aleph_mrmb_dev_splits(MRMB_DEV_PATH)["mrmb_fit"]  # 30 fit roots (5 per family)

    # Pick stratified 16 from db_fit (4/family) + 18 from mrmb_fit (3/family) = 34 non-sealed fit prompts
    db_sample: list[dict[str, Any]] = []
    for fam in sorted({r["family"] for r in db_fresh}):
        db_sample.extend([r for r in db_fresh if r["family"] == fam][:4])
    mrmb_sample: list[dict[str, Any]] = []
    for fam in sorted({r["family"] for r in mrmb_fit}):
        mrmb_sample.extend([r for r in mrmb_fit if r["family"] == fam][:3])

    for r in db_sample + mrmb_sample:
        r["ids"] = tok.encode(r["chat_prompt"], add_special_tokens=False)

    parity = arun.verify_kv_cache_parity(db_sample[0]["ids"], n_steps=6)
    print(f"  [Aleph] 24-slot KV cache parity max|diff| (6 decode steps) = {parity:.4e}", flush=True)

    slot_alphas = arun.fit_signed_alphas([r["ids"] for r in db_sample[:8] + mrmb_sample[:8]])
    print(f"  [Aleph] Signed Pass-2 alphas (slots 11..20): {slot_alphas}", flush=True)

    suites_out: dict[str, Any] = {}
    for sname, srows, verifier in [
        ("distillbench_fresh_fit16", db_sample, verify_distillbench_output),
        ("mrmb_dev_fit18", mrmb_sample, verify_mrmb_output),
    ]:
        print(f"\n  --- Aleph Suite: {sname} (N={len(srows)}) ---", flush=True)
        modes = [
            ("FULL_24v", "FULL", 0),
            ("FIXED_REUSE_DECODE_8v", "FIXED_REUSE_DECODE", 1),
            ("FIXED_SKIP_DECODE_8v", "FIXED_SKIP_DECODE", 1),
            ("FIXED_REUSE_DECODE_6v", "FIXED_REUSE_DECODE", 2),
            ("FIXED_SKIP_DECODE_6v", "FIXED_SKIP_DECODE", 2),
            ("FIXED_REUSE_ALL_8v", "FIXED_REUSE_ALL", 1),
            ("FIXED_REUSE_ALL_6v", "FIXED_REUSE_ALL", 2),
            ("FIXED_SKIP_ALL_6v", "FIXED_SKIP_ALL", 2),
        ]
        s_res: dict[str, Any] = {}
        full_ms = None
        full_texts: list[str] = []
        for tag, mode, fk in modes:
            _ = arun.greedy_decode_live_fused(srows[0]["ids"], mode=mode, slot_alphas=slot_alphas, fixed_k=fk, max_new_tokens=96)
            torch.cuda.synchronize()
            ms_list = []
            ok_dec = ok_strict = ok_json = exact_str = 0
            tot_steps = tot_vis = 0
            texts = []
            for i, r in enumerate(srows):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                res = arun.greedy_decode_live_fused(r["ids"], mode=mode, slot_alphas=slot_alphas, fixed_k=fk, max_new_tokens=96)
                e1.record()
                torch.cuda.synchronize()
                ms_list.append(float(e0.elapsed_time(e1)))
                txt = tok.decode(res["gen_ids"], skip_special_tokens=True)
                texts.append(txt)
                v = verifier(txt, r)
                ok_json += int(v["json_valid"])
                ok_dec += int(v.get("decision_exact", v.get("action_exact", False)))
                ok_strict += int(v["strict_pass"])
                exact_str += 1 if tag == "FULL_24v" else int(txt.strip() == full_texts[i].strip())
                tot_steps += res["steps"]
                tot_vis += res["visits_executed"]
            if tag == "FULL_24v":
                full_texts = texts
                full_ms = float(np.mean(ms_list))
            m_ms = float(np.mean(ms_list))
            n = len(srows)
            rec = {
                "n": n,
                "decision_or_action_acc": round(ok_dec / n, 4),
                "strict_pass": round(ok_strict / n, 4),
                "json_valid": round(ok_json / n, 4),
                "str_agr_vs_full": round(exact_str / n, 4),
                "mean_gen_steps": round(tot_steps / n, 1),
                "mean_visits_per_step": round(tot_vis / max(1, tot_steps), 2),
                "mean_cuda_ms": round(m_ms, 2),
                "real_cuda_speedup": round(full_ms / m_ms, 4),
                "sample_out": texts[0][:140],
            }
            s_res[tag] = rec
            print(
                f"    {tag:24s} | dec/act={rec['decision_or_action_acc']*100:5.1f}% strict={rec['strict_pass']*100:5.1f}% "
                f"json={rec['json_valid']*100:5.1f}% strAgr={rec['str_agr_vs_full']*100:5.1f}% | "
                f"toks={rec['mean_gen_steps']:4.1f} v/st={rec['mean_visits_per_step']:4.1f} | {m_ms:6.1f}ms ({rec['real_cuda_speedup']:.3f}x)",
                flush=True,
            )
        suites_out[sname] = s_res

    arun.close()
    del arun
    gc.collect()
    torch.cuda.empty_cache()
    return {"kv_cache_parity": parity, "signed_slot_alphas": slot_alphas, "suites": suites_out}


def main() -> None:
    t0 = time.perf_counter()
    mt = generate_mt_kvjson_02()
    q_tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    q100 = probe_qwen_mt_dev("100M_Q2_ord", mt["splits"]["mt_dev"], q_tok)
    q30 = probe_qwen_mt_dev("30M_Q2_ord", mt["splits"]["mt_dev"], q_tok)
    aleph = probe_aleph_competent_dev()

    out = {
        "schema": "caterpillar_cache_02.phase0_dev_probe.v1",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_reads": 0,
        "qwen_100m": q100,
        "qwen_30m": q30,
        "aleph": aleph,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "phase0_dev_probe.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    print(f"\n=== Phase 0 Dev Probe DONE in {out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
