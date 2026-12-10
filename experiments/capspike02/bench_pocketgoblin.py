"""CAPSPIKE-02B: Complete PocketGoblin end-to-end execution latency, actual resident memory, and structural transfer.

Measures every stage of the local PocketGoblin loop (zero paid API spend):
  1. Context packing & exact tokenization
  2. Local SmolLM2-135M BPD-LoRA student inference (CUDA synced)
  3. Independent arithmetic certificate verification (zero solver calls)
  4. Classical solver fallback / direct solver dispatch (`mitm` for n<=32, bounded ISD for n>=48)
  5. Private SQLite + FTS5 experience ledger persistence (outside Git)

Compares `student_then_fallback` vs `direct_solver_dispatch` across dev, transfer_mod,
transfer_dim (n=24, 32), transfer_joint (n=24, 32), and large_dev (n=48, 64, 96, 128),
reporting full per-stage latency breakdowns and actual resident VRAM + process RSS.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import datetime
import json
from pathlib import Path
import sqlite3
import statistics
import time
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import bpd_lora
import distill_controls as dc
import harvest_certificates as hc
import solver_large
import witness


def init_private_ledger(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy TEXT NOT NULL,
            split TEXT NOT NULL,
            n INTEGER NOT NULL,
            p INTEGER NOT NULL,
            root TEXT NOT NULL,
            task_sha256 TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            student_cert_ok INTEGER NOT NULL,
            final_verified INTEGER NOT NULL,
            pack_ms REAL NOT NULL,
            infer_ms REAL NOT NULL,
            verify_ms REAL NOT NULL,
            fallback_ms REAL NOT NULL,
            total_ms REAL NOT NULL,
            outcome_json TEXT NOT NULL
        );
        """
    )
    conn.execute("CREATE VIRTUAL TABLE episodes_fts USING fts5(root, split, outcome_json);")
    conn.commit()
    return conn


def log_episode(conn: sqlite3.Connection, row: dict[str, Any]) -> float:
    t0 = time.perf_counter()
    conn.execute(
        """
        INSERT INTO episodes(
            policy, split, n, p, root, task_sha256, prompt_tokens, output_tokens,
            student_cert_ok, final_verified, pack_ms, infer_ms, verify_ms, fallback_ms, total_ms, outcome_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["policy"], row["split"], row["n"], row["p"], row["root"], row["task_sha256"],
            row["prompt_tokens"], row["output_tokens"], row["student_cert_ok"], row["final_verified"],
            row["pack_ms"], row["infer_ms"], row["verify_ms"], row["fallback_ms"], row["total_ms"],
            row["outcome_json"],
        ),
    )
    conn.execute(
        "INSERT INTO episodes_fts(root, split, outcome_json) VALUES (?, ?, ?)",
        (row["root"], row["split"], row["outcome_json"]),
    )
    conn.commit()
    return (time.perf_counter() - t0) * 1000.0


def classical_solve_and_certify(task: dict[str, Any], *, large_budget_ms: float = 200.0) -> tuple[bool, dict[str, Any] | None, float]:
    n = len(task["C"][0])
    t0 = time.perf_counter()
    if n <= 32:
        mask, _l, _r = witness.mitm(task)
    else:
        res = solver_large.solve_isd_bounded(task, time_budget_ms=large_budget_ms, max_free_weight=2, seed=42)
        mask = res["mask"]
    if mask is not None and witness.verify(task, mask):
        cert = witness.certificate(task, mask)
        ok = witness.verify_certificate(task, cert)
        return ok, cert, (time.perf_counter() - t0) * 1000.0
    return False, None, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def run_student_single(model, tokenizer, rec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    t_pack0 = time.perf_counter()
    prompt = witness.certificate_prompt(rec)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=2048).to(device)
    prompt_tokens = int(enc["input_ids"].shape[1])
    pack_ms = (time.perf_counter() - t_pack0) * 1000.0

    n = len(rec["task"]["C"][0])
    max_new = dc.max_new_tokens_for_n(n, "cert") if n <= 24 else 320
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_inf0 = time.perf_counter()
    gen = model.generate(
        **enc,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    out_ids = gen[0, prompt_tokens:].tolist()
    completed = eos_id in out_ids
    if completed:
        out_ids = out_ids[: out_ids.index(eos_id)]
    txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()

    t_ver0 = time.perf_counter()
    cls = hc.classify_certificate_submission(rec, txt, completed=True, teacher_id="pocketgoblin-student")
    verify_ms = (time.perf_counter() - t_ver0) * 1000.0

    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": len(out_ids),
        "pack_ms": pack_ms,
        "infer_ms": infer_ms,
        "verify_ms": verify_ms,
        "mask_valid": bool(cls["mask_valid"]),
        "cert_valid": bool(cls["cert_valid"]),
        "parsed": cls["parsed"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--ledger-db", required=True, help="Private SQLite DB path outside Git")
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--student-dir", default=dc.DEFAULT_STUDENT_DIR)
    ap.add_argument("--roots-per-dim", type=int, default=8)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
    mem_timeline: dict[str, Any] = {}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    mem_timeline["before_load"] = {
        "cuda_alloc_mib": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "process_rss_mib": bpd_lora.query_process_rss_mib(),
        "nvidia_smi_used_mib": bpd_lora.query_nvidia_smi_used_mib(),
    }

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.student_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.student_dir, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mem_timeline["after_base_load"] = {
        "load_seconds": round(time.perf_counter() - t_load0, 3),
        "cuda_alloc_mib": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "cuda_reserved_mib": round(torch.cuda.memory_reserved(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "process_rss_mib": bpd_lora.query_process_rss_mib(),
        "nvidia_smi_used_mib": bpd_lora.query_nvidia_smi_used_mib(),
    }

    t_ad0 = time.perf_counter()
    peft_model = PeftModel.from_pretrained(base, args.adapter_dir).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    mem_timeline["after_adapter_attach"] = {
        "attach_seconds": round(time.perf_counter() - t_ad0, 3),
        "cuda_alloc_mib": round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "cuda_reserved_mib": round(torch.cuda.memory_reserved(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "process_rss_mib": bpd_lora.query_process_rss_mib(),
        "nvidia_smi_used_mib": bpd_lora.query_nvidia_smi_used_mib(),
    }
    model = peft_model.merge_and_unload()
    model.eval()

    # Warmup 1 generation before latency timing
    _ = run_student_single(model, tokenizer, witness.make_task("dev", 4, 0), device)

    # Benchmark lanes: standard capspike02-v1 structural transfer + large_dev n=48..128
    lanes: list[tuple[str, int, list[dict[str, Any]], bool]] = []
    for sp, dims in (
        ("dev", (4, 8, 12, 16)),
        ("transfer_mod", (4, 8, 12, 16)),
        ("transfer_dim", (24, 32)),
        ("transfer_joint", (24, 32)),
    ):
        for n in dims:
            recs = [witness.make_task(sp, n, i) for i in range(args.roots_per_dim)]
            lanes.append((sp, n, recs, True))
    for n in (48, 64, 96, 128):
        recs = [solver_large.make_large_task("large_dev", n, i) for i in range(args.roots_per_dim)]
        # n>=48 prompts exceed SmolLM2-135M compact prompt regime -> direct solver dispatch benchmarked cleanly
        lanes.append(("large_dev", n, recs, False))

    conn = init_private_ledger(Path(args.ledger_db))
    summary: dict[str, Any] = {}

    for sp, n, recs, run_llm in lanes:
        lane_key = f"{sp}/n{n}"
        st_rows, dir_rows = [], []

        for rec in recs:
            p = rec["task"]["p"]
            # Policy 1: Student-then-fallback (for n <= 32 where prompt fits SmolLM2-135M)
            if run_llm:
                st = run_student_single(model, tokenizer, rec, device)
                if st["cert_valid"]:
                    fb_ms = 0.0
                    final_ok = True
                    out_obj = st["parsed"]
                else:
                    final_ok, out_obj, fb_ms = classical_solve_and_certify(rec["task"])
                pre_total = st["pack_ms"] + st["infer_ms"] + st["verify_ms"] + fb_ms
                ep = {
                    "policy": "student_then_fallback", "split": sp, "n": n, "p": p,
                    "root": rec["root"], "task_sha256": rec["task_sha256"],
                    "prompt_tokens": st["prompt_tokens"], "output_tokens": st["output_tokens"],
                    "student_cert_ok": int(st["cert_valid"]), "final_verified": int(final_ok),
                    "pack_ms": st["pack_ms"], "infer_ms": st["infer_ms"],
                    "verify_ms": st["verify_ms"], "fallback_ms": fb_ms, "total_ms": pre_total,
                    "outcome_json": json.dumps({"ok": final_ok, "mask": out_obj["mask"] if out_obj else None}),
                }
                led_ms = log_episode(conn, ep)
                ep["ledger_ms"] = led_ms
                ep["e2e_ms"] = pre_total + led_ms
                ep["student_mask_ok"] = int(st["mask_valid"])
                st_rows.append(ep)

            # Policy 2: Direct classical solver dispatch + independent certificate verify + ledger write
            t_d0 = time.perf_counter()
            ok_d, cert_d, solve_ms = classical_solve_and_certify(rec["task"], large_budget_ms=200.0)
            ver_d_ms = 0.0
            if cert_d is not None:
                tv0 = time.perf_counter()
                assert witness.verify_certificate(rec["task"], cert_d)
                ver_d_ms = (time.perf_counter() - tv0) * 1000.0
            pre_d = (time.perf_counter() - t_d0) * 1000.0
            ep_d = {
                "policy": "direct_solver_dispatch", "split": sp, "n": n, "p": p,
                "root": rec["root"], "task_sha256": rec["task_sha256"],
                "prompt_tokens": 0, "output_tokens": 0,
                "student_cert_ok": 0, "final_verified": int(ok_d),
                "pack_ms": 0.0, "infer_ms": 0.0, "verify_ms": ver_d_ms,
                "fallback_ms": solve_ms, "total_ms": pre_d,
                "outcome_json": json.dumps({"ok": ok_d, "mask": cert_d["mask"] if cert_d else None}),
            }
            led_d_ms = log_episode(conn, ep_d)
            ep_d["ledger_ms"] = led_d_ms
            ep_d["e2e_ms"] = pre_d + led_d_ms
            dir_rows.append(ep_d)

        lane_summary: dict[str, Any] = {
            "split": sp, "n": n, "p": recs[0]["task"]["p"], "roots": len(recs),
            "direct_solver_dispatch": {
                "verified_rate": round(sum(r["final_verified"] for r in dir_rows) / len(dir_rows), 4),
                "median_solve_ms": round(statistics.median(r["fallback_ms"] for r in dir_rows), 3),
                "median_verify_ms": round(statistics.median(r["verify_ms"] for r in dir_rows), 4),
                "median_ledger_ms": round(statistics.median(r["ledger_ms"] for r in dir_rows), 3),
                "median_e2e_ms": round(statistics.median(r["e2e_ms"] for r in dir_rows), 3),
                "p95_e2e_ms": round(sorted(r["e2e_ms"] for r in dir_rows)[max(0, int(0.95 * len(dir_rows)) - 1)], 3),
            },
        }
        if st_rows:
            lane_summary["student_then_fallback"] = {
                "student_mask_rate": round(sum(r["student_mask_ok"] for r in st_rows) / len(st_rows), 4),
                "student_cert_rate": round(sum(r["student_cert_ok"] for r in st_rows) / len(st_rows), 4),
                "final_verified_rate": round(sum(r["final_verified"] for r in st_rows) / len(st_rows), 4),
                "median_pack_ms": round(statistics.median(r["pack_ms"] for r in st_rows), 3),
                "median_infer_ms": round(statistics.median(r["infer_ms"] for r in st_rows), 3),
                "median_verify_ms": round(statistics.median(r["verify_ms"] for r in st_rows), 4),
                "median_fallback_ms": round(statistics.median(r["fallback_ms"] for r in st_rows), 3),
                "median_ledger_ms": round(statistics.median(r["ledger_ms"] for r in st_rows), 3),
                "median_e2e_ms": round(statistics.median(r["e2e_ms"] for r in st_rows), 3),
                "p95_e2e_ms": round(sorted(r["e2e_ms"] for r in st_rows)[max(0, int(0.95 * len(st_rows)) - 1)], 3),
                "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in st_rows), 1),
                "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in st_rows), 1),
            }
        summary[lane_key] = lane_summary
        if st_rows:
            s_e2e = lane_summary["student_then_fallback"]["median_e2e_ms"]
            s_cert = lane_summary["student_then_fallback"]["student_cert_rate"]
            d_e2e = lane_summary["direct_solver_dispatch"]["median_e2e_ms"]
            print(f"[PG {lane_key:18s}] student_cert={s_cert:.2f} student+fb={s_e2e:7.2f}ms vs direct={d_e2e:7.2f}ms", flush=True)
        else:
            d_ok = lane_summary["direct_solver_dispatch"]["verified_rate"]
            d_e2e = lane_summary["direct_solver_dispatch"]["median_e2e_ms"]
            print(f"[PG {lane_key:18s}] direct_isd_200ms ok={d_ok:.2f} e2e={d_e2e:7.2f}ms", flush=True)

    conn.close()
    mem_timeline["peak_during_inference"] = {
        "cuda_peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0,
        "process_rss_mib": bpd_lora.query_process_rss_mib(),
        "nvidia_smi_used_mib": bpd_lora.query_nvidia_smi_used_mib(),
    }

    receipt = {
        "schema": "capspike02b-pocketgoblin-e2e-latency-memory/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "student_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "adapter_name": Path(args.adapter_dir).name,
        "device": str(device),
        "paid_api_spend_usd": 0.0,
        "resident_memory_timeline": mem_timeline,
        "lanes": summary,
    }
    rpath = Path(args.receipt)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[bench_pocketgoblin] wrote receipt to {rpath}", flush=True)


if __name__ == "__main__":
    main()
