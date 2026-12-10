"""CAPSPIKE-02B: Free-tier ($0.00) Tinker explicit arithmetic & search certificate harvester.

Collects explicit verified JSON certificates from the existing specialized Inkling adapter
(`capspike01-phase5-research-final` via ephemeral TrainingClient->SamplingClient snapshot,
consuming zero permanent checkpoint slots and $0.00 spend) and paired base Inkling baseline.

Strictly preserves teacher submissions (no oracle repair/substitution), retains all valid and
invalid submissions in a private JSONL ledger outside Git, logs exact attrition breakdown
(truncation, JSON parse error, schema/type error, invalid mask, valid-mask-bad-arithmetic),
and writes a scrubbed public receipt JSON.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import search_cert
import witness

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_SPECIALIZED_CKPT = os.getenv("CAPSPIKE02_SPECIALIZED_CKPT", "")


def _require_free_model(model: str) -> None:
    if model != FREE_MODEL or not model.endswith(":free"):
        raise ValueError(f"Refusing non-free model: {model!r}")


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
        return False
    s = f"{type(exc).__name__} {exc}".lower()
    return any(
        tok in s
        for tok in ("rate", "429", "timeout", "timed out", "temporar", "502", "503", "504", "500", "connection", "reset", "overloaded", "unavailable")
    )


def call_with_retry(fn, *, label: str = "tinker_call", max_attempts: int = 8, base_delay: float = 3.0):
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = min(90.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
            print(f"[retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {exc}; sleeping {delay:.1f}s", file=sys.stderr, flush=True)
            time.sleep(delay)
    raise last_exc


def check_zero_spend_preflight(tinker, model: str) -> dict[str, Any]:
    _require_free_model(model)
    rc = tinker.RestClient()
    caps = call_with_retry(lambda: rc.get_server_capabilities().result(), label="get_server_capabilities")
    matched = [m for m in caps.supported_models if getattr(m, "model_name", None) == model]
    if not matched or not matched[0].trainable or not matched[0].sampleable:
        raise RuntimeError(f"Free model {model!r} is not both trainable and sampleable")
    admin_cls = getattr(tinker, "AdminClient", None)
    admin = admin_cls() if admin_cls is not None else rc
    storage = call_with_retry(lambda: admin.get_current_checkpoint_storage_usage().result(), label="storage_usage")
    rate = float(getattr(storage, "effective_rate_usd_per_gigabyte_month", -1.0))
    items = getattr(storage, "data", []) or []
    est_cost = sum(float(getattr(it, "estimated_monthly_cost_usd", 0.0) or 0.0) for it in items)
    ckpt_count = sum(int(getattr(it, "checkpoint_count", 0) or 0) for it in items)
    if rate != 0.0 or est_cost != 0.0:
        raise RuntimeError(f"Refusing non-zero storage rate={rate}, est_cost={est_cost}")
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=1)).isoformat()
    end = (today + datetime.timedelta(days=1)).isoformat()
    billing = call_with_retry(lambda: admin.get_billing_usage(start, end).result(), label="billing_usage")
    bill_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in (getattr(billing, "data", []) or []))
    return {
        "model": model,
        "max_context_length": int(matched[0].max_context_length),
        "storage_rate_usd_per_gb_month": rate,
        "storage_estimated_monthly_cost_usd": est_cost,
        "checkpoint_count": ckpt_count,
        "billing_window_start": start,
        "billing_window_end": end,
        "billing_window_cost_usd": bill_usd,
    }


def extract_text_and_thinking(message: Any) -> tuple[str, int]:
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, str):
        return content, 0
    if isinstance(content, list):
        texts, t_chars = [], 0
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif part.get("type") == "thinking" and isinstance(part.get("thinking"), str):
                t_chars += len(part["thinking"])
        return "".join(texts), t_chars
    return "", 0


def parse_json_submission(raw_text: str) -> tuple[Any | None, str]:
    """Strictly parse a submitted JSON object without repairing its contents."""
    s = raw_text.strip()
    if not s:
        return None, "empty"
    # Direct JSON parse first
    try:
        obj = json.loads(s)
        return obj, "raw_json"
    except Exception:
        pass
    # Single fenced code block extraction (no content modification)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            return obj, "fenced_json"
        except Exception:
            pass
    # Outermost braces if text has brief preamble/postscript
    first, last = s.find("{"), s.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(s[first : last + 1])
            return obj, "brace_slice_json"
        except Exception:
            pass
    return None, "json_parse_failed"


def classify_certificate_submission(
    record: dict[str, Any],
    raw_text: str,
    completed: bool,
    teacher_id: str,
) -> dict[str, Any]:
    """Classify arithmetic certificate submission with zero oracle repair."""
    task = record["task"]
    if not completed:
        return {
            "category": "truncated_incomplete",
            "parse_mode": "not_completed",
            "parsed": None,
            "mask_valid": False,
            "cert_valid": False,
            "admitted": False,
            "admitted_record": None,
        }
    parsed, parse_mode = parse_json_submission(raw_text)
    if parsed is None:
        return {
            "category": "json_parse_failed",
            "parse_mode": parse_mode,
            "parsed": None,
            "mask_valid": False,
            "cert_valid": False,
            "admitted": False,
            "admitted_record": None,
        }
    if not isinstance(parsed, dict) or set(parsed) != {"mask", "order", "residues"}:
        mask_ok = isinstance(parsed, dict) and isinstance(parsed.get("mask"), str) and witness.verify(task, parsed["mask"])
        return {
            "category": "schema_or_type_error",
            "parse_mode": parse_mode,
            "parsed": parsed,
            "mask_valid": bool(mask_ok),
            "cert_valid": False,
            "admitted": False,
            "admitted_record": None,
        }
    mask_ok = witness.verify(task, parsed.get("mask"))
    cert_ok = witness.verify_certificate(task, parsed)
    admitted_rec = witness.admit_teacher(record, parsed, completed, teacher_id) if record.get("split") == "train" else None
    if cert_ok:
        cat = "admitted_valid_certificate" if (record.get("split") != "train" or admitted_rec is not None) else "provenance_rejected"
    elif mask_ok:
        cat = "valid_mask_bad_certificate_arithmetic"
    else:
        cat = "mask_invalid_wrong_sum_or_weight"
    return {
        "category": cat,
        "parse_mode": parse_mode,
        "parsed": parsed,
        "mask_valid": bool(mask_ok),
        "cert_valid": bool(cert_ok),
        "admitted": bool(admitted_rec is not None),
        "admitted_record": admitted_rec,
    }


def classify_search_cert_submission(
    record: dict[str, Any],
    raw_text: str,
    completed: bool,
) -> dict[str, Any]:
    task = record["task"]
    if not completed:
        return {"category": "truncated_incomplete", "parse_mode": "not_completed", "valid": False, "reason": "truncated", "mask_valid": False, "parsed": None}
    parsed, parse_mode = parse_json_submission(raw_text)
    if parsed is None:
        return {"category": "json_parse_failed", "parse_mode": parse_mode, "valid": False, "reason": "json_parse_failed", "mask_valid": False, "parsed": None}
    ok, reason, stats = search_cert.verify_search_certificate_detailed(task, parsed)
    mask_ok = False
    if isinstance(parsed, dict) and isinstance(parsed.get("outcome"), dict):
        mask_ok = witness.verify(task, parsed["outcome"].get("mask"))
    if ok:
        cat = "valid_search_certificate"
    elif mask_ok:
        cat = "valid_mask_invalid_search_trace"
    else:
        cat = "invalid_search_certificate"
    return {
        "category": cat,
        "parse_mode": parse_mode,
        "valid": bool(ok),
        "reason": reason,
        "stats": stats,
        "mask_valid": bool(mask_ok),
        "parsed": parsed,
    }


def sample_records(
    tinker,
    sampler,
    renderer,
    records: list[dict[str, Any]],
    *,
    prompt_fn,
    effort: float,
    max_tokens: int,
    temperature: float,
    concurrency: int,
    stage: str,
    teacher_id: str,
    mode: str,
    ledger_path: Path,
    existing_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    todo = [r for r in records if (stage, r["root"]) not in existing_keys]
    stop_seqs = renderer.get_stop_sequences()
    sp = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop_seqs)
    rows_out: list[dict[str, Any]] = []

    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("stage") == stage:
                    rows_out.append(row)

    print(f"[{stage}] total={len(records)} cached={len(records)-len(todo)} todo={len(todo)} mode={mode}", flush=True)
    step = max(1, int(concurrency))
    for start in range(0, len(todo), step):
        chunk = todo[start : start + step]
        pending = []
        t_chunk = time.perf_counter()
        for rec in chunk:
            prompt_str = prompt_fn(rec)
            inp = renderer.build_generation_prompt([{"role": "user", "content": prompt_str}], effort=effort)
            in_toks = len(inp.to_ints())
            fut = call_with_retry(
                lambda inp=inp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp),
                label=f"submit:{stage}:{rec['root']}",
            )
            pending.append((rec, inp, in_toks, fut, time.perf_counter()))

        with ledger_path.open("a", encoding="utf-8") as fh:
            for rec, inp, in_toks, fut, t_sub in pending:
                try:
                    seqs = fut.result(timeout=300).sequences
                except Exception as exc:
                    if not _is_retryable(exc):
                        raise
                    seqs = call_with_retry(
                        lambda inp=inp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp).result(timeout=300).sequences,
                        label=f"retry:{stage}:{rec['root']}",
                    )
                latency_ms = round((time.perf_counter() - t_sub) * 1000.0, 2)
                seq = seqs[0]
                stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
                completed = stop_reason == "stop"
                try:
                    msg, parse_term = renderer.parse_response(seq.tokens)
                    term_str = getattr(parse_term, "value", str(parse_term))
                    answer_text, thinking_chars = extract_text_and_thinking(msg)
                except Exception:
                    answer_text, thinking_chars, term_str = "", 0, "parse_error"

                if mode == "arithmetic_cert":
                    cls = classify_certificate_submission(rec, answer_text, completed, teacher_id)
                else:
                    cls = classify_search_cert_submission(rec, answer_text, completed)

                row = {
                    "stage": stage,
                    "mode": mode,
                    "teacher_id": teacher_id,
                    "root": rec["root"],
                    "split": rec["split"],
                    "n": len(rec["task"]["C"][0]),
                    "p": rec["task"]["p"],
                    "k": rec["task"]["k"],
                    "r": len(rec["task"]["C"]),
                    "task_sha256": rec["task_sha256"],
                    "stop_reason": stop_reason,
                    "completed": completed,
                    "parse_termination": term_str,
                    "input_tokens": in_toks,
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": thinking_chars,
                    "latency_ms": latency_ms,
                    "raw_text": answer_text,
                    **cls,
                }
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                rows_out.append(row)
                existing_keys.add((stage, rec["root"]))

        done_n = min(len(todo), start + step)
        ok_chunk = sum(1 for r in rows_out[-len(chunk):] if r.get("cert_valid") or r.get("valid"))
        print(f"  [{stage}] {done_n}/{len(todo)} done ({time.perf_counter()-t_chunk:.1f}s) chunk_cert_ok={ok_chunk}/{len(chunk)}", flush=True)

    return rows_out


def summarize_stage(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    by_n: dict[str, Any] = {}
    dims = sorted({int(r["n"]) for r in rows})
    for n in dims:
        sub = [r for r in rows if int(r["n"]) == n]
        cats: dict[str, int] = {}
        for r in sub:
            c = r["category"]
            cats[c] = cats.get(c, 0) + 1
        cert_ok = sum(1 for r in sub if (r.get("cert_valid") if mode == "arithmetic_cert" else r.get("valid")))
        mask_ok = sum(1 for r in sub if r.get("mask_valid"))
        comp = sum(1 for r in sub if r.get("completed"))
        mean_out = sum(int(r.get("output_tokens", 0)) for r in sub) / max(1, len(sub))
        mean_lat = sum(float(r.get("latency_ms", 0.0)) for r in sub) / max(1, len(sub))
        by_n[str(n)] = {
            "count": len(sub),
            "completed": comp,
            "completion_rate": round(comp / max(1, len(sub)), 6),
            "mask_valid": mask_ok,
            "mask_valid_rate": round(mask_ok / max(1, len(sub)), 6),
            "cert_valid": cert_ok,
            "cert_acceptance_rate": round(cert_ok / max(1, len(sub)), 6),
            "mean_output_tokens": round(mean_out, 1),
            "mean_latency_ms": round(mean_lat, 1),
            "categories": dict(sorted(cats.items())),
        }
    tot = len(rows)
    tot_cert = sum(1 for r in rows if (r.get("cert_valid") if mode == "arithmetic_cert" else r.get("valid")))
    tot_mask = sum(1 for r in rows if r.get("mask_valid"))
    tot_comp = sum(1 for r in rows if r.get("completed"))
    tot_cats: dict[str, int] = {}
    for r in rows:
        tot_cats[r["category"]] = tot_cats.get(r["category"], 0) + 1
    return {
        "total": tot,
        "completed": tot_comp,
        "completion_rate": round(tot_comp / max(1, tot), 6),
        "mask_valid": tot_mask,
        "mask_valid_rate": round(tot_mask / max(1, tot), 6),
        "cert_valid": tot_cert,
        "cert_acceptance_rate": round(tot_cert / max(1, tot), 6),
        "mean_output_tokens": round(sum(int(r.get("output_tokens", 0)) for r in rows) / max(1, tot), 1),
        "categories": dict(sorted(tot_cats.items())),
        "by_n": by_n,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True, help="Private JSONL ledger path outside Git")
    ap.add_argument("--receipt", required=True, help="Scrubbed public receipt JSON path")
    ap.add_argument("--train-per-dim", type=int, default=96)
    ap.add_argument("--dev-per-dim", type=int, default=16)
    ap.add_argument("--search-pilot-per-dim", type=int, default=8)
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--checkpoint-path", default=DEFAULT_SPECIALIZED_CKPT)
    ap.add_argument("--teacher-id", default="capspike01-phase5-research-final")
    ap.add_argument("--execute-free", action="store_true")
    ap.add_argument("--free-storage-checked", action="store_true")
    args = ap.parse_args()

    if not args.execute_free or not args.free_storage_checked:
        raise SystemExit("Pass --execute-free and --free-storage-checked")
    if not os.getenv("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY missing")
    if not args.checkpoint_path:
        raise SystemExit("Pass --checkpoint-path or set CAPSPIKE02_SPECIALIZED_CKPT")

    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = Path(args.receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)

    pre = check_zero_spend_preflight(tinker, FREE_MODEL)
    print(f"[preflight] free_tier=OK billing=${pre['billing_window_cost_usd']:.4f} ckpts={pre['checkpoint_count']}", flush=True)

    existing_keys: set[tuple[str, str]] = set()
    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_keys.add((r["stage"], r["root"]))

    sc = tinker.ServiceClient()
    tok = get_tokenizer(FREE_MODEL)
    renderer_name = model_info.get_recommended_renderer_name(FREE_MODEL)
    renderer = get_renderer(renderer_name, tok)

    # 1. Load existing specialized Inkling adapter into ephemeral free sampling client (0 permanent slots)
    print(f"[load] creating ephemeral sampler for specialized adapter {args.teacher_id}...", flush=True)
    tc = call_with_retry(
        lambda: sc.create_training_client_from_state(path=args.checkpoint_path).result(),
        label="create_training_client_from_state",
    )
    info = tc.get_info()
    spec_sampler = call_with_retry(
        lambda: tc.save_weights_and_get_sampling_client().result(),
        label="save_weights_and_get_sampling_client",
    )
    base_sampler = call_with_retry(
        lambda: sc.create_sampling_client(base_model=FREE_MODEL),
        label="base_sampling_client",
    )

    # Build deterministic record lists
    train_recs = [witness.make_task("train", n, i) for n in (4, 8, 12, 16) for i in range(args.train_per_dim)]
    dev_recs = [witness.make_task("dev", n, i) for n in (4, 8, 12, 16) for i in range(args.dev_per_dim)]
    # Disjoint search-certificate pilot indices (96..96+search_pilot_per_dim-1 on train)
    pilot_start = max(args.train_per_dim, 96)
    search_recs = [
        witness.make_task("train", n, pilot_start + i)
        for n in (4, 8, 12, 16)
        for i in range(args.search_pilot_per_dim)
    ]

    # Harvest train arithmetic certificates (specialized Inkling)
    train_rows = sample_records(
        tinker, spec_sampler, renderer, train_recs,
        prompt_fn=witness.certificate_prompt,
        effort=args.effort, max_tokens=args.max_tokens, temperature=args.temperature,
        concurrency=args.concurrency, stage="specialized_train_arith_cert",
        teacher_id=args.teacher_id, mode="arithmetic_cert",
        ledger_path=ledger_path, existing_keys=existing_keys,
    )

    # Paired dev arithmetic certificate baseline (specialized vs base)
    dev_spec_rows = sample_records(
        tinker, spec_sampler, renderer, dev_recs,
        prompt_fn=witness.certificate_prompt,
        effort=args.effort, max_tokens=args.max_tokens, temperature=args.temperature,
        concurrency=args.concurrency, stage="specialized_dev_arith_cert",
        teacher_id=args.teacher_id, mode="arithmetic_cert",
        ledger_path=ledger_path, existing_keys=existing_keys,
    )
    dev_base_rows = sample_records(
        tinker, base_sampler, renderer, dev_recs,
        prompt_fn=witness.certificate_prompt,
        effort=args.effort, max_tokens=args.max_tokens, temperature=args.temperature,
        concurrency=args.concurrency, stage="base_dev_arith_cert",
        teacher_id="inkling-2-mini-base-free", mode="arithmetic_cert",
        ledger_path=ledger_path, existing_keys=existing_keys,
    )

    # Search-decision certificate pilot (specialized Inkling)
    search_rows = sample_records(
        tinker, spec_sampler, renderer, search_recs,
        prompt_fn=search_cert.search_certificate_prompt,
        effort=args.effort, max_tokens=args.max_tokens, temperature=args.temperature,
        concurrency=args.concurrency, stage="specialized_train_search_cert_pilot",
        teacher_id=args.teacher_id, mode="search_cert",
        ledger_path=ledger_path, existing_keys=existing_keys,
    )

    post = check_zero_spend_preflight(tinker, FREE_MODEL)
    billing_delta = round(post["billing_window_cost_usd"] - pre["billing_window_cost_usd"], 6)
    ckpt_delta = post["checkpoint_count"] - pre["checkpoint_count"]
    print(f"[postflight] billing_delta=${billing_delta:.6f} ckpt_delta={ckpt_delta}", flush=True)

    receipt = {
        "schema": "capspike02b-teacher-certificate-harvest/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": FREE_MODEL,
        "teacher_id": args.teacher_id,
        "teacher_provenance": {
            "checkpoint_name": args.teacher_id,
            "checkpoint_uri_sha256": hashlib.sha256(args.checkpoint_path.encode()).hexdigest(),
            "checkpoint_type": "external_weights_loaded_to_ephemeral_sampler",
            "is_lora": bool(getattr(info, "is_lora", True)),
            "lora_rank": int(getattr(info, "lora_rank", 32)),
            "renderer": renderer_name,
        },
        "sampling_params": {
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "train_per_dim": args.train_per_dim,
            "dev_per_dim": args.dev_per_dim,
            "search_pilot_per_dim": args.search_pilot_per_dim,
        },
        "zero_spend_guard": {
            "pre_billing_window_cost_usd": pre["billing_window_cost_usd"],
            "post_billing_window_cost_usd": post["billing_window_cost_usd"],
            "billing_delta_usd": billing_delta,
            "storage_rate_usd_per_gb_month": post["storage_rate_usd_per_gb_month"],
            "pre_checkpoint_count": pre["checkpoint_count"],
            "post_checkpoint_count": post["checkpoint_count"],
            "checkpoint_count_delta": ckpt_delta,
        },
        "summaries": {
            "specialized_train_arith_cert": summarize_stage(train_rows, "arithmetic_cert"),
            "specialized_dev_arith_cert": summarize_stage(dev_spec_rows, "arithmetic_cert"),
            "base_dev_arith_cert": summarize_stage(dev_base_rows, "arithmetic_cert"),
            "specialized_train_search_cert_pilot": summarize_stage(search_rows, "search_cert"),
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] wrote scrubbed receipt to {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
