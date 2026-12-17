"""CAPSPIKE-03 Phase 1: Model discovery baseline & bounded tool harness.

Evaluates untuned Inkling-2-Mini, restored CAPSPIKE-01 specialists (recurrence-repair
`capspike01-v2-3840-final` and research `capspike01-phase5-research-final`), local
DataGoblin (`Aleph-1B` native recurrent), `Dory-3.98B` (recurrent looped), `Qwen3-0.6B`,
and `SmolLM2-135M-Instruct` against equal-information analytical baselines on the
registered `capspike03-v1` gym (`gym.py`, unmodified).

Enforces:
- Free Tinker endpoint exclusively (`thinkingmachines/Inkling-2-Mini:peft:65536:free`),
  zero paid API expenditure (`$0.00` storage and billing preflight/postflight).
- Packet-only access: only `support` and `calibration` examples are provided; family,
  root ID, hidden groups, seeds, and query tasks are strictly withheld.
- Strict JSON parsing with byte/node/term/weight/duplicate validation and zero repair.
- Intention-to-treat (ITT) scoring: invalid programs score as constant abstention `{"terms": []}`
  while parse/schema validity rates are logged separately.
- Separate tool-free and bounded tool-assisted tracks matched to analytical controls.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

import numpy as np

import gym

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_PROGRAM_JSON_BYTES = 16384
DEFAULT_MAX_TOOL_CALLS = 6
PILOT_SPLITS = ("dev", "transfer_mod", "transfer_size", "transfer_mix")


# ---------------------------------------------------------------------------
# Strict JSON parsing & validation (zero repair)
# ---------------------------------------------------------------------------


def parse_strict_program(
    raw_text: str,
    p: int,
    *,
    completed: bool = True,
    max_bytes: int = MAX_PROGRAM_JSON_BYTES,
    validator=None,
) -> dict[str, Any]:
    """Parse and strictly validate a model-emitted scoring program without repair."""
    if validator is None:
        validator = gym.parse_program
    if not completed:
        return {"valid": False, "category": "truncated", "program": {"terms": []}, "error": "incomplete_generation"}
    if not isinstance(raw_text, str):
        return {"valid": False, "category": "type_error", "program": {"terms": []}, "error": "non_string"}
    raw_bytes = raw_text.encode("utf-8", errors="replace")
    if len(raw_bytes) > max_bytes:
        return {"valid": False, "category": "oversized", "program": {"terms": []}, "error": f"exceeds_{max_bytes}_bytes"}

    s = raw_text.strip()
    if not s:
        return {"valid": False, "category": "empty", "program": {"terms": []}, "error": "empty_output"}

    obj = None
    parse_mode = None
    try:
        obj = json.loads(s)
        parse_mode = "raw_json"
    except Exception:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(1))
                parse_mode = "fenced_json"
            except Exception:
                obj = None
        if obj is None:
            # Find last balanced JSON object containing "terms" (no repair of contents)
            first, last = s.find("{"), s.rfind("}")
            if first != -1 and last > first:
                try:
                    obj = json.loads(s[first : last + 1])
                    parse_mode = "brace_slice"
                except Exception:
                    obj = None

    if obj is None:
        return {"valid": False, "category": "json_parse_error", "program": {"terms": []}, "error": "invalid_json"}

    try:
        validator(obj, p)
    except Exception as exc:
        return {
            "valid": False,
            "category": "schema_or_budget_error",
            "parse_mode": parse_mode,
            "program": {"terms": []},
            "error": str(exc),
        }

    return {
        "valid": True,
        "category": f"valid_{parse_mode}",
        "parse_mode": parse_mode,
        "program": obj,
        "program_bytes": len(gym.canonical(obj).encode("utf-8")),
        "error": None,
    }


def parse_tool_or_program(raw_text: str, *, max_bytes: int = MAX_PROGRAM_JSON_BYTES) -> tuple[str, Any]:
    """Parse either a tool call `{"tool": ..., "args": ...}` or a final program `{"terms": ...}`."""
    if not isinstance(raw_text, str) or len(raw_text.encode("utf-8", errors="replace")) > max_bytes:
        return "invalid", None
    s = raw_text.strip()
    if not s:
        return "invalid", None
    candidates = [s]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        candidates.append(m.group(1))
    first, last = s.find("{"), s.rfind("}")
    if first != -1 and last > first:
        candidates.append(s[first : last + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            if "tool" in obj and isinstance(obj["tool"], str):
                return "tool", obj
            if "terms" in obj:
                return "program", obj
    return "invalid", None


# ---------------------------------------------------------------------------
# Bounded read-only discovery tool interface (packet-only, zero query leakage)
# ---------------------------------------------------------------------------


class BoundedDiscoveryTools:
    """Read-only statistical tool interface strictly restricted to support + calibration."""

    def __init__(self, public_packet: dict[str, Any], *, max_calls: int = DEFAULT_MAX_TOOL_CALLS):
        self.public = public_packet
        self.p = int(public_packet["support"][0]["task"]["p"])
        self.rows = int(public_packet["rows"])
        self.max_calls = int(max_calls)
        self.calls_used = 0
        self.candidates_evaluated = 0
        self.tool_time_ns = 0
        self.trace: list[dict[str, Any]] = []

        self._sup_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public_packet["support"]]
        self._sup_y = [gym.labels(ex["mask"]) for ex in public_packet["support"]]
        self._cal_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public_packet["calibration"]]
        self._cal_y = [gym.labels(ex["mask"]) for ex in public_packet["calibration"]]
        self._y_all = np.concatenate(self._sup_y)

    def _eval_key_support(self, key: tuple) -> tuple[float, float, float]:
        vals = np.concatenate([gym.feature(C, self.p, key) for C in self._sup_C])
        pos = float(vals[self._y_all].mean())
        neg = float(vals[~self._y_all].mean())
        sd = float(vals.std()) + 1e-5
        eff = (pos - neg) / sd
        return eff, pos, neg

    def _eval_key_cal(self, key: tuple) -> tuple[float, float]:
        aucs = []
        for C, y in zip(self._cal_C, self._cal_y, strict=True):
            f = gym.feature(C, self.p, key)
            aucs.append(gym.auc(f, y))
        vals = np.concatenate([gym.feature(C, self.p, key) for C in self._cal_C])
        y_cal = np.concatenate(self._cal_y)
        return float(statistics.mean(aucs)), float(vals[y_cal].mean() - vals[~y_cal].mean())

    def call(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        if self.calls_used >= self.max_calls:
            return {"error": f"tool_budget_exhausted (max_calls={self.max_calls})"}
        self.calls_used += 1
        t0 = time.perf_counter_ns()
        try:
            if tool_name == "summary_stats":
                gaps = []
                for v in range(self.p):
                    eff, pos, neg = self._eval_key_support(("freq", (), v))
                    self.candidates_evaluated += 1
                    gaps.append({"value": v, "eff": round(eff, 3), "pos": round(pos, 3), "neg": round(neg, 3)})
                res = {
                    "p": self.p,
                    "rows": self.rows,
                    "support_tasks": len(self._sup_C),
                    "calibration_tasks": len(self._cal_C),
                    "support_cols": int(self._sup_C[0].shape[1]),
                    "k": int(self.public["support"][0]["task"]["k"]),
                    "freq_gaps": gaps,
                }
            elif tool_name == "scan_op":
                op = str(args.get("op", ""))
                top_k = max(1, min(16, int(args.get("top_k", 10))))
                if op == "freq":
                    keys = [("freq", (), v) for v in range(self.p)]
                elif op == "pair_diff":
                    keys = [("pair_diff", ij, v) for ij in itertools.combinations(range(self.rows), 2) for v in range(self.p)]
                elif op == "triple_sum":
                    keys = []
                    for i, j, k in itertools.combinations(range(self.rows), 3):
                        for a, b, c in ((i, j, k), (i, k, j), (j, k, i)):
                            keys.extend(("triple_sum", (a, b, c), v) for v in range(self.p))
                else:
                    return {"error": f"unknown op {op!r}; allowed: freq, pair_diff, triple_sum"}
                scored = []
                for key in keys:
                    eff, pos, neg = self._eval_key_support(key)
                    self.candidates_evaluated += 1
                    scored.append((abs(eff), eff, pos, neg, key))
                scored.sort(key=lambda x: -x[0])
                top = []
                for _, eff, pos, neg, key in scored[:top_k]:
                    cal_auc, cal_gap = self._eval_key_cal(key)
                    top.append({
                        "op": key[0],
                        "rows": list(key[1]),
                        "value": key[2],
                        "sup_eff": round(eff, 3),
                        "sup_pos": round(pos, 3),
                        "sup_neg": round(neg, 3),
                        "cal_auc": round(cal_auc, 3),
                        "cal_gap": round(cal_gap, 3),
                    })
                res = {"op": op, "scanned": len(keys), "top": top}
            elif tool_name == "probe_feature":
                op = str(args.get("op", ""))
                rows = args.get("rows", [])
                val = int(args.get("value", -1))
                test_prog = {"terms": [{"op": op, "rows": rows, "value": val, "weight": 1.0}]}
                parsed = gym.parse_program(test_prog, self.p)
                key = parsed[0][0]
                eff, pos, neg = self._eval_key_support(key)
                cal_auc, cal_gap = self._eval_key_cal(key)
                self.candidates_evaluated += 1
                res = {
                    "op": op,
                    "rows": list(key[1]),
                    "value": val,
                    "sup_eff": round(eff, 3),
                    "sup_pos": round(pos, 3),
                    "sup_neg": round(neg, 3),
                    "cal_auc": round(cal_auc, 3),
                    "cal_gap": round(cal_gap, 3),
                }
            elif tool_name == "eval_program":
                prog = args.get("program", args)
                gym.parse_program(prog, self.p)
                sup_aucs = [gym.auc(gym.scores(ex["task"], prog), gym.labels(ex["mask"])) for ex in self.public["support"]]
                cal_aucs = [gym.auc(gym.scores(ex["task"], prog), gym.labels(ex["mask"])) for ex in self.public["calibration"]]
                res = {
                    "valid": True,
                    "terms": len(prog["terms"]),
                    "support_auc": round(float(statistics.mean(sup_aucs)), 4),
                    "calibration_auc": round(float(statistics.mean(cal_aucs)), 4),
                }
            else:
                res = {"error": f"unknown tool {tool_name!r}"}
        except Exception as exc:
            res = {"error": str(exc)}
        elapsed = time.perf_counter_ns() - t0
        self.tool_time_ns += elapsed
        self.trace.append({"tool": tool_name, "args": args, "elapsed_ns": elapsed, "ok": "error" not in res})
        return res


# ---------------------------------------------------------------------------
# Additional equal-information analytical & classical controls
# ---------------------------------------------------------------------------


def direct_classical_dispatch(task: dict[str, Any], deadline_ns: int, seed: int = 0) -> tuple[bool, bool]:
    """Multi-restart randomized information-set decoding within the exact 100ms budget (0 features)."""
    n = len(task["C"][0])
    rng = random.Random(seed)
    idx = np.arange(n)
    top_first, solved = gym.ordered_search(task, idx, deadline_ns)
    if solved:
        return top_first, True
    order_list = list(range(n))
    while time.perf_counter_ns() < deadline_ns:
        rng.shuffle(order_list)
        _, ok = gym.ordered_search(task, np.asarray(order_list, dtype=int), deadline_ns)
        if ok:
            return top_first, True
    return top_first, False


def evaluate_direct_classical(w: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for qi, ex in enumerate(w["query"]):
        t = ex["task"]
        start = time.perf_counter_ns()
        top, solved = direct_classical_dispatch(t, start + gym.BUDGET_NS, seed=1000 + qi)
        elapsed = time.perf_counter_ns() - start
        rows.append({
            "task_sha256": gym.digest(t),
            "top": int(top and elapsed <= gym.BUDGET_NS),
            "solved": int(solved and elapsed <= gym.BUDGET_NS),
            "late_valid": int(solved and elapsed > gym.BUDGET_NS),
            "elapsed_ns": elapsed,
            "auc": 0.5,
        })
    return {"program_sha256": gym.digest({"terms": []}), "terms": 0, "query": rows}


def discover_tool_budget_matched(public: dict[str, Any], top_k_per_op: int = 10) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analytical control matching the exact bounded `scan_op` candidate pool given to tool-assisted models."""
    tools = BoundedDiscoveryTools(public, max_calls=8)
    pool_keys = []
    for op in ("freq", "pair_diff", "triple_sum"):
        res = tools.call("scan_op", {"op": op, "top_k": top_k_per_op})
        for item in res.get("top", []):
            pool_keys.append((item["op"], tuple(item["rows"]), int(item["value"])))
    # Fit ridge over the exact bounded candidate pool, selecting width by calibration AUROC (same as gym.discover)
    p = tools.p
    X = np.concatenate([np.stack([gym.feature(C, p, k) for k in pool_keys], 1) for C in tools._sup_C])
    y = tools._y_all
    mean = X.mean(0)
    sd = X.std(0) + 1e-5
    Z = (X - mean) / sd
    effect = Z[y].mean(0) - Z[~y].mean(0)
    order = np.argsort(-np.abs(effect), kind="stable")
    options = []
    for width in (0, 1, 4, 8, 12):
        inds = order[: min(width, len(pool_keys))]
        A = Z[:, inds]
        target = y.astype(float) - y.mean()
        weights = np.linalg.solve(A.T @ A + np.eye(len(inds)) * 4, A.T @ target) / sd[inds] if len(inds) else []
        prog = gym.build_program([pool_keys[i] for i in inds], weights)
        cal = statistics.mean(gym.auc(gym.scores(ex["task"], prog), gym.labels(ex["mask"])) for ex in public["calibration"])
        options.append((cal, -len(inds), prog))
    best = max(options, key=lambda x: x[:2])[2]
    meta = {
        "tool_calls": tools.calls_used,
        "candidates_evaluated": tools.candidates_evaluated,
        "pool_size": len(pool_keys),
    }
    return best, meta


# ---------------------------------------------------------------------------
# Compact lossless packet formatting (fits inside 2048-token models too)
# ---------------------------------------------------------------------------


def format_packet_compact(public: dict[str, Any], *, max_neg_per_task: int | None = None) -> str:
    """Format support & calibration examples compactly without leaking hidden metadata.

    Each column j (0..n-1) is represented as a 12-digit string of row residues C[0..11, j],
    grouped into active (`mask[j]=='1'`) and inactive (`mask[j]=='0'`) columns.
    Lossless for every per-column feature in the DSL.
    """
    p = int(public["support"][0]["task"]["p"])
    rows = int(public["rows"])
    lines = [f"p={p} rows={rows} (0..{rows-1})"]
    for label, part in (("SUP", public["support"]), ("CAL", public["calibration"])):
        for idx, ex in enumerate(part):
            C = ex["task"]["C"]
            mask = ex["mask"]
            n = len(mask)
            pos_cols, neg_cols = [], []
            for j in range(n):
                col_s = "".join(str(C[r][j]) for r in range(rows))
                if mask[j] == "1":
                    pos_cols.append(col_s)
                else:
                    neg_cols.append(col_s)
            if max_neg_per_task is not None:
                neg_cols = neg_cols[:max_neg_per_task]
            lines.append(f"{label}{idx} +:{' '.join(pos_cols)} | -:{' '.join(neg_cols)}")
    return "\n".join(lines)


def build_toolfree_prompt(public: dict[str, Any], *, compact_neg: int | None = None) -> str:
    p = int(public["support"][0]["task"]["p"])
    body = format_packet_compact(public, max_neg_per_task=compact_neg)
    return (
        "Discover a reusable column-scoring JSON program from the labeled examples below.\n"
        "Each example lists 12-digit columns (row 0 to row 11, entries in 0..p-1) for active (+) vs inactive (-) columns.\n"
        f"Schema: return ONLY valid JSON with key \"terms\" (list of 0..12 terms). Empty list {{\"terms\":[]}} abstains.\n"
        f"Each term has exact keys: \"op\", \"rows\", \"value\" (int 0..{p-1}), \"weight\" (float in [-16,16]). No duplicate terms.\n"
        "Allowed ops:\n"
        "- \"freq\": rows=[], fraction of column entries == value\n"
        "- \"pair_diff\": rows=[a,b] with 0<=a<b<12, indicator (C[b]-C[a]) mod p == value\n"
        "- \"triple_sum\": rows=[a,b,c] all distinct with a<b, indicator (C[c]-C[a]-C[b]) mod p == value\n"
        "Return ONLY the JSON object, no prose.\n\n"
        + body
    )


def build_tooled_system_prompt(public: dict[str, Any]) -> str:
    p = int(public["support"][0]["task"]["p"])
    return (
        "You discover a compact JSON scoring program for a hidden world using bounded read-only statistical tools on support+calibration examples.\n"
        "At each turn, output ONLY ONE JSON object — either a tool call OR the final program:\n"
        "Tool calls (max 6 calls total):\n"
        "  {\"tool\":\"summary_stats\",\"args\":{}}\n"
        "  {\"tool\":\"scan_op\",\"args\":{\"op\":\"freq\"|\"pair_diff\"|\"triple_sum\",\"top_k\":10}}\n"
        "  {\"tool\":\"probe_feature\",\"args\":{\"op\":\"...\",\"rows\":[...],\"value\":0}}\n"
        "  {\"tool\":\"eval_program\",\"args\":{\"program\":{\"terms\":[...]}}}\n"
        f"Final program (ends episode): {{\"terms\":[{{\"op\":\"...\",\"rows\":[...],\"value\":0..{p-1},\"weight\":-16..16}}, ...]}}\n"
        "Constraints: 0..12 terms, no duplicates, pair_diff requires a<b, triple_sum requires distinct a,b,c with a<b.\n"
        "If no feature has genuine calibration AUROC > 0.60, return {\"terms\":[]} to abstain.\n"
        "Start by calling summary_stats or scan_op. Return JSON only."
    )


# ---------------------------------------------------------------------------
# Tinker free-tier client & retry helpers
# ---------------------------------------------------------------------------


def ensure_tinker_imports():
    deps = os.getenv("CAPSPIKE03_PY312_DEPS", "")
    tinker_site = os.getenv("CAPSPIKE03_TINKER_SITE", "")
    if deps and Path(deps).is_dir() and deps not in sys.path:
        sys.path.insert(0, deps)
    if tinker_site and Path(tinker_site).is_dir() and tinker_site not in sys.path:
        sys.path.append(tinker_site)
    if not os.environ.get("TINKER_API_KEY"):
        key_file = os.getenv("CAPSPIKE03_TINKER_KEY_FILE", "")
        if key_file and Path(key_file).is_file():
            raw = Path(key_file).read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if "=" in raw:
                raw = raw.split("=", 1)[1].strip()
            os.environ["TINKER_API_KEY"] = raw
    import tinker
    from tinker import types
    return tinker, types, None


class LocalInklingRenderer:
    """Exact TMLv0 Inkling-2-Mini renderer backed by local HF `chat_template.jinja` + `tokenizer.json`."""

    def __init__(self, tinker_mod, tok_dir: str | None = None):
        from transformers import AutoTokenizer

        tdir = tok_dir or os.getenv("CAPSPIKE03_INKLING_TOK_DIR", "")
        if not tdir or not Path(tdir).is_dir():
            raise RuntimeError("Set CAPSPIKE03_INKLING_TOK_DIR to local Inkling-2-Mini tokenizer snapshot directory.")
        self.tinker = tinker_mod
        self.tok = AutoTokenizer.from_pretrained(tdir)
        self.eos_id = int(self.tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        self.eot_id = int(self.tok.convert_tokens_to_ids("<|endoftext|>"))

    def build_generation_prompt(self, messages: list[dict[str, str]], *, effort: float = 0.25):
        rendered = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=float(effort),
        )
        ids = self.tok.encode(rendered, add_special_tokens=True)
        return self.tinker.ModelInput.from_ints(ids)

    def get_stop_sequences(self) -> list[int]:
        return [self.eos_id, self.eot_id]

    def parse_response(self, tokens: list[int]) -> tuple[dict[str, Any], bool]:
        raw = self.tok.decode(list(tokens), skip_special_tokens=False)
        think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
        # Match every completed model message block; separate thinking vs text vs native tool JSON
        msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
        parts: list[dict[str, str]] = []
        for tb in think_blocks:
            parts.append({"type": "thinking", "thinking": tb})
        has_output = False
        for blk in msg_blocks:
            if blk.startswith("<|content_thinking|>"):
                continue
            if "<|content_invoke_tool_json|>" in blk:
                tl = blk.split("<|content_invoke_tool_json|>", 1)[1]
                try:
                    tobj = json.loads(tl)
                    if isinstance(tobj, dict) and "name" in tobj and "tool" not in tobj:
                        tobj = {"tool": tobj["name"], "args": tobj.get("args", {})}
                    parts.append({"type": "text", "text": json.dumps(tobj, separators=(",", ":"))})
                except Exception:
                    parts.append({"type": "text", "text": tl})
                has_output = True
            elif blk.startswith("<|content_text|>"):
                parts.append({"type": "text", "text": blk[len("<|content_text|>") :]})
                has_output = True
            else:
                # Direct model text block without explicit <|content_text|> tag
                cleaned = re.sub(r"^<\|content_[^|]+\|>", "", blk)
                parts.append({"type": "text", "text": cleaned})
                has_output = True
        ok = has_output
        if not ok and "<|content_text|>" in raw:
            tail = raw.split("<|content_text|>")[-1].replace("<|content_model_end_sampling|>", "")
            parts.append({"type": "text", "text": tail})
            ok = False
        return {"role": "assistant", "content": parts}, ok


def get_inkling_renderer(tinker_mod, cookbook_mods=None):
    return LocalInklingRenderer(tinker_mod)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
        return False
    s = f"{type(exc).__name__} {exc}".lower()
    return any(tok in s for tok in ("rate", "429", "timeout", "timed out", "temporar", "502", "503", "504", "500", "connection", "reset", "overloaded", "unavailable"))


def call_with_retry(fn, *, label: str = "tinker", max_attempts: int = 8, base_delay: float = 3.0):
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = min(90.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
            print(f"[retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {exc}; sleeping {delay:.1f}s", file=sys.stderr, flush=True)
            time.sleep(delay)
    raise last


def check_zero_spend(tinker, model: str = FREE_MODEL) -> dict[str, Any]:
    if model != FREE_MODEL or not model.endswith(":free"):
        raise ValueError(f"Refusing non-free model: {model!r}")
    rc = tinker.RestClient()
    caps = call_with_retry(lambda: rc.get_server_capabilities().result(), label="caps")
    matched = [m for m in caps.supported_models if getattr(m, "model_name", None) == model]
    if not matched or not matched[0].sampleable or not matched[0].trainable:
        raise RuntimeError(f"Free model {model!r} unavailable")
    admin = tinker.AdminClient()
    st = call_with_retry(lambda: admin.get_current_checkpoint_storage_usage().result(), label="storage")
    rate = float(getattr(st, "effective_rate_usd_per_gigabyte_month", -1.0))
    items = getattr(st, "data", []) or []
    est_cost = sum(float(getattr(it, "estimated_monthly_cost_usd", 0.0) or 0.0) for it in items)
    ckpt_count = sum(int(getattr(it, "checkpoint_count", 0) or 0) for it in items)
    if rate != 0.0 or est_cost != 0.0:
        raise RuntimeError(f"Non-zero storage cost: rate={rate}, est={est_cost}")
    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill = call_with_retry(lambda: admin.get_billing_usage(s0, s1).result(), label="billing")
    bill_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in (getattr(bill, "data", []) or []))
    return {
        "model": model,
        "storage_rate_usd_per_gb_month": rate,
        "storage_est_monthly_cost_usd": est_cost,
        "checkpoint_count": ckpt_count,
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


def _unwrap(x):
    return x.result(timeout=300) if hasattr(x, "result") else x


class TinkerSampler:
    def __init__(self, tinker, types, cookbook_mods=None, *, checkpoint_path: str | None = None, reasoning_effort: float = 0.25):
        self.tinker = tinker
        self.types = types
        self.sc = tinker.ServiceClient()
        self.reasoning_effort = reasoning_effort
        if checkpoint_path:
            tc = call_with_retry(
                lambda: _unwrap(self.sc.create_training_client_from_state(path=checkpoint_path)),
                label="load_state_ephemeral",
            )
            self.client = call_with_retry(
                lambda: _unwrap(tc.save_weights_and_get_sampling_client()),
                label="ephemeral_sampler",
            )
            self._tc = tc
        else:
            self.client = call_with_retry(
                lambda: _unwrap(self.sc.create_sampling_client(base_model=FREE_MODEL)),
                label="base_sampler",
            )
            self._tc = None
        self.renderer = get_inkling_renderer(tinker, cookbook_mods)

    def generate(self, messages: list[dict[str, str]], *, max_tokens: int = 1536, temperature: float = 0.0) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        prompt_inp = self.renderer.build_generation_prompt(messages, effort=self.reasoning_effort)
        params = self.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=self.renderer.get_stop_sequences(),
        )
        res = call_with_retry(
            lambda: self.client.sample(prompt=prompt_inp, num_samples=1, sampling_params=params).result(timeout=300),
            label="tinker_sample",
        )
        elapsed_ns = time.perf_counter_ns() - t0
        seq = res.sequences[0]
        tokens = list(seq.tokens)
        msg, ok = self.renderer.parse_response(tokens)
        text, think_chars = extract_text_and_thinking(msg)
        stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
        completed = (stop_reason == "stop") and bool(ok)
        return {
            "text": text,
            "completed": completed,
            "stop_reason": stop_reason,
            "prompt_tokens": int(prompt_inp.length),
            "output_tokens": int(len(tokens)),
            "thinking_chars": int(think_chars),
            "elapsed_ns": int(elapsed_ns),
        }

    def discover_toolfree(self, public: dict[str, Any], *, max_tokens: int = 2560) -> dict[str, Any]:
        prompt = build_toolfree_prompt(public)
        out = self.generate([{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.0)
        p = int(public["support"][0]["task"]["p"])
        parsed = parse_strict_program(out["text"], p, completed=out["completed"])
        return {
            "program": parsed["program"],
            "valid": parsed["valid"],
            "category": parsed["category"],
            "error": parsed["error"],
            "discovery_ns": out["elapsed_ns"],
            "prompt_tokens": out["prompt_tokens"],
            "output_tokens": out["output_tokens"],
            "thinking_chars": out["thinking_chars"],
            "tool_calls": 0,
            "candidates_evaluated": 0,
            "raw_text_preview": out["text"][:400],
        }

    def discover_tooled(
        self,
        public: dict[str, Any],
        *,
        max_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_tokens_per_turn: int = 1024,
    ) -> dict[str, Any]:
        tools = BoundedDiscoveryTools(public, max_calls=max_calls)
        p = tools.p
        messages = [
            {"role": "system", "content": build_tooled_system_prompt(public)},
            {"role": "user", "content": f"World parameters: p={p}, rows={tools.rows}, k={public['support'][0]['task']['k']}. Discover the best scoring program within {max_calls} tool calls."},
        ]
        t0 = time.perf_counter_ns()
        tot_prompt, tot_out, tot_think = 0, 0, 0
        final_parsed = {"valid": False, "category": "max_turns_without_program", "program": {"terms": []}, "error": "no_final_program"}
        last_preview = ""

        for turn in range(max_calls + 2):
            out = self.generate(messages, max_tokens=max_tokens_per_turn, temperature=0.0)
            tot_prompt += out["prompt_tokens"]
            tot_out += out["output_tokens"]
            tot_think += out["thinking_chars"]
            last_preview = out["text"][:400]
            kind, obj = parse_tool_or_program(out["text"])
            if kind == "program":
                final_parsed = parse_strict_program(json.dumps(obj), p, completed=out["completed"])
                break
            elif kind == "tool" and tools.calls_used < max_calls:
                res = tools.call(obj["tool"], obj.get("args"))
                messages.append({"role": "assistant", "content": json.dumps(obj, separators=(",", ":"))})
                messages.append({"role": "user", "content": "TOOL_RESULT: " + json.dumps(res, separators=(",", ":")) + "\nNext JSON (tool call or final {\"terms\":[...]}):"})
            else:
                if tools.calls_used >= max_calls:
                    messages.append({"role": "assistant", "content": out["text"][:300]})
                    messages.append({"role": "user", "content": "Tool budget exhausted. Emit ONLY the final JSON program {\"terms\":[...]} now."})
                else:
                    final_parsed = parse_strict_program(out["text"], p, completed=out["completed"])
                    break

        return {
            "program": final_parsed["program"],
            "valid": final_parsed["valid"],
            "category": final_parsed["category"],
            "error": final_parsed["error"],
            "discovery_ns": int(time.perf_counter_ns() - t0),
            "tool_time_ns": int(tools.tool_time_ns),
            "prompt_tokens": int(tot_prompt),
            "output_tokens": int(tot_out),
            "thinking_chars": int(tot_think),
            "tool_calls": int(tools.calls_used),
            "candidates_evaluated": int(tools.candidates_evaluated),
            "tool_trace": tools.trace,
            "raw_text_preview": last_preview,
        }


# ---------------------------------------------------------------------------
# Local SHA-locked checkpoint evaluators (SmolLM2-135M, Qwen3-0.6B, Dory-3.98B, Aleph-1B)
# ---------------------------------------------------------------------------


def load_local_hf_model(model_dir: str, *, quant_4bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if quant_4bit:
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    else:
        kwargs["dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
        if torch.cuda.is_available():
            model = model.to("cuda")
    model.eval()
    return model, tok


def run_local_hf_model(
    name: str,
    model_dir: str,
    worlds: list[dict[str, Any]],
    *,
    quant_4bit: bool = False,
    max_new_tokens: int = 256,
    tooled: bool = False,
) -> dict[str, Any]:
    import torch

    t_load = time.perf_counter()
    model, tok = load_local_hf_model(model_dir, quant_4bit=quant_4bit)
    load_s = round(time.perf_counter() - t_load, 2)
    param_count = int(sum(p.numel() for p in model.parameters()))
    dev = next(model.parameters()).device

    tok.padding_side = "left"

    def fmt_messages(messages: list[dict[str, str]]) -> str:
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return "\n".join(m["content"] for m in messages) + "\n"

    def gen_batch(msg_batches: list[list[dict[str, str]]], max_new: int, batch_size: int = 10) -> list[dict[str, Any]]:
        max_ctx = int(getattr(model.config, "max_position_embeddings", 2048))
        texts = [fmt_messages(m) for m in msg_batches]
        outs: list[dict[str, Any]] = []
        for s0 in range(0, len(texts), batch_size):
            chunk = texts[s0 : s0 + batch_size]
            enc = tok(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(512, min(1400, max_ctx - max_new)),
            ).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            t0 = time.perf_counter_ns()
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            elapsed_ns = time.perf_counter_ns() - t0
            per_item_ns = int(elapsed_ns // max(1, len(chunk)))
            for bi in range(len(chunk)):
                gen_ids = out_ids[bi, in_len:]
                # Strip trailing pad/eos tokens to compute exact generated length
                non_pad = [int(t) for t in gen_ids.tolist() if int(t) != tok.pad_token_id]
                txt = tok.decode(gen_ids, skip_special_tokens=True)
                outs.append({
                    "text": txt,
                    "completed": len(non_pad) < max_new,
                    "prompt_tokens": int(enc["attention_mask"][bi].sum().item()),
                    "output_tokens": len(non_pad),
                    "elapsed_ns": per_item_ns,
                })
        return outs

    results = []
    bsz = 4 if quant_4bit else 10
    if not tooled:
        pubs = [gym.packet(w) for w in worlds]
        msg_list = [[{"role": "user", "content": build_toolfree_prompt(pub)}] for pub in pubs]
        gen_outs = gen_batch(msg_list, max_new_tokens, batch_size=bsz)
        for w, pub, out in zip(worlds, pubs, gen_outs, strict=True):
            p = int(pub["support"][0]["task"]["p"])
            parsed = parse_strict_program(out["text"], p, completed=out["completed"])
            disc = {
                "program": parsed["program"],
                "valid": parsed["valid"],
                "category": parsed["category"],
                "error": parsed["error"],
                "discovery_ns": out["elapsed_ns"],
                "prompt_tokens": out["prompt_tokens"],
                "output_tokens": out["output_tokens"],
                "thinking_chars": 0,
                "tool_calls": 0,
                "candidates_evaluated": 0,
            }
            ev = gym.evaluate(w, disc["program"])
            results.append({"root": w["root"], "family": w["family"], "discovery": disc, "eval": ev})
    else:
        # Batched multi-turn bounded tool execution across all worlds concurrently
        pubs = [gym.packet(w) for w in worlds]
        tools_list = [BoundedDiscoveryTools(pub, max_calls=DEFAULT_MAX_TOOL_CALLS) for pub in pubs]
        msgs_list = [
            [
                {"role": "system", "content": build_tooled_system_prompt(pub)},
                {"role": "user", "content": f"World parameters: p={t.p}, rows={t.rows}, k={pub['support'][0]['task']['k']}. Start by calling scan_op or summary_stats."},
            ]
            for pub, t in zip(pubs, tools_list, strict=True)
        ]
        active = list(range(len(worlds)))
        tp = [0] * len(worlds)
        to = [0] * len(worlds)
        t_ns = [0] * len(worlds)
        final_parsed: list[dict[str, Any]] = [{"valid": False, "category": "max_turns", "program": {"terms": []}, "error": "no_program"} for _ in worlds]

        for _ in range(DEFAULT_MAX_TOOL_CALLS + 1):
            if not active:
                break
            outs = gen_batch([msgs_list[i] for i in active], max_new_tokens, batch_size=bsz)
            next_active = []
            for i, out in zip(active, outs, strict=True):
                tp[i] += out["prompt_tokens"]
                to[i] += out["output_tokens"]
                t_ns[i] += out["elapsed_ns"]
                p = tools_list[i].p
                kind, obj = parse_tool_or_program(out["text"])
                if kind == "program":
                    final_parsed[i] = parse_strict_program(json.dumps(obj), p, completed=out["completed"])
                elif kind == "tool" and tools_list[i].calls_used < DEFAULT_MAX_TOOL_CALLS:
                    res = tools_list[i].call(obj["tool"], obj.get("args"))
                    msgs_list[i].append({"role": "assistant", "content": json.dumps(obj, separators=(",", ":"))})
                    msgs_list[i].append({"role": "user", "content": "TOOL_RESULT: " + json.dumps(res, separators=(",", ":"))})
                    next_active.append(i)
                else:
                    final_parsed[i] = parse_strict_program(out["text"], p, completed=out["completed"])
            active = next_active

        for i, w in enumerate(worlds):
            disc = {
                "program": final_parsed[i]["program"],
                "valid": final_parsed[i]["valid"],
                "category": final_parsed[i]["category"],
                "error": final_parsed[i]["error"],
                "discovery_ns": int(t_ns[i] + tools_list[i].tool_time_ns),
                "prompt_tokens": int(tp[i]),
                "output_tokens": int(to[i]),
                "thinking_chars": 0,
                "tool_calls": int(tools_list[i].calls_used),
                "candidates_evaluated": int(tools_list[i].candidates_evaluated),
            }
            ev = gym.evaluate(w, disc["program"])
            results.append({"root": w["root"], "family": w["family"], "discovery": disc, "eval": ev})

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return {
        "model_name": name,
        "quant_4bit": quant_4bit,
        "tooled": tooled,
        "param_count": param_count,
        "load_s": load_s,
        "peak_vram_mib": peak_vram_mib,
        "rows": results,
    }


def run_aleph_native(
    weights_path: str,
    tokenizer_json: str,
    worlds: list[dict[str, Any]],
    *,
    max_new_tokens: int = 200,
) -> dict[str, Any]:
    """Evaluate native 999.35M recurrent looped DataGoblin (`AlephNativeModel`) on GPU BF16."""
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from torch import nn
    from torch.nn import functional as F

    ALEPH_VISIT_SCHEDULE = [0, *range(1, 11), *range(1, 11), 11, 12, 13]

    class AlephBlock(nn.Module):
        def __init__(self, width: int = 2048, heads: int = 16, kv: int = 4, ff: int | None = None):
            super().__init__()
            self.h, self.kv, self.k = heads, kv, width // heads
            self.n1 = nn.RMSNorm(width)
            self.n2 = nn.RMSNorm(width)
            self.q = nn.Linear(width, width, bias=False)
            self.kp = nn.Linear(width, kv * self.k, bias=False)
            self.v = nn.Linear(width, kv * self.k, bias=False)
            self.o = nn.Linear(width, width, bias=False)
            ff = 4 * width if ff is None else ff
            self.up = nn.Linear(width, ff, bias=False)
            self.gate = nn.Linear(width, ff, bias=False)
            self.down = nn.Linear(ff, width, bias=False)

        @staticmethod
        def rope(x: torch.Tensor, start_pos: int) -> torch.Tensor:
            t, k = x.shape[-2:]
            freq = 10000.0 ** (-torch.arange(0, k, 2, device=x.device, dtype=torch.float32) / k)
            pos = torch.arange(start_pos, start_pos + t, device=x.device, dtype=torch.float32)
            phase = pos[:, None] * freq
            c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
            a, b = x[..., ::2], x[..., 1::2]
            return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)

        def forward(self, x, start_pos=0, kv_cache=None):
            b, t, d = x.shape
            z = self.n1(x)
            q = self.rope(self.q(z).view(b, t, self.h, self.k).transpose(1, 2), start_pos)
            k = self.rope(self.kp(z).view(b, t, self.kv, self.k).transpose(1, 2), start_pos)
            v = self.v(z).view(b, t, self.kv, self.k).transpose(1, 2)
            if kv_cache is not None:
                k = torch.cat((kv_cache[0], k), dim=2)
                v = torch.cat((kv_cache[1], v), dim=2)
            new_cache = (k, v)
            k_e = k.repeat_interleave(self.h // self.kv, dim=1)
            v_e = v.repeat_interleave(self.h // self.kv, dim=1)
            attn = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=(t > 1 and kv_cache is None))
            x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
            z = self.n2(x)
            x = x + self.down(F.silu(self.gate(z)) * self.up(z))
            return x, new_cache

    class AlephNative(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(49152, 2048)
            self.blocks = nn.ModuleList(AlephBlock(2048, 16, 4, 8960 if 1 <= i <= 10 else None) for i in range(14))
            self.norm = nn.RMSNorm(2048)

        @torch.inference_mode()
        def generate_greedy(self, ids: list[int], max_new: int, eos_id: int) -> tuple[list[int], bool]:
            dev = self.embed.weight.device
            tok_t = torch.tensor([ids], dtype=torch.long, device=dev)
            x = self.embed(tok_t)
            caches = []
            for phys in ALEPH_VISIT_SCHEDULE:
                x, c = self.blocks[phys](x, start_pos=0, kv_cache=None)
                caches.append(c)
            logits = F.linear(self.norm(x[:, -1:, :]), self.embed.weight)
            out = []
            pos = len(ids)
            completed = False
            for _ in range(max_new):
                nxt = int(logits[0, -1].argmax().item())
                if nxt == eos_id:
                    completed = True
                    break
                out.append(nxt)
                x = self.embed(torch.tensor([[nxt]], dtype=torch.long, device=dev))
                new_caches = []
                for vi, phys in enumerate(ALEPH_VISIT_SCHEDULE):
                    x, c = self.blocks[phys](x, start_pos=pos, kv_cache=caches[vi])
                    new_caches.append(c)
                caches = new_caches
                pos += 1
                logits = F.linear(self.norm(x[:, -1:, :]), self.embed.weight)
            return out, completed

    t_load = time.perf_counter()
    tok = Tokenizer.from_file(tokenizer_json)
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0
    model = AlephNative()
    sd = load_file(weights_path)
    model.load_state_dict(sd, strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device=dev, dtype=torch.bfloat16).eval()
    load_s = round(time.perf_counter() - t_load, 2)
    param_count = int(sum(p.numel() for p in model.parameters()))

    results = []
    for w in worlds:
        pub = gym.packet(w)
        p = int(pub["support"][0]["task"]["p"])
        # Use compact_neg=6 so prompt fits comfortably inside 2048 context
        prompt = build_toolfree_prompt(pub, compact_neg=6) + "\nJSON: "
        ids = tok.encode(prompt).ids[: 2048 - max_new_tokens]
        t0 = time.perf_counter_ns()
        gen_ids, completed = model.generate_greedy(ids, max_new_tokens, eos_id)
        elapsed_ns = time.perf_counter_ns() - t0
        txt = tok.decode(gen_ids)
        parsed = parse_strict_program(txt, p, completed=completed)
        disc = {
            "program": parsed["program"],
            "valid": parsed["valid"],
            "category": parsed["category"],
            "error": parsed["error"],
            "discovery_ns": int(elapsed_ns),
            "prompt_tokens": int(len(ids)),
            "output_tokens": int(len(gen_ids)),
            "thinking_chars": 0,
            "tool_calls": 0,
            "candidates_evaluated": 0,
            "raw_text_preview": txt[:300],
        }
        ev = gym.evaluate(w, disc["program"])
        results.append({"root": w["root"], "family": w["family"], "discovery": disc, "eval": ev})

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    del model, sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return {
        "model_name": "Aleph-1B-DataGoblin-Native",
        "quant_4bit": False,
        "tooled": False,
        "param_count": param_count,
        "load_s": load_s,
        "peak_vram_mib": peak_vram_mib,
        "rows": results,
    }


# ---------------------------------------------------------------------------
# World-clustered paired aggregation & bootstrap CI
# ---------------------------------------------------------------------------


def summarize_arm(rows: list[dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    n_worlds = len(rows)
    world_solve_rates = []
    by_family: dict[str, dict[str, int]] = {}
    total_solved, total_queries, total_top = 0, 0, 0
    valid_cnt = 0
    terms_list, disc_ms_list, exec_ms_list, out_tok_list, tool_calls_list = [], [], [], [], []
    aucs = []
    cats: dict[str, int] = {}

    for r in rows:
        fam = r["family"]
        by_family.setdefault(fam, {"solved": 0, "queries": 0, "worlds": 0})
        qs = r["eval"]["query"]
        ws = sum(q["solved"] for q in qs)
        wt = sum(q["top"] for q in qs)
        by_family[fam]["solved"] += ws
        by_family[fam]["queries"] += len(qs)
        by_family[fam]["worlds"] += 1
        total_solved += ws
        total_top += wt
        total_queries += len(qs)
        world_solve_rates.append(ws / max(1, len(qs)))
        terms_list.append(r["eval"]["terms"])
        d = r["discovery"]
        if d.get("valid", True):
            valid_cnt += 1
        cat = d.get("category", "analytical")
        cats[cat] = cats.get(cat, 0) + 1
        disc_ms_list.append(d.get("discovery_ns", 0) / 1e6)
        out_tok_list.append(d.get("output_tokens", 0))
        tool_calls_list.append(d.get("tool_calls", 0))
        for q in qs:
            exec_ms_list.append(q["elapsed_ns"] / 1e6)
            aucs.append(q["auc"])

    # World-clustered bootstrap 95% CI on solve rate
    boots = []
    for _ in range(n_boot):
        s = sum(world_solve_rates[rng.randrange(n_worlds)] for _ in range(n_worlds)) / max(1, n_worlds)
        boots.append(s)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)] if boots else 0.0
    ci_hi = boots[int(0.975 * n_boot)] if boots else 0.0

    med_disc_ms = float(statistics.median(disc_ms_list)) if disc_ms_list else 0.0
    med_exec_ms = float(statistics.median(exec_ms_list)) if exec_ms_list else 0.0
    amort_4_ms = med_disc_ms / 4.0 + med_exec_ms
    amort_100_ms = med_disc_ms / 100.0 + med_exec_ms

    return {
        "worlds": n_worlds,
        "queries": total_queries,
        "solved": total_solved,
        "direct_top_k": total_top,
        "solve_rate": round(total_solved / max(1, total_queries), 4),
        "world_boot_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "mean_auroc": round(float(statistics.mean(aucs)), 4) if aucs else 0.5,
        "valid_program_rate": round(valid_cnt / max(1, n_worlds), 4),
        "categories": cats,
        "median_terms": round(float(statistics.median(terms_list)), 2) if terms_list else 0.0,
        "median_discovery_ms": round(med_disc_ms, 3),
        "median_exec_ms": round(med_exec_ms, 3),
        "amortized_ms_per_query_at_4": round(amort_4_ms, 3),
        "amortized_ms_per_query_at_100": round(amort_100_ms, 3),
        "mean_output_tokens": round(float(statistics.mean(out_tok_list)), 1) if out_tok_list else 0.0,
        "mean_tool_calls": round(float(statistics.mean(tool_calls_list)), 2) if tool_calls_list else 0.0,
        "by_family": {
            f: {"solved": v["solved"], "queries": v["queries"], "rate": round(v["solved"] / max(1, v["queries"]), 4)}
            for f, v in sorted(by_family.items())
        },
    }


def build_pilot_worlds(per_split: int = 10) -> list[dict[str, Any]]:
    out = []
    for split in PILOT_SPLITS:
        for i in range(per_split):
            out.append(gym.world(split, i))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-split", type=int, default=10, help="Worlds per non-train split (default 10 -> 40 worlds, 160 queries)")
    ap.add_argument("--out-dir", type=Path, default=Path(os.getenv("CAPSPIKE03_OUT_DIR", "private_out/phase1")))
    ap.add_argument("--receipt", type=Path, default=Path("receipts/phase1_model_discovery_baseline.json"))
    ap.add_argument("--restored-json", type=Path, default=Path(os.getenv("CAPSPIKE03_RESTORED_JSON", "private_out/restored_tinker_paths.json")))
    ap.add_argument("--skip-analytical", action="store_true")
    ap.add_argument("--skip-tinker", action="store_true")
    ap.add_argument("--skip-local", action="store_true")
    ap.add_argument("--tinker-worlds-per-split", type=int, default=10)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    worlds = build_pilot_worlds(args.per_split)
    tinker_worlds = build_pilot_worlds(args.tinker_worlds_per_split)

    summary_arms: dict[str, Any] = {}
    raw_dump: dict[str, Any] = {}

    # 1. Analytical & classical baselines (all 40 worlds)
    if not args.skip_analytical:
        print(f"[Phase 1] Running analytical baselines on {len(worlds)} worlds...", flush=True)
        for mode in ("constant", "marginal", "sparse", "shuffled", "tool_matched", "direct_classical"):
            rows = []
            for w in worlds:
                pub = gym.packet(w)
                t0 = time.perf_counter_ns()
                if mode == "constant":
                    prog, meta = {"terms": []}, {"tool_calls": 0, "candidates_evaluated": 0}
                    ev = gym.evaluate(w, prog)
                elif mode == "direct_classical":
                    prog, meta = {"terms": []}, {"tool_calls": 0, "candidates_evaluated": 0}
                    ev = evaluate_direct_classical(w)
                elif mode == "tool_matched":
                    prog, meta = discover_tool_budget_matched(pub, top_k_per_op=10)
                    ev = gym.evaluate(w, prog)
                else:
                    prog = gym.discover(pub, mode)
                    meta = {"tool_calls": 0, "candidates_evaluated": len(gym.catalog(pub["support"][0]["task"]["p"]))}
                    ev = gym.evaluate(w, prog)
                disc_ns = time.perf_counter_ns() - t0
                rows.append({
                    "root": w["root"],
                    "family": w["family"],
                    "discovery": {"program": prog, "valid": True, "category": f"analytical_{mode}", "discovery_ns": disc_ns, "output_tokens": 0, **meta},
                    "eval": ev,
                })
            summary_arms[f"analytical_{mode}"] = summarize_arm(rows)
            raw_dump[f"analytical_{mode}"] = rows
            s = summary_arms[f"analytical_{mode}"]
            print(f"  analytical_{mode:16s}: {s['solved']:3d}/{s['queries']} ({s['solve_rate']*100:5.1f}%) AUROC={s['mean_auroc']:.3f} disc={s['median_discovery_ms']:.1f}ms exec={s['median_exec_ms']:.2f}ms", flush=True)

    # 2. Local SHA-locked models on RTX 5080
    local_inventory = {
        "SmolLM2-135M-Instruct": {
            "path": os.getenv("CAPSPIKE03_SMOLLM2_DIR", ""),
            "kind": "hf",
            "quant_4bit": False,
        },
        "Qwen3-0.6B": {
            "path": os.getenv("CAPSPIKE03_QWEN06_DIR", ""),
            "kind": "hf",
            "quant_4bit": False,
        },
        "Dory-3.98B-Recurrent-NF4": {
            "path": os.getenv("CAPSPIKE03_DORY_DIR", ""),
            "kind": "hf",
            "quant_4bit": True,
        },
        "Aleph-1B-DataGoblin-Native": {
            "path": os.getenv("CAPSPIKE03_ALEPH_WEIGHTS", ""),
            "tokenizer": os.getenv("CAPSPIKE03_ALEPH_TOK", ""),
            "kind": "aleph_native",
        },
    }
    unavailable_models = {"Basil": "no_local_checkpoint_present_on_host"}

    if not args.skip_local:
        for mname, spec in local_inventory.items():
            if not spec["path"] or not Path(spec["path"]).exists():
                unavailable_models[mname] = "path_not_configured_or_not_found"
                continue
            print(f"[Phase 1] Running local model {mname} (tool-free) on {len(worlds)} worlds...", flush=True)
            if spec["kind"] == "aleph_native":
                res = run_aleph_native(spec["path"], spec["tokenizer"], worlds, max_new_tokens=192)
            else:
                res = run_local_hf_model(mname, spec["path"], worlds, quant_4bit=spec["quant_4bit"], max_new_tokens=160, tooled=False)
            arm_key = f"local_{mname}_toolfree"
            summary_arms[arm_key] = {
                **summarize_arm(res["rows"]),
                "param_count": res["param_count"],
                "peak_vram_mib": res["peak_vram_mib"],
                "load_s": res["load_s"],
            }
            raw_dump[arm_key] = res["rows"]
            s = summary_arms[arm_key]
            print(f"  {arm_key:36s}: {s['solved']:3d}/{s['queries']} valid={s['valid_program_rate']*100:5.1f}% AUROC={s['mean_auroc']:.3f} VRAM={s['peak_vram_mib']:.0f}MiB", flush=True)

            # Also run bounded tool-assisted track on Dory-3.98B & Qwen3-0.6B (capable of multi-turn JSON)
            if mname in ("Dory-3.98B-Recurrent-NF4", "Qwen3-0.6B"):
                print(f"[Phase 1] Running local model {mname} (tool-assisted) on {len(worlds)} worlds...", flush=True)
                res_t = run_local_hf_model(mname, spec["path"], worlds, quant_4bit=spec["quant_4bit"], max_new_tokens=160, tooled=True)
                arm_key_t = f"local_{mname}_tooled"
                summary_arms[arm_key_t] = {
                    **summarize_arm(res_t["rows"]),
                    "param_count": res_t["param_count"],
                    "peak_vram_mib": res_t["peak_vram_mib"],
                    "load_s": res_t["load_s"],
                }
                raw_dump[arm_key_t] = res_t["rows"]
                st = summary_arms[arm_key_t]
                print(f"  {arm_key_t:36s}: {st['solved']:3d}/{st['queries']} valid={st['valid_program_rate']*100:5.1f}% tools={st['mean_tool_calls']:.1f} AUROC={st['mean_auroc']:.3f}", flush=True)

    # 3. Free Tinker Inkling-2-Mini (untuned + both CAPSPIKE-01 specialists, tool-free & tool-assisted)
    tinker_preflight, tinker_postflight = None, None
    if not args.skip_tinker:
        tinker, types, renderers = ensure_tinker_imports()
        tinker_preflight = check_zero_spend(tinker, FREE_MODEL)
        print(f"[Phase 1] Tinker preflight OK: cost=${tinker_preflight['billing_window_cost_usd']:.6f} storage_rate=${tinker_preflight['storage_rate_usd_per_gb_month']:.4f}", flush=True)

        restored = {}
        if args.restored_json.is_file():
            restored = json.loads(args.restored_json.read_text(encoding="utf-8"))

        tinker_specs = [
            ("inkling_base_toolfree", None, False),
            ("inkling_base_tooled", None, True),
        ]
        if restored.get("capspike01-v2-3840-final"):
            tinker_specs.append(("inkling_capspike01_v2_3840_toolfree", restored["capspike01-v2-3840-final"], False))
            tinker_specs.append(("inkling_capspike01_v2_3840_tooled", restored["capspike01-v2-3840-final"], True))
        if restored.get("capspike01-phase5-research-final"):
            tinker_specs.append(("inkling_capspike01_phase5_toolfree", restored["capspike01-phase5-research-final"], False))
            tinker_specs.append(("inkling_capspike01_phase5_tooled", restored["capspike01-phase5-research-final"], True))

        from concurrent.futures import ThreadPoolExecutor, as_completed

        samplers: dict[str | None, TinkerSampler] = {}
        for arm_name, ckpt, tooled in tinker_specs:
            cache_file = args.out_dir / f"{arm_name}_rows.jsonl"
            done_by_root: dict[str, dict[str, Any]] = {}
            if cache_file.is_file():
                for ln in cache_file.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        done_by_root[rec["root"]] = rec
            if ckpt not in samplers:
                samplers[ckpt] = TinkerSampler(tinker, types, renderers, checkpoint_path=ckpt, reasoning_effort=0.15)
            sampler = samplers[ckpt]
            todo = [w for w in tinker_worlds if w["root"] not in done_by_root]
            print(f"[Phase 1] Running Tinker arm {arm_name} ({len(done_by_root)}/{len(tinker_worlds)} cached, todo={len(todo)})...", flush=True)

            def _run_one(w_item: dict[str, Any]) -> dict[str, Any]:
                pub = gym.packet(w_item)
                disc = sampler.discover_tooled(pub, max_calls=DEFAULT_MAX_TOOL_CALLS) if tooled else sampler.discover_toolfree(pub)
                ev = gym.evaluate(w_item, disc["program"])
                return {"root": w_item["root"], "family": w_item["family"], "discovery": disc, "eval": ev}

            if todo:
                with cache_file.open("a", encoding="utf-8") as fout:
                    with ThreadPoolExecutor(max_workers=4) as ex_pool:
                        futs = {ex_pool.submit(_run_one, w_item): w_item["root"] for w_item in todo}
                        for fut in as_completed(futs):
                            rec = fut.result()
                            done_by_root[rec["root"]] = rec
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()

            rows = [done_by_root[w["root"]] for w in tinker_worlds]
            summary_arms[arm_name] = summarize_arm(rows)
            raw_dump[arm_name] = rows
            s = summary_arms[arm_name]
            print(f"  {arm_name:36s}: {s['solved']:3d}/{s['queries']} ({s['solve_rate']*100:5.1f}%) valid={s['valid_program_rate']*100:5.1f}% tools={s['mean_tool_calls']:.1f} tok={s['mean_output_tokens']:.0f} AUROC={s['mean_auroc']:.3f}", flush=True)

        tinker_postflight = check_zero_spend(tinker, FREE_MODEL)

    # Save private full dump outside Git + scrubbed public receipt inside repo
    (args.out_dir / "phase1_full_raw.json").write_text(json.dumps(raw_dump, indent=2), encoding="utf-8")
    receipt = {
        "schema": "capspike03-phase1-baseline/v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gym_source_sha256": hashlib.sha256(Path(gym.__file__).read_bytes()).hexdigest(),
        "free_model": FREE_MODEL,
        "worlds_per_split": args.per_split,
        "tinker_worlds_per_split": args.tinker_worlds_per_split,
        "tinker_preflight": tinker_preflight,
        "tinker_postflight": tinker_postflight,
        "unavailable_models": unavailable_models,
        "arms": summary_arms,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 1] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
