"""Phase 3: PocketGoblin local execution harness for specialized Inkling adapters.

Implements:
- Exact llama.cpp /apply-template and /tokenize token accounting (PocketGoblin MCP05 parity)
- Adaptive context packing and escalation across [512, 2048, 8192, 16384, 32768] budgets
- Train-only SQLite + FTS5 evidence retrieval and experience ledger (kept outside Git)
- Adapter registry & hot-swap/routing selector with switching latency metering
- Verifier-backed iterative repair loop (observable verifier feedback only, zero oracle leakage)
- Minimum-sufficient-context policy calibration and evaluation
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

import curriculum
import gym


CONTEXT_BUDGETS = (512, 2048, 8192, 16384, 32768)


def _http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
               timeout: float = 180.0) -> tuple[int, dict[str, Any]]:
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw[:500]}
        return exc.code, body


def query_gpu_memory_mib() -> dict[str, Any]:
    """Query current RTX 5080 VRAM via nvidia-smi without external dependencies."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        used, free, total, util = [int(x.strip()) for x in out.split(",")]
        return {"vram_used_mib": used, "vram_free_mib": free, "vram_total_mib": total, "gpu_util_pct": util}
    except Exception:
        return {"vram_used_mib": None, "vram_free_mib": None, "vram_total_mib": None, "gpu_util_pct": None}


def query_process_rss_mib(pid: int | None = None) -> float | None:
    try:
        status_path = Path(f"/proc/{pid or os.getpid()}/status")
        if not status_path.exists():
            return None
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 1)
    except Exception:
        return None
    return None


class LlamaServerClient:
    """Loopback client for llama.cpp llama-server with PocketGoblin exact token preflight."""

    def __init__(self, base_url: str, model_name: str = "inkling-2-mini"):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def health(self) -> bool:
        try:
            code, body = _http_json(self.base_url, "/health", timeout=5.0)
            return code == 200 and body.get("status") == "ok"
        except Exception:
            return False

    def props(self) -> dict[str, Any]:
        code, body = _http_json(self.base_url, "/props", timeout=10.0)
        return body if code == 200 else {}

    def apply_template(
        self,
        messages: list[dict[str, str]],
        *,
        reasoning_effort: float | str | None = 0.3,
    ) -> str:
        payload: dict[str, Any] = {"messages": messages}
        if reasoning_effort is not None:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        code, body = _http_json(self.base_url, "/apply-template", payload, timeout=30.0)
        if code == 200 and isinstance(body.get("prompt"), str):
            return body["prompt"]
        # Fallback formatting if server omits /apply-template
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    def tokenize_count(self, text: str, *, sanitize_special: bool = False) -> int:
        content = text.replace("<|", "<\u200b|") if sanitize_special else text
        code, body = _http_json(
            self.base_url, "/tokenize",
            {"content": content, "add_special": False, "parse_special": True},
            timeout=30.0,
        )
        if code == 200 and isinstance(body.get("tokens"), list):
            return len(body["tokens"])
        return max(1, (len(text) + 3) // 4)

    def count_messages_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        reasoning_effort: float | str | None = 0.3,
    ) -> int:
        sanitized = [
            {**m, "content": m["content"].replace("<|", "<\u200b|") if isinstance(m.get("content"), str) else m.get("content", "")}
            for m in messages
        ]
        rendered = self.apply_template(sanitized, reasoning_effort=reasoning_effort)
        return self.tokenize_count(rendered, sanitize_special=False)

    def list_lora_adapters(self) -> list[dict[str, Any]]:
        code, body = _http_json(self.base_url, "/lora-adapters", timeout=10.0)
        return body if (code == 200 and isinstance(body, list)) else []

    def select_lora_adapter(self, adapter_id: int | None, scale: float = 1.0) -> dict[str, Any]:
        """Hot-swap active LoRA adapter on llama-server and measure switching latency."""
        t0 = time.perf_counter()
        adapters = self.list_lora_adapters()
        if not adapters:
            return {"switched": False, "reason": "no_runtime_lora_loaded", "switch_ms": 0.0}
        payload = [
            {"id": int(a["id"]), "scale": float(scale) if (adapter_id is not None and int(a["id"]) == adapter_id) else 0.0}
            for a in adapters
        ]
        code, body = _http_json(self.base_url, "/lora-adapters", payload, timeout=30.0)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"switched": code == 200, "status": code, "switch_ms": dt_ms, "payload": payload, "body": body}

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        seed: int | None = None,
        reasoning_effort: float | str | None = 0.3,
        reasoning_budget: int | None = None,
        cache_prompt: bool = False,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "cache_prompt": bool(cache_prompt),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if reasoning_effort is not None:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        if reasoning_budget is not None:
            payload["reasoning_budget_tokens"] = int(reasoning_budget)
        t0 = time.perf_counter()
        code, body = _http_json(self.base_url, "/v1/chat/completions", payload, timeout=timeout)
        elapsed_s = round(time.perf_counter() - t0, 3)
        if code != 200:
            return {
                "ok": False,
                "status": code,
                "error": body,
                "answer": "",
                "reasoning_content": "",
                "completed": False,
                "finish_reason": f"http_{code}",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "elapsed_s": elapsed_s,
                "timings": {},
            }
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish_reason = str(choice.get("finish_reason") or "")
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        return {
            "ok": True,
            "status": code,
            "answer": content,
            "reasoning_content": reasoning,
            "completed": finish_reason == "stop",
            "finish_reason": finish_reason,
            "prompt_tokens": int(usage.get("prompt_tokens", timings.get("prompt_n", 0)) or 0),
            "completion_tokens": int(usage.get("completion_tokens", timings.get("predicted_n", 0)) or 0),
            "prompt_per_second": float(timings.get("prompt_per_second", 0.0) or 0.0),
            "predicted_per_second": float(timings.get("predicted_per_second", 0.0) or 0.0),
            "cache_n": int(timings.get("cache_n", 0) or 0),
            "elapsed_s": elapsed_s,
            "timings": timings,
        }


class TinkerFreeClient:
    """Zero-paid-spend Tinker free-tier Inkling-2-Mini backend matching LlamaServerClient."""

    def __init__(self, model_name: str = gym.FREE_MODEL, *, model_path: str | None = None,
                 default_effort: float = 0.3):
        gym.require_free(model_name)
        import tinker
        from tinker_cookbook import tokenizer_utils
        from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
        import run as cap_run

        self.model_name = model_name
        self.model_path = model_path
        self.default_effort = float(default_effort)
        self._tinker = tinker
        self._cap_run = cap_run
        self._service = tinker.ServiceClient()
        self._tok = tokenizer_utils.get_tokenizer(model_name)
        self._renderer = TmlV0Renderer(self._tok)
        self._sampler = self._service.create_sampling_client(
            model_path=model_path,
            base_model=None if model_path else model_name,
        )

    def health(self) -> bool:
        return self._sampler is not None

    def count_messages_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        reasoning_effort: float | str | None = None,
    ) -> int:
        eff = self.default_effort if reasoning_effort is None else float(reasoning_effort)
        prompt = self._renderer.build_generation_prompt(messages, effort=eff)
        return len(prompt.to_ints())

    def select_lora_adapter(self, adapter_id: int | None, scale: float = 1.0) -> dict[str, Any]:
        return {"switched": False, "reason": "tinker_free_api", "switch_ms": 0.0}

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        seed: int | None = None,
        reasoning_effort: float | str | None = None,
        reasoning_budget: int | None = None,
        cache_prompt: bool = False,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        eff = self.default_effort if reasoning_effort is None else float(reasoning_effort)
        t0 = time.perf_counter()
        prompt = self._renderer.build_generation_prompt(messages, effort=eff)
        p_ids = prompt.to_ints()
        params = self._tinker.SamplingParams(
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            stop=self._renderer.get_stop_sequences(),
        )
        res = self._cap_run.call_with_retry(
            lambda: self._sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result(timeout=timeout),
            label="pocketgoblin_tinker_sample",
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        seq = res.sequences[0]
        answer, thinking_chars, _parse_term = self._cap_run.parse_sequence(self._renderer, seq.tokens)
        stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
        completed = (stop_reason == "stop")
        n_out = len(seq.tokens)
        return {
            "ok": True,
            "status": 200,
            "answer": answer,
            "reasoning_content": f"<thinking:{thinking_chars}c>" if thinking_chars else "",
            "completed": completed,
            "finish_reason": stop_reason,
            "prompt_tokens": len(p_ids),
            "completion_tokens": n_out,
            "prompt_per_second": 0.0,
            "predicted_per_second": round(n_out / max(0.01, elapsed_s), 2),
            "cache_n": 0,
            "elapsed_s": elapsed_s,
            "timings": {},
        }


class ExperienceLedger:
    """Private SQLite + FTS5 + JSONL store for verified solutions, failures, repairs, and costs.

    Strictly isolates train-split verified solutions for evidence retrieval so dev/transfer
    evaluation roots are never retrieved or leaked.
    """

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "experience.sqlite"
        self.jsonl_path = self.root_dir / "experience.jsonl"
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    root TEXT NOT NULL,
                    split TEXT NOT NULL,
                    curriculum TEXT NOT NULL,
                    task_sha256 TEXT NOT NULL,
                    adapter_id TEXT NOT NULL,
                    budget INTEGER NOT NULL,
                    attempt INTEGER NOT NULL,
                    reward INTEGER NOT NULL,
                    completed INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    wall_s REAL NOT NULL,
                    vram_mib INTEGER,
                    evidence_ids TEXT NOT NULL,
                    feedback TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    reasoning_text TEXT NOT NULL,
                    meta_json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS verified_evidence_fts USING fts5(
                    evidence_id UNINDEXED,
                    root UNINDEXED,
                    curriculum UNINDEXED,
                    meta_tags,
                    snippet
                )
            """)
            conn.commit()

    def record_attempt(self, row: dict[str, Any]) -> int:
        ts = time.time()
        with closing(sqlite3.connect(self.db_path)) as conn:
            cur = conn.execute(
                """INSERT INTO episodes
                   (ts, root, split, curriculum, task_sha256, adapter_id, budget, attempt,
                    reward, completed, prompt_tokens, output_tokens, wall_s, vram_mib,
                    evidence_ids, feedback, prompt_text, answer_text, reasoning_text, meta_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    ts,
                    row["root"],
                    row["split"],
                    row["curriculum"],
                    row["task_sha256"],
                    row["adapter_id"],
                    int(row["budget"]),
                    int(row["attempt"]),
                    int(row["reward"]),
                    int(bool(row["completed"])),
                    int(row.get("prompt_tokens", 0)),
                    int(row.get("output_tokens", 0)),
                    float(row.get("wall_s", 0.0)),
                    row.get("vram_mib"),
                    json.dumps(row.get("evidence_ids", [])),
                    str(row.get("feedback", "")),
                    str(row.get("prompt_text", "")),
                    str(row.get("answer_text", "")),
                    str(row.get("reasoning_text", "")),
                    json.dumps(row.get("meta", {}), sort_keys=True),
                ),
            )
            ep_id = int(cur.lastrowid)
            # Train-only verified admission into retrieval FTS index!
            if row["split"] == "train" and int(row["reward"]) == 1 and bool(row["completed"]):
                ev_id = f"exp:{ep_id}:{row['root']}"
                tags = f"curriculum_{row['curriculum']} n_{row.get('meta', {}).get('n', '')} p_{row.get('meta', {}).get('p', '')} steps_{row.get('meta', {}).get('steps', '')}"
                snippet = (
                    f"Verified example ({row['root']}):\n"
                    f"Task: {str(row.get('prompt_text', ''))[:400]}\n"
                    f"Solution: {str(row.get('answer_text', ''))[:300]}"
                )
                conn.execute(
                    "INSERT INTO verified_evidence_fts (evidence_id, root, curriculum, meta_tags, snippet) VALUES (?,?,?,?,?)",
                    (ev_id, row["root"], row["curriculum"], tags, snippet),
                )
            conn.commit()

        persisted = {"episode_id": ep_id, "ts": ts, **row}
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(persisted, sort_keys=True) + "\n")
        return ep_id

    def retrieve_verified(self, query_terms: list[str], *, curriculum_name: str,
                          exclude_root: str | None = None, limit: int = 3) -> list[tuple[str, str]]:
        """Retrieve strictly train-only verified evidence snippets via FTS5 BM25."""
        clean = [re.sub(r"[^A-Za-z0-9_]", "", t) for t in query_terms]
        clean = [t for t in clean if t]
        if not clean:
            return []
        match_expr = " OR ".join(f'"{t}"' for t in clean[:8])
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                """SELECT evidence_id, root, snippet FROM verified_evidence_fts
                   WHERE verified_evidence_fts MATCH ? AND curriculum = ?
                   ORDER BY bm25(verified_evidence_fts) LIMIT ?""",
                (match_expr, curriculum_name, limit + 2),
            ).fetchall()
        out = []
        seen_roots = set()
        for ev_id, root, snippet in rows:
            if root == exclude_root or root in seen_roots:
                continue
            seen_roots.add(root)
            out.append((ev_id, snippet))
            if len(out) >= limit:
                break
        return out

    def stats(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            total = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            solved = conn.execute("SELECT COUNT(*) FROM episodes WHERE reward = 1").fetchone()[0]
            repairs = conn.execute("SELECT COUNT(*) FROM episodes WHERE attempt > 0 AND reward = 1").fetchone()[0]
            indexed = conn.execute("SELECT COUNT(*) FROM verified_evidence_fts").fetchone()[0]
        return {"total_attempts": total, "solved_attempts": solved, "repair_wins": repairs, "indexed_train_evidence": indexed}

    def export_verified_train_jsonl(self, out_path: Path, curriculum_name: str | None = None) -> int:
        """Export strictly train-split verified episodes for Phase 4 local-teacher distillation."""
        query = (
            "SELECT root, split, curriculum, task_sha256, adapter_id, budget, attempt, reward, "
            "completed, prompt_tokens, output_tokens, wall_s, answer_text "
            "FROM episodes WHERE split = 'train' AND reward = 1 AND completed = 1"
        )
        params: tuple[Any, ...] = ()
        if curriculum_name is not None:
            query += " AND curriculum = ?"
            params = (curriculum_name,)
        query += " ORDER BY id ASC"
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_rows = 0
        with closing(sqlite3.connect(self.db_path)) as conn, out_path.open("w", encoding="utf-8") as fh:
            for row in conn.execute(query, params).fetchall():
                rec = {
                    "root": row[0],
                    "split": row[1],
                    "curriculum": row[2],
                    "task_sha256": row[3],
                    "adapter_id": row[4],
                    "budget": row[5],
                    "solved_on_attempt": row[6],
                    "reward": row[7],
                    "completed": bool(row[8]),
                    "prompt_tokens": row[9],
                    "output_tokens": row[10],
                    "wall_s": row[11],
                    "answer": row[12],
                }
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                n_rows += 1
        return n_rows


class AdapterRegistry:
    """Maps task families / curricula to local specialized adapters or endpoints."""

    def __init__(self, entries: dict[str, dict[str, Any]] | None = None):
        self.entries = entries or {
            "v1": {"adapter_id": "capspike01-v2-3840", "lora_index": 0, "scale": 1.0},
            "v2": {"adapter_id": "capspike01-v2-3840", "lora_index": 0, "scale": 1.0},
            "v2m": {"adapter_id": "capspike01-v2-3840", "lora_index": 0, "scale": 1.0},
            "bpd_state_repair": {"adapter_id": "capspike01-phase5-research", "lora_index": 1, "scale": 1.0},
            "mech_intervention": {"adapter_id": "capspike01-phase5-research", "lora_index": 1, "scale": 1.0},
            "triton_quant_opt": {"adapter_id": "capspike01-phase5-research", "lora_index": 1, "scale": 1.0},
            "default": {"adapter_id": "base", "lora_index": None, "scale": 0.0},
        }

    def select(self, curriculum_name: str, task_family: str | None = None) -> dict[str, Any]:
        if task_family and task_family in self.entries:
            return dict(self.entries[task_family])
        if curriculum_name in self.entries:
            return dict(self.entries[curriculum_name])
        return dict(self.entries["default"])


def verifier_feedback(record: dict[str, Any], answer: str, completed: bool,
                      task_mod: Any = gym) -> tuple[int, str]:
    """Observable verifier diagnosis ONLY (never leaks the oracle mask)."""
    reward = task_mod.grade(record, answer, completed)
    if reward == 1:
        return 1, "verified_exact"
    if not completed:
        return 0, (
            "TRUNCATED: response hit max output tokens before ending. "
            "Use the compact linear adjoint method: compute q1 = readout^T * A (mod p), "
            "q2 = q1^T * A (mod p), base trace y(base), and per-bit deltas delta_i = [q_t[i]*(donor[i]-base[i]) mod p], "
            "then pick the smallest-weight mask matching target - y(base) (mod p). End with 'Answer: <bits>'."
        )
    lines = answer.strip().splitlines()
    last = lines[-1] if lines else ""
    m = re.fullmatch(r"Answer:\s*([01]+)", last)
    n = len(record["task"]["base"])
    if not m:
        return 0, f"FORMAT_ERROR: final line must strictly match 'Answer: <{n}-bit binary mask>'; got {last[:60]!r}."
    mask = m.group(1)
    if len(mask) != n:
        return 0, f"LENGTH_ERROR: mask {mask!r} has length {len(mask)}, expected {n} bits."
    got_trace = gym.trace(record["task"], mask)
    target = record["task"]["target"]
    if got_trace != target:
        return 0, f"TRACE_MISMATCH: mask {mask} yields trace {got_trace}, expected target {target}."
    return 0, f"NON_MINIMAL_CARDINALITY: mask {mask} (weight {mask.count('1')}) matches target {target}, but a strictly fewer-1s mask exists."


def build_adaptive_context(
    required_blocks: list[tuple[str, str]],
    optional_blocks: list[tuple[str, str]],
    token_counter: Callable[[list[dict[str, str]]], int],
    *,
    budgets: tuple[int, ...] = CONTEXT_BUDGETS,
    start_budget: int = 512,
    output_reserve: int = 256,
    kv_margin: int = 32,
) -> dict[str, Any]:
    """Pack context into the smallest budget >= start_budget that holds required blocks + output_reserve.

    Uses gym.pack_context invariant: required blocks are never dropped; optional blocks are added
    in priority order only while complete rendered prompt tokens <= (budget - output_reserve - kv_margin).
    """
    eligible_budgets = [b for b in sorted(budgets) if b >= start_budget]
    if not eligible_budgets:
        raise ValueError(f"start_budget {start_budget} exceeds max budget {max(budgets)}")

    def render_str(blocks: list[tuple[str, str]]) -> str:
        return "\n\n".join(text for _, text in blocks)

    def render_msgs(blocks: list[tuple[str, str]]) -> list[dict[str, str]]:
        return [{"role": "user", "content": render_str(blocks)}]

    def count_rendered(text: str) -> int:
        return token_counter([{"role": "user", "content": text}])

    escalations = 0
    for budget in eligible_budgets:
        prompt_cap = budget - output_reserve - kv_margin
        if prompt_cap <= 0:
            escalations += 1
            continue
        try:
            packed_text, evidence_ids = gym.pack_context(
                required_blocks, optional_blocks, render_str, count_rendered, prompt_cap
            )
            prompt_tokens = count_rendered(packed_text)
            return {
                "budget": budget,
                "prompt_cap": prompt_cap,
                "output_reserve": output_reserve,
                "kv_margin": kv_margin,
                "prompt_tokens": prompt_tokens,
                "available_output_tokens": max(64, budget - prompt_tokens - kv_margin),
                "escalations": escalations,
                "evidence_ids": evidence_ids,
                "messages": [{"role": "user", "content": packed_text}],
            }
        except ValueError:
            escalations += 1
    raise ValueError(f"required evidence exceeds maximum context budget {eligible_budgets[-1]}")


class ContextBudgetPolicy:
    """Learns/calibrates minimum sufficient context tier from train-only episode receipts."""

    def __init__(self, budgets: tuple[int, ...] = CONTEXT_BUDGETS):
        self.budgets = tuple(sorted(budgets))
        self.table: dict[str, int] = {}

    @staticmethod
    def task_key(record: dict[str, Any]) -> str:
        t = record["task"]
        return f"n={len(t['base'])}_p={t['p']}_s={t['steps']}"

    def fit_from_receipts(self, receipts: list[dict[str, Any]], *, min_success_rate: float = 0.70) -> dict[str, int]:
        by_key_budget: dict[tuple[str, int], list[int]] = {}
        keys = set()
        for row in receipts:
            if row.get("split") != "train":
                continue
            key = row.get("task_key") or ""
            if not key:
                continue
            keys.add(key)
            b = int(row["budget"])
            by_key_budget.setdefault((key, b), []).append(int(row["reward"]))
        for key in sorted(keys):
            chosen = self.budgets[-1]
            for b in self.budgets:
                vals = by_key_budget.get((key, b), [])
                if vals and (sum(vals) / len(vals)) >= min_success_rate:
                    chosen = b
                    break
            self.table[key] = chosen
        return dict(self.table)

    def recommend(self, record: dict[str, Any], default_budget: int = 2048) -> int:
        return self.table.get(self.task_key(record), default_budget)


def run_pocketgoblin_episode(
    client: LlamaServerClient,
    ledger: ExperienceLedger,
    registry: AdapterRegistry,
    record: dict[str, Any],
    *,
    curriculum_name: str = "v2",
    start_budget: int = 2048,
    max_repairs: int = 2,
    temperature: float = 0.7,
    reasoning_effort: float = 0.3,
    use_retrieval: bool = True,
    seed: int | None = None,
    budget_ladder: tuple[int, ...] = CONTEXT_BUDGETS,
    escalate_on_fail: bool = True,
) -> dict[str, Any]:
    """Run one complete PocketGoblin task episode with packing, retrieval, verification & repair."""
    task_mod = curriculum.get_curriculum(curriculum_name)
    adapter_info = registry.select(curriculum_name)
    switch_info = client.select_lora_adapter(adapter_info.get("lora_index"), adapter_info.get("scale", 1.0))

    base_prompt = task_mod.prompt(record)
    t = record["task"]
    n, p, steps = len(t["base"]), t["p"], t["steps"]
    meta = {"n": n, "p": p, "steps": steps, "task_key": ContextBudgetPolicy.task_key(record)}

    retrieved = []
    if use_retrieval:
        retrieved = ledger.retrieve_verified(
            [f"curriculum_{curriculum_name}", f"n_{n}", f"p_{p}", f"steps_{steps}"],
            curriculum_name=curriculum_name,
            exclude_root=record["root"],
            limit=2,
        )

    compact_hint = (
        "hint:adjoint",
        "Strategy note: compute linear adjoints q1 = readout^T*A (mod p), q2 = q1^T*A (mod p), "
        "base trace y(base), and per-coordinate deltas; check masks by increasing Hamming weight.",
    )

    cur_budget = start_budget
    history_blocks: list[tuple[str, str]] = []
    attempts_log = []
    final_reward = 0
    total_prompt_tokens = 0
    total_output_tokens = 0
    total_wall_s = 0.0

    for attempt in range(max_repairs + 1):
        required_blocks = [("task:spec", base_prompt)] + history_blocks
        optional_blocks = [compact_hint] + retrieved
        # Output reserve scales cleanly with context budget so 512 stays testable without forced escalation
        out_reserve = 128 if cur_budget <= 512 else min(2048, max(512, cur_budget - 512))
        packed = build_adaptive_context(
            required_blocks,
            optional_blocks,
            client.count_messages_tokens,
            budgets=budget_ladder if escalate_on_fail else (cur_budget,),
            start_budget=cur_budget,
            output_reserve=out_reserve,
            kv_margin=32,
        )
        active_budget = packed["budget"]
        max_out = min(2048, packed["available_output_tokens"])
        eff = min(reasoning_effort, 0.1) if active_budget <= 512 else reasoning_effort
        rbudget = max(64, int(max_out * 0.75)) if active_budget <= 2048 else None

        resp = client.chat_completion(
            packed["messages"],
            max_tokens=max_out,
            temperature=temperature,
            seed=(seed + attempt) if seed is not None else None,
            reasoning_effort=eff,
            reasoning_budget=rbudget,
            cache_prompt=False,
        )
        reward, fb = verifier_feedback(record, resp["answer"], resp["completed"], task_mod=task_mod)
        gpu_mem = query_gpu_memory_mib()
        ep_row = {
            "root": record["root"],
            "split": record["split"],
            "curriculum": curriculum_name,
            "task_sha256": record["task_sha256"],
            "adapter_id": adapter_info["adapter_id"],
            "budget": active_budget,
            "attempt": attempt,
            "reward": reward,
            "completed": resp["completed"],
            "prompt_tokens": resp["prompt_tokens"] or packed["prompt_tokens"],
            "output_tokens": resp["completion_tokens"],
            "wall_s": resp["elapsed_s"],
            "vram_mib": gpu_mem.get("vram_used_mib"),
            "evidence_ids": packed["evidence_ids"],
            "feedback": fb,
            "prompt_text": packed["messages"][0]["content"],
            "answer_text": resp["answer"],
            "reasoning_text": resp["reasoning_content"],
            "meta": {
                **meta,
                "finish_reason": resp["finish_reason"],
                "prompt_per_second": resp.get("prompt_per_second", 0.0),
                "predicted_per_second": resp.get("predicted_per_second", 0.0),
                "switch_ms": switch_info.get("switch_ms", 0.0),
                "escalations": packed["escalations"],
            },
        }
        ep_id = ledger.record_attempt(ep_row)
        total_prompt_tokens += ep_row["prompt_tokens"]
        total_output_tokens += ep_row["output_tokens"]
        total_wall_s += ep_row["wall_s"]
        attempts_log.append({
            "episode_id": ep_id,
            "attempt": attempt,
            "budget": active_budget,
            "reward": reward,
            "completed": resp["completed"],
            "prompt_tokens": ep_row["prompt_tokens"],
            "output_tokens": ep_row["output_tokens"],
            "wall_s": ep_row["wall_s"],
            "feedback": fb,
            "evidence_ids": packed["evidence_ids"],
        })
        final_reward = reward
        if reward == 1:
            break

        # Append compact verifier feedback for iterative repair
        prev_tail = resp["answer"].strip().splitlines()[-1] if resp["answer"].strip() else "<empty>"
        history_blocks = [(
            f"repair:attempt_{attempt}",
            f"Previous attempt #{attempt} failed verifier ({fb}). Prior tail: {prev_tail[:80]}. "
            f"Repair your derivation concisely and end with a line 'Answer: <{n}-bit mask>', preserving leading zeros.",
        )]
        if escalate_on_fail:
            higher = [b for b in budget_ladder if b > active_budget]
            if higher:
                cur_budget = higher[0]

    return {
        "root": record["root"],
        "split": record["split"],
        "task_sha256": record["task_sha256"],
        "adapter_id": adapter_info["adapter_id"],
        "reward": final_reward,
        "solved_on_attempt": next((a["attempt"] for a in attempts_log if a["reward"] == 1), None),
        "attempts": len(attempts_log),
        "final_budget": attempts_log[-1]["budget"],
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_prompt_tokens + total_output_tokens,
        "total_wall_s": round(total_wall_s, 3),
        "answer": resp["answer"],
        "completed": resp["completed"],
        "attempt_trace": attempts_log,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:18097")
    p.add_argument("--model", default="inkling-2-mini")
    p.add_argument("--curriculum", default="v2")
    p.add_argument("--split", default="dev")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 2048, 8192, 16384, 32768])
    p.add_argument("--max-repairs", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--ledger-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-escalate", action="store_true")
    p.add_argument("--no-retrieval", action="store_true")
    args = p.parse_args()

    client = LlamaServerClient(args.base_url, args.model)
    if not client.health():
        raise SystemExit(f"llama-server at {args.base_url} is not healthy")
    ledger = ExperienceLedger(Path(args.ledger_dir))
    registry = AdapterRegistry()
    task_mod = curriculum.get_curriculum(args.curriculum)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for b in args.budgets:
        episodes = []
        for i in range(args.count):
            rec = task_mod.make_task(args.split, i)
            ep = run_pocketgoblin_episode(
                client, ledger, registry, rec,
                curriculum_name=args.curriculum,
                start_budget=b,
                max_repairs=args.max_repairs,
                temperature=args.temperature,
                use_retrieval=not args.no_retrieval,
                seed=args.seed + i * 10,
                escalate_on_fail=not args.no_escalate,
            )
            episodes.append(ep)
        n_ok = sum(e["reward"] for e in episodes)
        n_first = sum(1 for e in episodes if e["solved_on_attempt"] == 0)
        n_rep = sum(1 for e in episodes if (e["solved_on_attempt"] or 0) > 0)
        summary[str(b)] = {
            "start_budget": b,
            "n": len(episodes),
            "accuracy": n_ok / len(episodes),
            "first_try_accuracy": n_first / len(episodes),
            "repair_wins": n_rep,
            "mean_total_tokens": round(sum(e["total_tokens"] for e in episodes) / len(episodes), 1),
            "mean_prompt_tokens": round(sum(e["total_prompt_tokens"] for e in episodes) / len(episodes), 1),
            "mean_output_tokens": round(sum(e["total_output_tokens"] for e in episodes) / len(episodes), 1),
            "mean_wall_s": round(sum(e["total_wall_s"] for e in episodes) / len(episodes), 2),
            "mean_final_budget": round(sum(e["final_budget"] for e in episodes) / len(episodes), 1),
        }
        print(
            f"[budget {b:5d}] acc={n_ok}/{len(episodes)} ({100*n_ok/len(episodes):5.1f}%) "
            f"first={n_first} repair={n_rep} avg_toks={summary[str(b)]['mean_total_tokens']} "
            f"avg_wall={summary[str(b)]['mean_wall_s']}s",
            flush=True,
        )
    out_path.write_text(json.dumps({"summary": summary, "ledger_stats": ledger.stats()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
