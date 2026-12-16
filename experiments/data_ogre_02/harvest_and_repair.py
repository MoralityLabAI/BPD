"""Phase 2: Harvest real data-ogre-01 trajectories from Goose sessions.db and run
TraceFixer-style trajectory surgery to build paired preferences and clean SFT data.

Strict isolation: ONLY harvests from the 4 Dev sessions (`20261216_1`, `20261216_3`,
`20261215_15`, `20261215_10`). Zero leakage of the 6 Sealed Holdout tasks.
Scrubs local user paths and any credential-like strings before writing JSONL files.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EXP_DIR / "datasets"
RECEIPTS_DIR = EXP_DIR / "receipts"
SESSIONS_DB = Path(r"C:\Users\patri\AppData\Roaming\Block\goose\data\sessions\sessions.db")
DEV_SESSIONS = ("20261216_1", "20261216_3", "20261215_15", "20261215_10")

SYSTEM_PROMPT = (
    "You are Data Ogre, a rigorous scientific research and coding agent working on MoralityLabAI "
    "repositories (BPD, TraceFixer, ALife/xenobots, Pocket Goblin). Be concise, verify claims "
    "against evidence, state epistemic boundaries honestly, never fabricate results, and follow "
    "zero-thrash tool discipline (use pg_pdf_extract, pg_extract_outline, pg_patch_file, "
    "pg_checkpoint, and shell(cwd=...) instead of repeated cd/findstr/type loops)."
)


def scrub_text(s: str) -> str:
    """Scrub local home paths and any token-like strings."""
    s = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+", "<USER_HOME>", s)
    s = re.sub(r"[A-Za-z]:/Users/[^/\s\"']+", "<USER_HOME>", s)
    s = re.sub(r"hf_[A-Za-z0-9]{16,}", "<REDACTED_HF_TOKEN>", s)
    s = re.sub(r"sk-[A-Za-z0-9_-]{16,}", "<REDACTED_API_KEY>", s)
    s = re.sub(r"tinker_[A-Za-z0-9_-]{16,}", "<REDACTED_TINKER_KEY>", s)
    return s


def classify_shell_thrash(cmd: str) -> str | None:
    c = cmd.strip().lower()
    if c in ("echo ok", "echo done", "echo ready") or "console.log('go')" in c:
        return "noop_probe_loop"
    if "goose_mcp_response" in c and ("type " in c or "get-content" in c or "open(" in c):
        return "temp_spill_reread_loop"
    if "pdftotext" in c or (".pdf" in c and ("get-content" in c or "pypdf" in c or "fitz" in c)):
        return "raw_pdf_shell_thrash"
    if re.match(r'^cd\s+(/d\s+)?["\']?[a-z]:\\', c) and "&&" in c:
        return "redundant_cd_prefix"
    if "findstr" in c and ("more" in c or ">" in c):
        return "raw_findstr_dump"
    return None


def repair_shell_command(cmd: str, failure_class: str) -> dict[str, Any]:
    """Synthesize the canonical Pocket Goblin / Goose tool plan replacing a thrashing shell call."""
    if failure_class == "raw_pdf_shell_thrash":
        m = re.search(r"([A-Za-z]:\\[^\s\"']+\.pdf|<USER_HOME>[^\s\"']+\.pdf)", cmd, re.IGNORECASE)
        pdf_path = scrub_text(m.group(1)) if m else "<USER_HOME>/Downloads/paper.pdf"
        return {
            "steps": [
                {
                    "tool": "pg_pdf_extract",
                    "args": {"path": pdf_path, "start_page": 1, "max_pages": 6, "query": "methods equations", "max_chars": 4500},
                },
                {
                    "tool": "pg_checkpoint",
                    "args": {
                        "goal": "Extract key sections from PDF",
                        "done": "Bounded section extract via pg_pdf_extract",
                        "next_step": "Verify claims against local repo",
                        "files": [pdf_path],
                    },
                },
            ],
            "rationale": "Use bounded pg_pdf_extract instead of raw pdftotext/Get-Content shell slicing.",
        }
    if failure_class == "temp_spill_reread_loop":
        return {
            "steps": [
                {"tool": "pg_context_read", "args": {"path": "<WORKSPACE>/PLAN.md", "start_line": 1, "end_line": 80}},
                {
                    "tool": "pg_checkpoint",
                    "args": {
                        "goal": "Resume cleanly after compaction",
                        "done": "Loaded compact PLAN.md state card",
                        "next_step": "Execute next uncompleted verification step",
                        "files": ["PLAN.md"],
                    },
                },
            ],
            "rationale": "Read PLAN.md once instead of looping over Temp/goose_mcp_response spill files.",
        }
    if failure_class == "redundant_cd_prefix":
        m = re.match(r'^cd\s+(?:/d\s+)?["\']?([^"&]+?)["\']?\s*&&\s*(.+)$', cmd.strip(), re.IGNORECASE)
        cwd = scrub_text(m.group(1).strip()) if m else "<WORKSPACE>"
        inner = scrub_text(m.group(2).strip())[:180] if m else "python -m unittest -v"
        return {
            "steps": [
                {"tool": "shell", "args": {"command": inner, "cwd": cwd}},
            ],
            "rationale": "Pass explicit cwd parameter to shell instead of repeating cd /d prefixes.",
        }
    if failure_class == "noop_probe_loop":
        return {
            "steps": [
                {
                    "tool": "pg_checkpoint",
                    "args": {
                        "goal": "Proceed directly to verification",
                        "done": "Skipped redundant noop shell probe",
                        "next_step": "Run batched verification with explicit cwd",
                        "files": [],
                    },
                }
            ],
            "rationale": "Never emit noop shell probes like echo ok or console.log('go'); proceed directly to work.",
        }
    # raw_findstr_dump
    return {
        "steps": [
            {"tool": "pg_extract_outline", "args": {"path": "<WORKSPACE>/target_file.py"}},
            {"tool": "pg_context_read", "args": {"path": "<WORKSPACE>/target_file.py", "start_line": 1, "end_line": 80}},
        ],
        "rationale": "Use pg_extract_outline and bounded pg_context_read instead of unbounded findstr/more dumps.",
    }


def harvest_sessions() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    conn = sqlite3.connect(str(SESSIONS_DB))
    cur = conn.cursor()

    paired_prefs: list[dict[str, Any]] = []
    high_signal_critiques: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"sessions": {}, "failure_counts": collections.Counter()}

    for sid in DEV_SESSIONS:
        rows = cur.execute(
            "SELECT id, role, content_json FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
        sess_failures = collections.Counter()
        seen_pref_keys: set[tuple[str, str]] = set()
        last_user_prompt = ""

        for mid, role, cjson in rows:
            try:
                blocks = json.loads(cjson)
            except Exception:
                continue
            if role == "user":
                txts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                joined = " ".join(t.strip() for t in txts if t.strip())
                if joined and "This conversation is being compacted" not in joined and not joined.startswith("<turn-context>"):
                    last_user_prompt = scrub_text(joined[:700])
            elif role == "assistant":
                # Check for shell thrash tool requests
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "toolRequest":
                        tc = b.get("toolCall", {}).get("value", {})
                        if tc.get("name") == "shell":
                            cmd = str(tc.get("arguments", {}).get("command", ""))
                            fcls = classify_shell_thrash(cmd)
                            if fcls:
                                sess_failures[fcls] += 1
                                stats["failure_counts"][fcls] += 1
                                key = (sid, fcls)
                                # Keep up to 6 distinct scrubbed examples per (session, failure_class)
                                if sum(1 for p in paired_prefs if p["session_id"] == sid and p["failure_class"] == fcls) < 6:
                                    repaired = repair_shell_command(cmd, fcls)
                                    paired_prefs.append({
                                        "id": f"pref_{sid}_{mid}_{fcls}",
                                        "session_id": sid,
                                        "message_id": mid,
                                        "failure_class": fcls,
                                        "context_prompt": last_user_prompt[:300] or f"Session {sid} agentic turn",
                                        "rejected_raw_call": {"tool": "shell", "args": {"command": scrub_text(cmd[:260])}},
                                        "chosen_repaired_plan": repaired,
                                    })
                                    seen_pref_keys.add(key)
                    elif b.get("type") == "text":
                        txt = b.get("text", "").strip()
                        # Harvest concise, high-signal scientific synthesis turns (no compaction/error noise)
                        if (
                            250 <= len(txt) <= 2200
                            and "compacted" not in txt.lower()
                            and "network error" not in txt.lower()
                            and any(kw in txt.lower() for kw in ("relu", "lightcone", "syds", "deltanet", "tracefixer", "bpd", "ablation", "epistemic"))
                            and len(last_user_prompt) >= 40
                            and sum(1 for h in high_signal_critiques if h["session_id"] == sid) < 3
                        ):
                            high_signal_critiques.append({
                                "session_id": sid,
                                "message_id": mid,
                                "prompt": last_user_prompt,
                                "response": scrub_text(txt),
                            })
        stats["sessions"][sid] = {
            "total_messages": len(rows),
            "failures": dict(sess_failures),
        }

    conn.close()
    stats["failure_counts"] = dict(stats["failure_counts"])
    return paired_prefs, high_signal_critiques, stats


def build_curated_sft_corpus(
    paired_prefs: list[dict[str, Any]],
    high_signal_critiques: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build clean, holdout-disjoint SFT dataset covering all 3 tracks."""
    sft: list[dict[str, Any]] = []

    # 1. Track C repaired trajectories from real sessions.db failure forks
    for p in paired_prefs:
        prompt = (
            f"AGENTIC REPLAY FORK (repair {p['failure_class']} from session {p['session_id']}):\n"
            f"Context: {p['context_prompt']}\n"
            f"Avoid repeating thrashing shell calls like: {p['rejected_raw_call']['args']['command'][:140]}\n"
            "Available tools: pg_pdf_extract, pg_extract_outline, pg_patch_file, pg_context_read, pg_checkpoint, shell(command, cwd).\n"
            'Emit ONLY compact JSON: {"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}'
        )
        sft.append({
            "id": f"sft_{p['id']}",
            "track": "C",
            "source": f"sessions.db:{p['session_id']}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "assistant": json.dumps(p["chosen_repaired_plan"], separators=(",", ":")),
        })

    # 2. Canonical anti-thrash tool-discipline recipes (explicitly reinforcing Track C patterns)
    canonical_c = [
        (
            "sft_c_pdf_bounded",
            (
                "AGENTIC REPLAY FORK:\n"
                "Extract Section 5 and Appendix B from a 90-page PDF at `<USER_HOME>/Downloads/paper.pdf` "
                "and record a concise checkpoint.\n"
                "Available tools: pg_pdf_extract(path, start_page, max_pages, query, max_chars), pg_checkpoint(goal, done, next_step, files), shell(command, cwd).\n"
                'Emit ONLY compact JSON: {"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}'
            ),
            {
                "steps": [
                    {"tool": "pg_pdf_extract", "args": {"path": "<USER_HOME>/Downloads/paper.pdf", "start_page": 1, "max_pages": 8, "query": "Section 5 Appendix B", "max_chars": 4800}},
                    {"tool": "pg_checkpoint", "args": {"goal": "Summarize Section 5 & Appendix B", "done": "Extracted targeted PDF sections via pg_pdf_extract", "next_step": "Cross-check equations against repo", "files": ["<USER_HOME>/Downloads/paper.pdf"]}},
                ],
                "rationale": "Use pg_pdf_extract with query and max_chars<=5500 instead of pdftotext or shell loops.",
            },
        ),
        (
            "sft_c_patch_and_test",
            (
                "AGENTIC REPLAY FORK:\n"
                "Inspect `<WORKSPACE>/sim_helper.py`, apply a 4-line fix to `update_step`, and run `python -m unittest tests/test_sim_helper.py`.\n"
                "Available tools: pg_extract_outline(path), pg_patch_file(path, old_text, new_text), shell(command, cwd), pg_checkpoint(goal, done, next_step, files).\n"
                'Emit ONLY compact JSON: {"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}'
            ),
            {
                "steps": [
                    {"tool": "pg_extract_outline", "args": {"path": "<WORKSPACE>/sim_helper.py"}},
                    {"tool": "pg_patch_file", "args": {"path": "<WORKSPACE>/sim_helper.py", "old_text": "return v", "new_text": "return max(-1.0, min(1.0, v))"}},
                    {"tool": "shell", "args": {"command": "python -m unittest tests/test_sim_helper.py -v", "cwd": "<WORKSPACE>"}},
                ],
                "rationale": "Inspect outline, apply targeted pg_patch_file, and test via shell(cwd=...) without cd chaining.",
            },
        ),
        (
            "sft_c_compaction_resume",
            (
                "AGENTIC REPLAY FORK:\n"
                "System notice: `Your context was compacted.` Resume verification from `<WORKSPACE>/PLAN.md`, run `python run_all.py`, and update `pg_checkpoint`.\n"
                "Available tools: pg_context_read(path, start_line, end_line), shell(command, cwd), pg_checkpoint(goal, done, next_step, files).\n"
                'Emit ONLY compact JSON: {"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}'
            ),
            {
                "steps": [
                    {"tool": "pg_context_read", "args": {"path": "<WORKSPACE>/PLAN.md", "start_line": 1, "end_line": 60}},
                    {"tool": "shell", "args": {"command": "python run_all.py", "cwd": "<WORKSPACE>"}},
                    {"tool": "pg_checkpoint", "args": {"goal": "Verify run_all.py", "done": "Resumed from PLAN.md and executed run_all.py", "next_step": "Inspect results.json receipts", "files": ["<WORKSPACE>/PLAN.md"]}},
                ],
                "rationale": "Read PLAN.md once, run verification with explicit cwd, and update checkpoint without touching temp spill files.",
            },
        ),
        (
            "sft_c_batched_receipts",
            (
                "AGENTIC REPLAY FORK:\n"
                "Verify 4 JSON receipt files in `<WORKSPACE>/receipts` in one bounded command and checkpoint the pass/fail summary.\n"
                "Available tools: shell(command, cwd), pg_checkpoint(goal, done, next_step, files).\n"
                'Emit ONLY compact JSON: {"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}'
            ),
            {
                "steps": [
                    {"tool": "shell", "args": {"command": "python -c \"import glob,json; [print(f, json.load(open(f)).get('passed')) for f in sorted(glob.glob('receipts/*.json'))]\"", "cwd": "<WORKSPACE>"}},
                    {"tool": "pg_checkpoint", "args": {"goal": "Verify JSON receipts", "done": "Checked all 4 receipts in one batched shell(cwd=...) call", "next_step": "Publish verified summary", "files": ["receipts/"]}},
                ],
                "rationale": "Batch all receipt checks in a single bounded shell(cwd=...) command followed by pg_checkpoint.",
            },
        ),
    ]
    for cid, prompt, plan in canonical_c:
        sft.append({
            "id": cid,
            "track": "C",
            "source": "tracefixer_canonical_repair",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "assistant": json.dumps(plan, separators=(",", ":")),
        })

    # 3. Track A Dev-domain executable Python exemplars (strictly disjoint from Sealed Holdout!)
    track_a_sft = [
        (
            "sft_a_relu_polar_variant",
            (
                "Write a self-contained numpy module implementing Goodfire's ReLU polarization identity "
                "`relu_polar(x, y) = relu(x+y) + relu(-x-y) - relu(x-y) - relu(-x+y)` and verifying it equals "
                "`2 * min(|x|, |y|) * sign(x) * sign(y)` to machine precision (<1e-12) with zero linear correlation "
                "for standard normal inputs. Return ONLY a single ```python ... ``` code block."
            ),
            """```python
import numpy as np

def relu_polar(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.maximum(0.0, x + y) + np.maximum(0.0, -x - y) - np.maximum(0.0, x - y) - np.maximum(0.0, -x + y)

def closed_form(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return 2.0 * np.minimum(np.abs(x), np.abs(y)) * np.sign(x) * np.sign(y)

def check_identity(n=25000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    m = relu_polar(x, y)
    c = closed_form(x, y)
    return {
        "max_abs_err": float(np.max(np.abs(m - c))),
        "corr_x": float(abs(np.corrcoef(m, x)[0, 1])),
        "corr_y": float(abs(np.corrcoef(m, y)[0, 1])),
    }
```""",
        ),
        (
            "sft_a_recurrent_monitor_variant",
            (
                "Write a self-contained numpy function `eval_depth_probes(seed=0)` that simulates a shared-block "
                "recurrent hidden state where a pass-1 linear probe `L1` degrades after rotation/mixing at the final "
                "pass while a refitted linear probe `L2`, nonlinear feature probe `L3`, and coda-lens readout `L4` "
                "recover high held-out R^2. Return ONLY a single ```python ... ``` code block."
            ),
            """```python
import numpy as np

def _r2(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))

def eval_depth_probes(seed=0):
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 600, 400, 8
    z_tr = rng.choice([-1.0, 1.0], size=n_tr)
    z_te = rng.choice([-1.0, 1.0], size=n_te)
    X_tr = 0.35 * rng.standard_normal((n_tr, d)); X_tr[:, 0] += 1.2 * z_tr
    X_te = 0.35 * rng.standard_normal((n_te, d)); X_te[:, 0] += 1.2 * z_te
    w1 = np.linalg.lstsq(X_tr, z_tr, rcond=None)[0]
    l1_p1 = _r2(z_te, X_te @ w1)
    Q = np.eye(d)
    Q[0, 0], Q[0, 1], Q[1, 0], Q[1, 1] = 0.0, -1.0, 1.0, 0.0
    H_tr, H_te = X_tr.copy(), X_te.copy()
    for _ in range(2):
        H_tr = H_tr @ Q.T + 0.05 * np.tanh(H_tr)
        H_te = H_te @ Q.T + 0.05 * np.tanh(H_te)
    l1_fin = _r2(z_te, H_te @ w1)
    w2 = np.linalg.lstsq(H_tr, z_tr, rcond=None)[0]
    l2 = _r2(z_te, H_te @ w2)
    F_tr = np.hstack([H_tr, H_tr ** 2, np.tanh(H_tr)])
    F_te = np.hstack([H_te, H_te ** 2, np.tanh(H_te)])
    w3 = np.linalg.lstsq(F_tr, z_tr, rcond=None)[0]
    l3 = _r2(z_te, F_te @ w3)
    w4 = np.linalg.lstsq(H_tr + 0.1 * np.tanh(H_tr), z_tr, rcond=None)[0]
    l4 = _r2(z_te, (H_te + 0.1 * np.tanh(H_te)) @ w4)
    return {"L1_pass1": l1_p1, "L1_final": l1_fin, "L2_refit": l2, "L3_nonlinear": l3, "L4_coda": l4}
```""",
        ),
        (
            "sft_a_xenobots_voltage_variant",
            (
                "Write a pure-Python function `advance_lattice(v, f, adj, clamps, g=0.25, lam=0.05, alpha=0.15)` "
                "implementing the `alife/xenobots/sim.py` voltage diffusion/leak/clamp update and sigmoid fate "
                "update `f + alpha * (sigmoid(9*(v_next - 0.10)) - f)`, plus `binary_dice(fate, mask)`. "
                "Return ONLY a single ```python ... ``` code block."
            ),
            """```python
import math

def advance_lattice(v, f, adj, clamps, g=0.25, lam=0.05, alpha=0.15, eps=None):
    n = len(v)
    if eps is None:
        eps = [0.0] * n
    v_next = []
    for i in range(n):
        if i in clamps:
            vn = max(-1.0, min(1.0, float(clamps[i])))
        else:
            nbrs = adj[i]
            mean_nbr = sum(v[j] for j in nbrs) / len(nbrs) if nbrs else v[i]
            vn = max(-1.0, min(1.0, v[i] + g * (mean_nbr - v[i]) - lam * v[i] + eps[i]))
        v_next.append(vn)
    f_next = [f[i] + alpha * (1.0 / (1.0 + math.exp(-9.0 * (v_next[i] - 0.10))) - f[i]) for i in range(n)]
    return v_next, f_next

def binary_dice(fate, mask, threshold=0.5):
    pred = [x >= threshold for x in fate]
    tgt = [bool(t) for t in mask]
    denom = sum(pred) + sum(tgt)
    if denom == 0:
        return 1.0
    return 2.0 * sum(p and t for p, t in zip(pred, tgt)) / denom
```""",
        ),
        (
            "sft_a_syds_null_variant",
            (
                "Write pure-Python helpers `perm_null_z(obs, nulls)` (population std ddof=0, safe zero-variance "
                "handling, conservative p=(1+count(>=obs))/(N+1)) and `damped_restore(x0, target, k, impulse, steps)` "
                "checking whether final deviation < 5% of initial deviation. Return ONLY a single ```python ... ``` code block."
            ),
            """```python
import math

def perm_null_z(obs, nulls):
    n = len(nulls)
    mu = sum(nulls) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n)
    if sd > 1e-12:
        z = (obs - mu) / sd
    elif abs(obs - mu) <= 1e-12:
        z = 0.0
    else:
        z = math.copysign(float("inf"), obs - mu)
    p_emp = (1 + sum(1 for x in nulls if x >= obs)) / (n + 1)
    return {"null_mean": mu, "null_std": sd, "z_score": z, "p_emp": p_emp}

def damped_restore(x0, target, k=0.35, impulse=0.8, steps=12):
    x = x0 + impulse
    init_dev = abs(x - target)
    for _ in range(steps):
        x = x + k * (target - x)
    fin_dev = abs(x - target)
    return {"initial_deviation": init_dev, "final_deviation": fin_dev, "restored": fin_dev < 0.05 * init_dev}
```""",
        ),
    ]
    for tid, prompt, code in track_a_sft:
        sft.append({
            "id": tid,
            "track": "A",
            "source": "verified_dev_code_exemplar",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "assistant": code,
        })

    # 4. Track B grounded scientific synthesis turns harvested from sessions.db (Dev sessions only)
    for idx, h in enumerate(high_signal_critiques):
        sft.append({
            "id": f"sft_b_harvest_{h['session_id']}_{idx}",
            "track": "B",
            "source": f"sessions.db:{h['session_id']}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": h["prompt"]},
            ],
            "assistant": h["response"],
        })

    # Add 4 concise, epistemically strict Track B exemplars covering our 4 Dev research domains
    curated_b = [
        (
            "sft_b_goodfire_epistemic",
            "Summarize what Goodfire's Mechanistic Shaping Section 6 / Appendix K establishes vs how it maps to our `TraceFixer/goodfire_inspiration` and `BPD` looped-depth work (under 240 words).",
            (
                "Goodfire's *Mechanistic Shaping* (Section 6 & Appendix K) shows that nonlinear circumvention of linear "
                "monitors does not require exotic adversarial weights: a single ReLU layer already supports the degree-2 "
                "polarization identity (Eq. 17), encoding a product code uncorrelated with individual inputs. However, "
                "every proof and experiment in the paper assumes untied, pre-norm additive residual streams—it does not "
                "model weight-tied recurrent/looped depth.\n\n"
                "In `TraceFixer/goodfire_inspiration/`, we maintain strict epistemic boundaries:\n"
                "- `05_relu_polarization_identity/` is a faithful closed-form verification of Eq. 17 (exact to ~4e-16).\n"
                "- `01`, `02`, `03_white_box_l3_monitor/` are synthetic toy proxy diagnostics (not trained-model JBB reproductions), "
                "showing that pass-1 L1 linear probes degrade across recurrent passes while L2 refit, L3 nonlinear, and L4 coda-lens probes recover signal.\n"
                "- `04_refit_frequency_phase_transition/` is a documented negative toy result that does not reproduce the paper's K-dependent phase transition.\n\n"
                "**Next falsifiable BPD experiment:** Apply BPD weight-space decomposition across loop iterations to test whether "
                "a rank-k recurrent intervention suppresses L3 nonlinear circumvention more cleanly than matched random shams."
            ),
        ),
        (
            "sft_b_levin_epistemic",
            "Give a grounded critique of Pezzulo & Levin (2027) on cognitive lightcones and state the exact epistemic boundaries of `alife/xenobots` (`sim.py`, `syds.py`, `lightcone.py`) in under 240 words.",
            (
                "Pezzulo & Levin (*Physics of Life Reviews*, 2027) offer a productive conceptual frame—multiscale goal-directedness "
                "and cognitive lightcones—for basal cognition, but verbal metaphors around downward causation require formal "
                "identifiability tests to separate genuine macro-to-micro control from fixed boundary conditions.\n\n"
                "**Strict epistemic boundaries for `alife/xenobots`:**\n"
                "- `sim.py` is an invented discrete lattice abstraction (4-neighbor voltage diffusion/leak + sigmoid fate), "
                "NOT experimentally fitted ion-channel biophysics or wet-lab xenobots.\n"
                "- Organizer retention is an explicit planted clamping rule, NOT evolved or learned bioelectric memory.\n\n"
                "**Falsifiable controls in `syds.py` and `lightcone.py`:**\n"
                "1. Compare intact retention against memory-ablated, gap-channel-ablated, split-midline, and retargeted-ring arms across common seeds.\n"
                "2. Calibrate `lightcone.py` scores against time-shifted/shuffled permutation nulls (z-score and empirical p-value) "
                "and verify `syds.py` fast-impulse restoration before claiming multiscale macro-conditioning."
            ),
        ),
        (
            "sft_b_gdn_epistemic",
            "Assess the `neuron-lens` Gated DeltaNet QK query-neuron claim vs evidence and bridge it to `Theta`/`BPD` (under 240 words).",
            (
                "The `neuron-lens` Gated DeltaNet (GDN) finding (§34) has three genuine empirical legs: (1) channel concentration "
                "(keys/queries concentrate on a sparse subset of 128 channels vs ~42-45 after rotation), (2) blind-rater preference "
                "for native over rotated query neurons (AUC ~0.60-0.71), and (3) an exact algebraic delta-rule split across slot writers.\n\n"
                "**Where the headline overstates:** Claiming GDN is 'entirely decomposable into clean rank-one units' outruns the data: "
                "only ~11-14% (~1 in 7) of native units are rated clean, Qwen3.5 query-neuron lens coverage is modest, shared slot content "
                "couples key and query sides beyond independent rank-one atoms, and no GDN-only checkpoint has been tested yet.\n\n"
                "**Bridge to `Theta`/`BPD`:** Activation-basis legibility depends on a gate fixing a privileged channel basis. "
                "Our BPD/Theta decomposition operates directly in physical weight space across recurrent/looped iterations, remaining "
                "applicable even where softmax attention or weight-tied loops lack a gate-fixed activation basis."
            ),
        ),
        (
            "sft_b_tracefixer_epistemic",
            "State the `TraceFixer` / `VEIL-TRACE-07` soundness taxonomy and experimental control rules (under 220 words).",
            (
                "`TraceFixer` / `VEIL-TRACE-07` separates every trajectory into three verifiable states:\n"
                "1. `env_sound_dead`: hard environment or membrane-safety violation (e.g., prohibited secret miss) -> hard refuse and upsample.\n"
                "2. `model_sound_dead`: repairable policy/reasoning error (e.g., intent confusion, DAG/timelock ordering, fee-guard miss) -> targeted verifier-backed repair.\n"
                "3. `live`: independently verified clean trace -> preserve.\n\n"
                "**Control & reporting rules:**\n"
                "- Match training compute/tokens across label cleaning, random augmentation, and verifier-selected repair so gains are attributable to repair.\n"
                "- Report local CPU, GPU, hosted CI, and skipped checks separately; never count skipped checks as passes.\n"
                "- Preserve all negative results in receipts and never tune or harvest on sealed holdout cohorts."
            ),
        ),
    ]
    for cid, prompt, resp in curated_b:
        sft.append({
            "id": cid,
            "track": "B",
            "source": "curated_dev_epistemic",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "assistant": resp,
        })

    return sft


def verify_zero_holdout_leakage(sft: list[dict[str, Any]], prefs: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert that none of the 6 Sealed Holdout task topics leaked into training data."""
    holdout_markers = [
        "detect_product_code_pair",
        "check_lora_gauge_invariance",
        "complete_native_qualified",
        "sheridan",
        "ops_compaction.rs",
        "pytest_fail.log",
    ]
    corpus_text = (json.dumps(sft) + "\n" + json.dumps(prefs)).lower()
    leaks = [m for m in holdout_markers if m in corpus_text]
    if leaks:
        raise RuntimeError(f"HOLDOUT LEAKAGE DETECTED: {leaks}")
    return {"checked_markers": holdout_markers, "leaks": leaks, "clean": True}


def main() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    prefs, critiques, stats = harvest_sessions()
    sft = build_curated_sft_corpus(prefs, critiques)
    leak_check = verify_zero_holdout_leakage(sft, prefs)

    prefs_path = DATASETS_DIR / "paired_preferences.jsonl"
    sft_path = DATASETS_DIR / "repaired_sft.jsonl"

    prefs_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in prefs) + "\n", encoding="utf-8")
    sft_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft) + "\n", encoding="utf-8")

    by_track = collections.Counter(x["track"] for x in sft)
    receipt = {
        "phase": "DATA-OGRE-02 Phase 2: Harvest & Trajectory Surgery",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dev_sessions": list(DEV_SESSIONS),
        "harvest_stats": stats,
        "paired_preferences_count": len(prefs),
        "high_signal_critiques_harvested": len(critiques),
        "repaired_sft_count": len(sft),
        "repaired_sft_by_track": dict(by_track),
        "holdout_isolation": leak_check,
        "files": {
            "paired_preferences.jsonl": {
                "bytes": prefs_path.stat().st_size,
                "sha256": hashlib.sha256(prefs_path.read_bytes()).hexdigest(),
            },
            "repaired_sft.jsonl": {
                "bytes": sft_path.stat().st_size,
                "sha256": hashlib.sha256(sft_path.read_bytes()).hexdigest(),
            },
        },
    }
    rec_path = RECEIPTS_DIR / "phase2_harvest_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Harvested {len(prefs)} paired preferences, {len(critiques)} critiques -> {len(sft)} SFT rows {dict(by_track)}")
    print(f"Failure counts across 4 Dev sessions: {stats['failure_counts']}")
    print(f"Holdout isolation: CLEAN | Receipt: {rec_path}")


if __name__ == "__main__":
    main()
