"""Priority 2: Autonomous Sequential LoopMoLE Without Generator Metadata + Prefix-Recompute Parity.

Enforces strict runtime isolation:
  - Autonomous planners accept ONLY raw `prompt: str` (and Stage-1 predicted text at Stage 2).
  - Generator metadata (`stage1_family`, `stage2_family`, `stage1_prompt`, conditional dicts)
    is strictly forbidden outside the oracle upper-lane diagnostic and post-hoc scoring.
  - Malformed Stage-1 outputs are NEVER coerced to 0/FALSE: they trigger explicit unmodified BASE
    fallback counted as ITT (zero dropping).
  - Switching expert weights uninstalls expert 1, installs expert 2, and recomputes the full prefix
    under expert 2's weights (zero stale KV reuse), verified against uncached full-prefix parity.

Comparators evaluated on 72 fresh independent mixed worlds
(24 bool_then_constraint + 24 prop_then_syllogism + 24 bool_then_syllogism):
  1. single_shot_base             (1 call, 320 tok)
  2. single_shot_p1_routed        (1 call, 320 tok, locked P1 router)
  3. best_static_expert_1shot     (1 call, 320 tok, static expert selected strictly on 12-world p2_mixed_tune)
  4. two_stage_base_base          (2 calls x 160 tok = 320 tok — PRIMARY budget-matched baseline!)
  5. two_stage_same_expert_e1_e1  (2 calls x 160 tok = 320 tok — Stage-1 expert repeated for Stage 2)
  6. two_stage_same_expert_static (2 calls x 160 tok = 320 tok — tune-selected static expert twice)
  7. autonomous_parser_seq_p1     (2 calls x 160 tok = 320 tok — prompt-text parser + locked P1 router e1 -> e2)
  8. autonomous_lm_planner_seq_p1 (Base LM self-decomposition + locked P1 router e1 -> e2, extra call logged)
  9. oracle_decomp_oracle_route   (2 calls x 160 tok = 320 tok — upper-lane oracle diagnostic with malformed fallback)
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import extract_answer
from ..nan_theta02.nanbeige_deep_mod import format_logic_prompt, load_nanbeige43_bf16
from ..nan_theta02.stats_evalmath import exact_mcnemar_two_sided, holm_bonferroni
from ..nan_theta03.fresh_worlds import FreshItem, verify_proof_validity
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import DissectableNanbeigeWrapper, sha256_file
from ..nan_theta03.phase_a_dissect import V2_EXPERT_LAYERS
from .router_native import (
    EXPERT_TO_CID,
    FAMILY_TO_EXPERT,
    CenteredFeatureTransform,
    concat_normalized_features,
    extract_embed_features,
    extract_hidden_features,
    rank_experts,
)
from .worlds04 import load_worlds04


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 1. Pure Prompt-Text-Only Decomposition & Strict Intermediate Value Parser
#    (Accepts ONLY raw `prompt: str` — ZERO generator metadata!)
# ---------------------------------------------------------------------------

def parse_two_stage_prompt_text_only(prompt: str) -> Dict[str, Any]:
    """Deterministically decompose a two-stage prompt from raw text alone (zero metadata!).

    Returns dict with keys:
      ok: bool
      stage1_prompt: str
      stage2_header: str
      stage2_base_lines: List[str]
      stage2_conclusion: Optional[str]
      target_var: str   ("r0" | "X")
      branch_pos: str   (branch text if r0=1 or X=TRUE)
      branch_neg: str   (branch text if r0=0 or X=FALSE)
      final_line_spec: str
      stage2_goal_line: str
    """
    m_s1 = re.search(r"Stage\s*1\s*\(([^\n]+)\)\s*:\s*\n(.*?)\n\s*\nStage\s*2\s*\(([^\n]+)\)\s*:\s*\n(.*)", prompt, flags=re.DOTALL | re.IGNORECASE)
    if not m_s1:
        return {"ok": False, "error": "no_stage1_stage2_headers"}

    s1_desc = m_s1.group(1).strip()
    s1_body = m_s1.group(2).strip()
    s2_desc = m_s1.group(3).strip()
    s2_rest = m_s1.group(4).strip()

    # Split Stage-2 body from trailing instruction paragraph (separated by blank line)
    parts = re.split(r"\n\s*\n", s2_rest, maxsplit=1)
    s2_block = parts[0].strip()
    s2_tail = parts[1].strip() if len(parts) > 1 else ""

    # Locate conditional rule line inside s2_block
    cond_line = None
    base_lines: List[str] = []
    conclusion_line: Optional[str] = None
    for ln in s2_block.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^-\s*Conditional\s+(?:rule|premise)\s*:", s, flags=re.IGNORECASE):
            cond_line = s
        elif re.match(r"^Conclusion\s*:", s, flags=re.IGNORECASE):
            conclusion_line = s
        else:
            base_lines.append(s)

    if not cond_line:
        return {"ok": False, "error": "no_conditional_rule_line"}

    # Parse conditional branches strictly from prompt text
    m_r0 = re.search(
        r"If\s+final\s+r0\s*=\s*1\s*,\s*then\s+(.+?)\s*;\s*if\s+final\s+r0\s*=\s*0\s*,\s*then\s+(.+?)\.?$",
        cond_line,
        flags=re.IGNORECASE,
    )
    m_x = re.search(
        r"If\s+X\s+is\s+TRUE\s*,\s*then\s+(.+?)\s*;\s*if\s+X\s+is\s+FALSE\s*,\s*then\s+(.+?)\.?$",
        cond_line,
        flags=re.IGNORECASE,
    )
    if m_r0:
        target_var = "r0"
        b_pos = re.sub(r"^'(.*)'\s*holds$", r"\1", m_r0.group(1).strip()).rstrip(".") + "."
        b_neg = re.sub(r"^'(.*)'\s*holds$", r"\1", m_r0.group(2).strip()).rstrip(".") + "."
    elif m_x:
        target_var = "X"
        b_pos = re.sub(r"^'(.*)'\s*holds$", r"\1", m_x.group(1).strip()).rstrip(".") + "."
        b_neg = re.sub(r"^'(.*)'\s*holds$", r"\1", m_x.group(2).strip()).rstrip(".") + "."
    else:
        return {"ok": False, "error": "unparseable_conditional_clause"}

    # Build standalone Stage-1 prompt purely from s1_desc + s1_body + target_var
    if target_var == "r0":
        # Reformat Stage-1 boolean block cleanly from text alone
        s1_lines = s1_body.splitlines()
        init_ln = s1_lines[0] if s1_lines else ""
        prog_lns = "\n".join(s1_lines[1:]) if len(s1_lines) > 1 else ""
        stage1_prompt = (
            f"Execute the following sequential boolean register program ({s1_desc}).\n\n"
            f"{init_ln}\nProgram:\n{prog_lns}\n\n"
            "What is the final 3-bit string r0r1r2?\n"
            "Trace each step briefly, then end with a single line: FINAL: <3-bit string>"
        )
    else:
        stage1_prompt = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            f"Premises:\n{s1_body}\n\n"
            "Query: What is the truth value of X?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )

    # Extract final answer format line from s2_tail
    m_fin = re.search(r"(End with[^\n]+)", s2_tail, flags=re.IGNORECASE)
    final_spec = m_fin.group(1).strip() if m_fin else "End with a single line: FINAL: <answer>"
    goal_line = s2_tail.splitlines()[0].strip() if s2_tail else ""

    return {
        "ok": True,
        "stage1_prompt": stage1_prompt,
        "stage2_desc": s2_desc,
        "stage2_base_lines": base_lines,
        "stage2_conclusion": conclusion_line,
        "target_var": target_var,
        "branch_pos": b_pos,
        "branch_neg": b_neg,
        "final_line_spec": final_spec,
        "stage2_goal_line": goal_line,
    }


def parse_stage1_value_strict(stage1_output: str, target_var: str) -> Optional[str]:
    """Strictly extract intermediate Stage-1 conclusion; return None on malformed output (NEVER coerce!)."""
    txt = (stage1_output or "").strip()
    if not txt:
        return None
    if target_var == "r0":
        # Prefer explicit FINAL: <bits>
        m_fin = re.search(r"FINAL\s*:\s*([01]{1,5})\b", txt, flags=re.IGNORECASE)
        if m_fin:
            return m_fin.group(1)[0]
        # Fallback only if explicit final assignment to r0 is stated unambiguously
        m_r0 = list(re.finditer(r"\br0\s*(?:=|is|:)\s*([01])\b", txt, flags=re.IGNORECASE))
        if m_r0:
            return m_r0[-1].group(1)
        return None
    if target_var == "X":
        m_fin = re.search(r"FINAL\s*:\s*(TRUE|FALSE|UNDETERMINED)\b", txt, flags=re.IGNORECASE)
        if m_fin:
            v = m_fin.group(1).upper()
            return v if v in ("TRUE", "FALSE") else None
        return None
    return None


def assemble_stage2_prompt_text_only(parsed: Dict[str, Any], stage1_val: str) -> str:
    """Assemble clean Stage-2 prompt purely from text-parsed Stage-2 components + Stage-1 predicted value."""
    is_pos = (stage1_val == "1") if parsed["target_var"] == "r0" else (stage1_val == "TRUE")
    resolved_rule = f"- {parsed['branch_pos'] if is_pos else parsed['branch_neg']}"
    all_lines = list(parsed["stage2_base_lines"]) + [resolved_rule]
    s2_desc = parsed["stage2_desc"]
    final_spec = parsed["final_line_spec"]

    if parsed["stage2_conclusion"] is not None:
        # Categorical/syllogism style detected purely from presence of 'Conclusion:' line in prompt text
        return (
            f"Under standard first-order categorical logic ({s2_desc}), determine whether the Conclusion is logically "
            "VALID (entailed by all models of the premises), a CONTRADICTION (impossible in all models of the premises), "
            "or INVALID (neither entailed nor contradicted).\n\n"
            "Premises:\n" + "\n".join(all_lines) + "\n\n"
            f"{parsed['stage2_conclusion']}\n\n"
            f"Think step by step briefly, then {final_spec[0].lower() + final_spec[1:]}"
        )

    # Ordering/general Stage-2 style detected purely from prompt text
    m_leg = re.search(r"\(([A-Z]=\w+(?:,\s*[A-Z]=\w+)+)\)", parsed["stage2_goal_line"])
    leg_str = f" ({m_leg.group(1)})" if m_leg else ""
    return (
        f"{s2_desc}. There is a unique valid ordering satisfying all clues.\n\n"
        "Clues:\n" + "\n".join(all_lines) + "\n\n"
        f"Give the 5-letter left-to-right order using each item's first letter{leg_str}.\n"
        f"Think step by step briefly, then {final_spec[0].lower() + final_spec[1:]}"
    )


# ---------------------------------------------------------------------------
# 2. Locked P1 Router Runtime Helper (Zero Metadata!)
# ---------------------------------------------------------------------------

class LockedP1RouterRuntime:
    """Executes the exact P1-locked semantic router on arbitrary raw prompt strings."""

    def __init__(self, artifact_json: Path, transforms_npz: Path):
        cfg = json.loads(artifact_json.read_text(encoding="utf-8"))
        self.name = str(cfg["primary_router_name"])
        self.policy = {"score": float(cfg["policy"]["score"]), "margin": float(cfg["policy"]["margin"])}
        self.centroids: Dict[str, List[float]] = cfg["centroids"]
        self.uses_centering = bool(cfg["uses_centering"])
        self.uses_concat = bool(cfg["uses_concat_embed_l14"])
        self.hidden_layer = int(cfg["hidden_layer"])
        z = np.load(transforms_npz)
        self.ctr_embed = CenteredFeatureTransform(z["mean_embed"])
        self.ctr_l10 = CenteredFeatureTransform(z["mean_l10"])
        self.ctr_l14 = CenteredFeatureTransform(z["mean_l14"])

    def route_prompts(
        self,
        wrapper: DissectableNanbeigeWrapper,
        tokenizer,
        prompts: Sequence[str],
        batch_size: int = 8,
    ) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, float]]:
        """Route raw prompt strings using frozen unmodified Base features."""
        wrapper.uninstall_modifications()
        t0 = time.time()
        fe, ce = extract_embed_features(wrapper, tokenizer, prompts)
        fh, ch = extract_hidden_features(
            wrapper, tokenizer, prompts, layers=(self.hidden_layer,), batch_size=batch_size,
            use_chat_template=True, disable_thinking=True,
        )
        h = fh[self.hidden_layer].astype(np.float64)
        if self.uses_concat:
            fmat = concat_normalized_features(self.ctr_embed.transform(fe), self.ctr_l14.transform(h)).astype(np.float64)
        elif self.uses_centering:
            ctr = self.ctr_l10 if self.hidden_layer == 10 else self.ctr_l14
            fmat = ctr.transform(h)
        else:
            fmat = h

        actions: List[str] = []
        details: List[Dict[str, Any]] = []
        for i in range(len(prompts)):
            r = rank_experts(self.centroids, fmat[i])
            act = r["label"] if (r["score"] >= self.policy["score"] and r["margin"] >= self.policy["margin"]) else "BASE"
            actions.append(act)
            details.append({"action": act, "top1": r["label"], "score": round(r["score"], 5), "margin": round(r["margin"], 5)})
        return actions, details, {"elapsed_s": round(time.time() - t0, 4), "hidden_cost": ch}


# ---------------------------------------------------------------------------
# 3. Cache Correctness Verification on Expert Adapter Switch
# ---------------------------------------------------------------------------

@torch.inference_mode()
def verify_adapter_switch_cache_parity(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    sample_prompt_s1: str,
    sample_prompt_s2: str,
) -> Dict[str, Any]:
    """Verify exact uncached parity when recomputing prefix after E3 -> E0 switch, AND quantify stale-KV corruption."""
    device = next(wrapper.base_model.parameters()).device

    def _install(cid: int):
        wrapper.uninstall_modifications()
        wrapper.install_flex_modifications(
            selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
            adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
        )
        wrapper.load_adapter_state_dict(expert_sds[cid])

    # 1. Run E3 on Stage 1, then switch to E0 and recompute Stage 2 prefix cleanly!
    _install(3)
    _ = wrapper.generate_batched(tokenizer, [sample_prompt_s1], max_new_tokens=16, batch_size=1, disable_thinking=True, temperature=0.0)

    # Switch E3 -> E0 with full uninstall + reinstall + fresh prefix recomputation
    _install(0)
    fmt2 = format_logic_prompt(tokenizer, sample_prompt_s2, disable_thinking=True)
    enc2 = tokenizer([fmt2], return_tensors="pt", add_special_tokens=False)
    ids2 = enc2["input_ids"].to(device)
    mask2 = enc2["attention_mask"].to(device)

    logits_uncached = wrapper.forward(ids2, attention_mask=mask2, kv_cache=None, last_token_only=True)
    kv_recomp = [None] * (wrapper.n_phys * wrapper.num_loops)
    _ = wrapper.forward(ids2[:, :-1], attention_mask=mask2[:, :-1], kv_cache=kv_recomp)
    logits_recomp_step = wrapper.forward(ids2[:, -1:], attention_mask=mask2, kv_cache=kv_recomp, last_token_only=True)
    recomp_max_abs = float((logits_uncached[:, -1, :].float() - logits_recomp_step[:, 0, :].float()).abs().max().item())
    recomp_top1 = bool(logits_uncached[:, -1, :].argmax().item() == logits_recomp_step[:, 0, :].argmax().item())

    # 16-token greedy rollout parity: recomputed KV cache vs uncached step-by-step full forward under E0!
    gen_cached = wrapper.generate_batched(tokenizer, [sample_prompt_s2], max_new_tokens=16, batch_size=1, disable_thinking=True, temperature=0.0)[0]
    cur = ids2.clone()
    eos_id = int(wrapper.config.eos_token_id)
    nc_toks = []
    for _ in range(16):
        lg = wrapper.forward(cur, attention_mask=torch.ones_like(cur), kv_cache=None, last_token_only=True)
        nt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
        if int(nt.item()) == eos_id:
            break
        nc_toks.append(int(nt.item()))
        cur = torch.cat([cur, nt], dim=1)
    gen_uncached = tokenizer.decode(nc_toks, skip_special_tokens=True).strip()
    exact_16tok = (gen_cached == gen_uncached)

    # 2. Negative diagnostic: what happens if someone INCORRECTLY reuses E3's stale KV prefix under E0 weights?
    _install(3)
    kv_stale = [None] * (wrapper.n_phys * wrapper.num_loops)
    _ = wrapper.forward(ids2[:, :-1], attention_mask=mask2[:, :-1], kv_cache=kv_stale)
    _install(0)
    logits_stale_step = wrapper.forward(ids2[:, -1:], attention_mask=mask2, kv_cache=kv_stale, last_token_only=True)
    stale_max_abs = float((logits_uncached[:, -1, :].float() - logits_stale_step[:, 0, :].float()).abs().max().item())
    stale_top1_match = bool(logits_uncached[:, -1, :].argmax().item() == logits_stale_step[:, 0, :].argmax().item())
    logp_u = torch.nn.functional.log_softmax(logits_uncached[:, -1, :].float(), dim=-1)
    logp_s = torch.nn.functional.log_softmax(logits_stale_step[:, 0, :].float(), dim=-1)
    stale_kl = float((logp_u.exp() * (logp_u - logp_s)).sum().clamp_min(0.0).item())

    wrapper.uninstall_modifications()
    del kv_recomp, kv_stale, logits_uncached, logits_recomp_step, logits_stale_step
    torch.cuda.empty_cache()

    receipt = {
        "switch_pair": "E3_to_E0",
        "recomputed_prefix_last_logit_max_abs": round(recomp_max_abs, 6),
        "recomputed_prefix_top1_match": recomp_top1,
        "recomputed_prefix_16tok_exact_match": exact_16tok,
        "stale_kv_negative_diag_max_abs_error": round(stale_max_abs, 5),
        "stale_kv_negative_diag_kl_nats": round(stale_kl, 5),
        "stale_kv_negative_diag_top1_match": stale_top1_match,
    }
    assert recomp_top1 and exact_16tok, f"Prefix-recompute parity failed: {receipt}"
    return receipt


# ---------------------------------------------------------------------------
# 4. Batched Expert Generation Helper with Cost Tracking
# ---------------------------------------------------------------------------

def _gen_bucketed(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    experts: Sequence[str],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    max_new_tokens: int,
    batch_size: int = 8,
) -> Tuple[List[str], Dict[str, float]]:
    t0 = time.time()
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(experts):
        buckets[e].append(i)
    preds: Dict[int, str] = {}
    prefill_toks = 0
    decode_toks = 0
    for exp, idxs in sorted(buckets.items()):
        cid = EXPERT_TO_CID[exp]
        wrapper.uninstall_modifications()
        if cid is not None:
            wrapper.install_flex_modifications(
                selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
                adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
        p_sub = [prompts[i] for i in idxs]
        for p in p_sub:
            prefill_toks += len(tokenizer.encode(format_logic_prompt(tokenizer, p, disable_thinking=True), add_special_tokens=False))
        outs = wrapper.generate_batched(
            tokenizer, p_sub, max_new_tokens=max_new_tokens, batch_size=batch_size,
            use_chat_template=True, disable_thinking=True, temperature=0.0,
        )
        for oi, txt in zip(idxs, outs):
            preds[oi] = txt
            decode_toks += len(tokenizer.encode(txt, add_special_tokens=False)) if txt else 0
    wrapper.uninstall_modifications()
    return [preds[i] for i in range(len(prompts))], {
        "n_calls": len(prompts),
        "prefill_tokens": prefill_toks,
        "decode_tokens": decode_toks,
        "total_tokens": prefill_toks + decode_toks,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _run_two_stage_pipeline(
    arm_name: str,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    items: Sequence[FreshItem],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    s1_prompts: Sequence[Optional[str]],
    s1_experts: Sequence[str],
    s2_builder_fn,  # (idx, s1_out) -> (s2_prompt or None, s1_val or None, malformed_flag)
    s2_expert_fn,   # (s2_prompts_valid, valid_idxs) -> List[str]
    base_fallback_outs: Sequence[str],
    max_stage_tokens: int = 160,
    batch_size: int = 8,
    extra_cost: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.time()
    n = len(items)
    valid_s1_idxs = [i for i in range(n) if s1_prompts[i] is not None]
    s1_outs: Dict[int, str] = {}
    s1_cost = {"n_calls": 0, "prefill_tokens": 0, "decode_tokens": 0, "total_tokens": 0, "elapsed_s": 0.0}
    if valid_s1_idxs:
        outs1, s1_cost = _gen_bucketed(
            wrapper, tokenizer,
            [str(s1_prompts[i]) for i in valid_s1_idxs],
            [s1_experts[i] for i in valid_s1_idxs],
            expert_sds, max_new_tokens=max_stage_tokens, batch_size=batch_size,
        )
        for idx, txt in zip(valid_s1_idxs, outs1):
            s1_outs[idx] = txt

    s2_prompts_valid: List[str] = []
    s2_valid_idxs: List[int] = []
    s1_vals: Dict[int, Optional[str]] = {}
    malformed_flags: Dict[int, bool] = {}

    for i in range(n):
        if i not in s1_outs:
            s1_vals[i] = None
            malformed_flags[i] = True
            continue
        s2_p, s1_v, mal = s2_builder_fn(i, s1_outs[i])
        s1_vals[i] = s1_v
        malformed_flags[i] = bool(mal or s2_p is None)
        if not malformed_flags[i]:
            s2_valid_idxs.append(i)
            s2_prompts_valid.append(str(s2_p))

    s2_experts_map: Dict[int, str] = {}
    s2_outs: Dict[int, str] = {}
    s2_cost = {"n_calls": 0, "prefill_tokens": 0, "decode_tokens": 0, "total_tokens": 0, "elapsed_s": 0.0}
    if s2_valid_idxs:
        s2_exps = s2_expert_fn(s2_prompts_valid, s2_valid_idxs)
        for idx, exp in zip(s2_valid_idxs, s2_exps):
            s2_experts_map[idx] = exp
        outs2, s2_cost = _gen_bucketed(
            wrapper, tokenizer, s2_prompts_valid, s2_exps, expert_sds,
            max_new_tokens=max_stage_tokens, batch_size=batch_size,
        )
        for idx, txt in zip(s2_valid_idxs, outs2):
            s2_outs[idx] = txt

    rows: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        used_fallback = bool(malformed_flags[i])
        final_out = base_fallback_outs[i] if used_fallback else s2_outs[i]
        pv = verify_proof_validity(it, final_out)
        gold_s1 = str(it.meta["gold_stage1"])
        s1_ok = (s1_vals[i] is not None) and (str(s1_vals[i]).upper() == gold_s1.upper())
        true_e1 = FAMILY_TO_EXPERT[str(it.meta["stage1_family"])]
        true_e2 = FAMILY_TO_EXPERT[str(it.meta["stage2_family"])]
        e1_used = s1_experts[i] if i in s1_outs else "PARSE_FALLBACK_BASE"
        e2_used = s2_experts_map.get(i, "FALLBACK_BASE")
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "form": it.form,
                "gold": it.answer,
                "pred": pv["pred"],
                "correct": bool(pv["answer_correct"]),
                "proof_valid": bool(pv["proof_valid"]),
                "stage1_expert": e1_used,
                "stage2_expert": e2_used,
                "stage1_route_ok": bool(e1_used == true_e1),
                "stage2_route_ok": bool(e2_used == true_e2),
                "stage1_val": s1_vals[i],
                "stage1_gold": gold_s1,
                "stage1_malformed_or_parse_fail": used_fallback,
                "stage1_correct": bool(s1_ok),
                "output": final_out,
            }
        )

    by_form = {}
    for fm in sorted(set(r["form"] for r in rows)):
        sub = [r for r in rows if r["form"] == fm]
        s1_ok_sub = [r for r in sub if r["stage1_correct"]]
        by_form[fm] = {
            "n": len(sub),
            "acc": round(float(np.mean([r["correct"] for r in sub])), 5),
            "proof_valid": round(float(np.mean([r["proof_valid"] for r in sub])), 5),
            "stage1_acc": round(float(np.mean([r["stage1_correct"] for r in sub])), 5),
            "stage1_malformed_rate": round(float(np.mean([r["stage1_malformed_or_parse_fail"] for r in sub])), 5),
            "stage2_acc_given_stage1_ok": round(float(np.mean([r["correct"] for r in s1_ok_sub])), 5) if s1_ok_sub else None,
            "stage1_route_acc": round(float(np.mean([r["stage1_route_ok"] for r in sub])), 5),
            "stage2_route_acc": round(float(np.mean([r["stage2_route_ok"] for r in sub])), 5),
        }

    s1_ok_all = [r for r in rows if r["stage1_correct"]]
    tot_prefill = s1_cost["prefill_tokens"] + s2_cost["prefill_tokens"] + int((extra_cost or {}).get("prefill_tokens", 0))
    tot_decode = s1_cost["decode_tokens"] + s2_cost["decode_tokens"] + int((extra_cost or {}).get("decode_tokens", 0))
    tot_calls = s1_cost["n_calls"] + s2_cost["n_calls"] + int((extra_cost or {}).get("n_calls", 0))
    summary = {
        "arm": arm_name,
        "n_worlds": n,
        "itt_acc": round(float(np.mean([r["correct"] for r in rows])), 5),
        "itt_proof_valid": round(float(np.mean([r["proof_valid"] for r in rows])), 5),
        "stage1_acc": round(float(np.mean([r["stage1_correct"] for r in rows])), 5),
        "stage1_malformed_fallback_rate": round(float(np.mean([r["stage1_malformed_or_parse_fail"] for r in rows])), 5),
        "stage2_acc_given_stage1_ok": round(float(np.mean([r["correct"] for r in s1_ok_all])), 5) if s1_ok_all else None,
        "stage1_route_acc": round(float(np.mean([r["stage1_route_ok"] for r in rows])), 5),
        "stage2_route_acc": round(float(np.mean([r["stage2_route_ok"] for r in rows])), 5),
        "by_form": by_form,
        "cost": {
            "total_model_calls": tot_calls,
            "calls_per_world": round(tot_calls / max(n, 1), 3),
            "prefill_tokens": tot_prefill,
            "decode_tokens": tot_decode,
            "total_tokens": tot_prefill + tot_decode,
            "stage1_cost": s1_cost,
            "stage2_cost": s2_cost,
            "extra_planner_cost": extra_cost,
            "elapsed_s": round(time.time() - t0, 2),
        },
    }
    return rows, summary


# ---------------------------------------------------------------------------
# 5. Autonomous Base-LM Self-Decomposing Planner (Zero Metadata, Zero Regex Templates!)
# ---------------------------------------------------------------------------

LM_PLANNER_SYSTEM = (
    "You are a precise problem decomposer. Follow the exact requested plain-text format without solving the final answer."
)

LM_PLANNER_INSTR = (
    "Read the two-part problem below. Do NOT solve the final answer yet. "
    "Instead, extract ONLY the first independent sub-problem whose result is needed to unlock the conditional rule.\n"
    "Reply in plain text using strictly these three sections:\n"
    "INTERMEDIATE_VAR: <r0 or X>\n"
    "SUBPROBLEM:\n<verbatim copy of the first sub-problem rules/program>\n"
    "END_SUBPROBLEM\n\n"
    "Problem:\n"
)


def format_lm_planner_prompt(tokenizer, raw_problem: str) -> str:
    msgs = [
        {"role": "system", "content": LM_PLANNER_SYSTEM},
        {"role": "user", "content": LM_PLANNER_INSTR + raw_problem},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if "<think>" in txt and "</think>" not in txt:
                txt = txt + "\n</think>\n\n"
            return txt
    return LM_PLANNER_INSTR + raw_problem


def parse_lm_planner_output(raw_plan: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse Base LM's self-discovered Stage-1 sub-problem & intermediate variable strictly from its generated text."""
    m_var = re.search(r"INTERMEDIATE_VAR\s*:\s*(r0|X)\b", raw_plan, flags=re.IGNORECASE)
    tvar = ("r0" if m_var.group(1).lower() == "r0" else "X") if m_var else None
    m_sub = re.search(r"SUBPROBLEM\s*:\s*\n(.*?)(?:END_SUBPROBLEM|$)", raw_plan, flags=re.DOTALL | re.IGNORECASE)
    sub = m_sub.group(1).strip() if m_sub else ""
    if not sub or len(sub) < 20:
        return None, None
    if tvar is None:
        if re.search(r"\br0\b", sub):
            tvar = "r0"
        elif re.search(r"\bX\b", sub):
            tvar = "X"
        else:
            return None, None
    if tvar == "r0":
        s1_prompt = (
            "Execute the following sequential boolean register program (values are 0 or 1; "
            "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
            f"{sub}\n\nWhat is the final 3-bit string r0r1r2?\n"
            "Trace each step briefly, then end with a single line: FINAL: <3-bit string>"
        )
    else:
        s1_prompt = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            f"{sub}\n\nQuery: What is the truth value of X?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
    return s1_prompt, tvar


def _build_lm_stage2_prompt_text_only(orig_prompt: str, tvar: str, s1_val: str) -> str:
    """Resolve Stage 2 directly from raw prompt text + LM-discovered intermediate value (no generator metadata!)."""
    # Try deterministic branch extraction from the raw prompt text first; else append intermediate conclusion directly!
    parsed = parse_two_stage_prompt_text_only(orig_prompt)
    if parsed["ok"] and parsed["target_var"] == tvar:
        return assemble_stage2_prompt_text_only(parsed, s1_val)
    return (
        f"Verified intermediate result from Stage 1: {tvar} = {s1_val}.\n"
        f"Apply this intermediate value to resolve the conditional rule in the problem below and solve Stage 2:\n\n{orig_prompt}"
    )


def run_p2(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    worlds_path: Path,
    max_single_tokens: int = 320,
    max_stage_tokens: int = 160,
    batch_size: int = 8,
) -> Dict[str, object]:
    print("=== PRIORITY 2: AUTONOMOUS SEQUENTIAL LOOPMOLE (ZERO METADATA) ===", flush=True)
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    suites = load_worlds04(worlds_path)
    tune_mixed = list(suites["p2_mixed_tune"])
    eval_mixed = list(suites["p2_mixed_readout"])

    expert_sds = {
        cid: torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
        for cid in range(5)
    }
    p1_router = LockedP1RouterRuntime(out_dir / "p1_locked_router.json", out_dir / "p1_locked_router_transforms.npz")

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # 1. Verify exact prefix-recompute cache parity on adapter switch (E3 -> E0) + stale-KV diagnostic!
    p0_parsed_0 = parse_two_stage_prompt_text_only(eval_mixed[0].prompt)
    assert p0_parsed_0["ok"], f"Prompt text parser failed on sample 0: {p0_parsed_0}"
    cache_parity = verify_adapter_switch_cache_parity(
        wrapper, tok, expert_sds, p0_parsed_0["stage1_prompt"],
        assemble_stage2_prompt_text_only(p0_parsed_0, "1"),
    )
    _save_json(out_dir / "p2_cache_switch_parity.json", cache_parity)
    print(f"[p2] Cache switch parity verified: {json.dumps(cache_parity)}", flush=True)

    # 2. Select best static expert STRICTLY on disjoint 12-world p2_mixed_tune!
    tune_scores = {}
    for cand_e in ("BASE", "E0", "E1", "E2", "E3", "E4"):
        outs_t, _ = _gen_bucketed(wrapper, tok, [it.prompt for it in tune_mixed], [cand_e] * len(tune_mixed), expert_sds, max_single_tokens, batch_size)
        acc_t = float(np.mean([verify_proof_validity(it, o)["answer_correct"] for it, o in zip(tune_mixed, outs_t)]))
        tune_scores[cand_e] = round(acc_t, 5)
    best_static_expert = sorted(tune_scores.keys(), key=lambda e: (-tune_scores[e], e))[0]
    print(f"[p2] Tune-selected best static expert (on 12 disjoint worlds): {best_static_expert} | scores={tune_scores}", flush=True)

    # 3. Single-shot comparators on 72 fresh mixed worlds
    all_arm_rows: Dict[str, List[Dict[str, Any]]] = {}
    all_arm_summaries: Dict[str, Dict[str, Any]] = {}

    def _run_single_shot(arm_name: str, exps: Sequence[str], extra_router_cost: Optional[Dict] = None):
        outs, cost = _gen_bucketed(wrapper, tok, [it.prompt for it in eval_mixed], exps, expert_sds, max_single_tokens, batch_size)
        rows = []
        for i, it in enumerate(eval_mixed):
            pv = verify_proof_validity(it, outs[i])
            rows.append(
                {
                    "id": it.item_id,
                    "world": it.world_id,
                    "family": it.family,
                    "form": it.form,
                    "gold": it.answer,
                    "pred": pv["pred"],
                    "correct": bool(pv["answer_correct"]),
                    "proof_valid": bool(pv["proof_valid"]),
                    "assigned_expert": exps[i],
                    "output": outs[i],
                }
            )
        by_form = {
            fm: {
                "n": sum(1 for r in rows if r["form"] == fm),
                "acc": round(float(np.mean([r["correct"] for r in rows if r["form"] == fm])), 5),
                "proof_valid": round(float(np.mean([r["proof_valid"] for r in rows if r["form"] == fm])), 5),
            }
            for fm in sorted(set(r["form"] for r in rows))
        }
        all_arm_rows[arm_name] = rows
        all_arm_summaries[arm_name] = {
            "arm": arm_name,
            "n_worlds": len(rows),
            "itt_acc": round(float(np.mean([r["correct"] for r in rows])), 5),
            "itt_proof_valid": round(float(np.mean([r["proof_valid"] for r in rows])), 5),
            "by_form": by_form,
            "cost": {**cost, "router_cost": extra_router_cost},
        }
        print(f"[p2] {arm_name:30s} | itt_acc={all_arm_summaries[arm_name]['itt_acc']:.4f} | pv={all_arm_summaries[arm_name]['itt_proof_valid']:.4f}", flush=True)
        return outs

    base_1shot_outs = _run_single_shot("single_shot_base", ["BASE"] * len(eval_mixed))
    p1_1shot_exps, _, p1_1shot_rcost = p1_router.route_prompts(wrapper, tok, [it.prompt for it in eval_mixed], batch_size=batch_size)
    _run_single_shot("single_shot_p1_routed", p1_1shot_exps, p1_1shot_rcost)
    _run_single_shot("best_static_expert_1shot", [best_static_expert] * len(eval_mixed))

    # 4. Text-only deterministic parser on all 72 prompts (ZERO metadata!)
    parsed_list = [parse_two_stage_prompt_text_only(it.prompt) for it in eval_mixed]
    parse_ok_count = sum(1 for p in parsed_list if p["ok"])
    print(f"[p2] Deterministic prompt-text-only parser succeeded on {parse_ok_count}/{len(eval_mixed)} worlds.", flush=True)
    parser_s1_prompts = [p["stage1_prompt"] if p["ok"] else None for p in parsed_list]

    # Route parsed Stage-1 prompts autonomously via locked P1 router!
    valid_p_idx = [i for i, p in enumerate(parser_s1_prompts) if p is not None]
    p1_s1_exps_valid, _, p1_s1_rcost = p1_router.route_prompts(
        wrapper, tok, [str(parser_s1_prompts[i]) for i in valid_p_idx], batch_size=batch_size
    )
    p1_s1_exps = ["BASE"] * len(eval_mixed)
    for idx, exp in zip(valid_p_idx, p1_s1_exps_valid):
        p1_s1_exps[idx] = exp

    def _parser_s2_builder(idx: int, s1_out: str):
        p = parsed_list[idx]
        if not p["ok"]:
            return None, None, True
        val = parse_stage1_value_strict(s1_out, p["target_var"])
        if val is None:
            return None, None, True  # Explicit malformed fallback -> BASE!
        return assemble_stage2_prompt_text_only(p, val), val, False

    # 4a. PRIMARY COMPUTE-MATCHED BASELINE: two_stage_base_base (2 calls x 160 tok = 320 tok)
    rows_bb, sum_bb = _run_two_stage_pipeline(
        "two_stage_base_base", wrapper, tok, eval_mixed, expert_sds,
        parser_s1_prompts, ["BASE"] * len(eval_mixed), _parser_s2_builder,
        lambda s2_ps, _vidxs: ["BASE"] * len(s2_ps), base_1shot_outs,
        max_stage_tokens=max_stage_tokens, batch_size=batch_size,
    )
    all_arm_rows["two_stage_base_base"] = rows_bb
    all_arm_summaries["two_stage_base_base"] = sum_bb
    print(f"[p2] {'two_stage_base_base':30s} | itt_acc={sum_bb['itt_acc']:.4f} | s1_acc={sum_bb['stage1_acc']:.4f} | mal={sum_bb['stage1_malformed_fallback_rate']:.4f}", flush=True)

    # 4b. Repeated single-expert baselines (same-expert e1->e1 and static->static)
    rows_e1e1, sum_e1e1 = _run_two_stage_pipeline(
        "two_stage_same_expert_e1_e1", wrapper, tok, eval_mixed, expert_sds,
        parser_s1_prompts, p1_s1_exps, _parser_s2_builder,
        lambda _s2_ps, vidxs: [p1_s1_exps[i] for i in vidxs], base_1shot_outs,
        max_stage_tokens=max_stage_tokens, batch_size=batch_size,
    )
    all_arm_rows["two_stage_same_expert_e1_e1"] = rows_e1e1
    all_arm_summaries["two_stage_same_expert_e1_e1"] = sum_e1e1
    print(f"[p2] {'two_stage_same_expert_e1_e1':30s} | itt_acc={sum_e1e1['itt_acc']:.4f} | s1_acc={sum_e1e1['stage1_acc']:.4f}", flush=True)

    rows_st2, sum_st2 = _run_two_stage_pipeline(
        "two_stage_same_expert_static", wrapper, tok, eval_mixed, expert_sds,
        parser_s1_prompts, [best_static_expert] * len(eval_mixed), _parser_s2_builder,
        lambda s2_ps, _vidxs: [best_static_expert] * len(s2_ps), base_1shot_outs,
        max_stage_tokens=max_stage_tokens, batch_size=batch_size,
    )
    all_arm_rows["two_stage_same_expert_static"] = rows_st2
    all_arm_summaries["two_stage_same_expert_static"] = sum_st2
    print(f"[p2] {'two_stage_same_expert_static':30s} | itt_acc={sum_st2['itt_acc']:.4f} | s1_acc={sum_st2['stage1_acc']:.4f}", flush=True)

    # 4c. AUTONOMOUS PLANNER 1: Deterministic prompt-text parser + Locked P1 Router e1 -> e2 + Prefix Recompute!
    def _p1_route_s2(s2_ps: Sequence[str], _vidxs: Sequence[int]) -> List[str]:
        exps, _, _ = p1_router.route_prompts(wrapper, tok, s2_ps, batch_size=batch_size)
        return exps

    rows_auto1, sum_auto1 = _run_two_stage_pipeline(
        "autonomous_parser_seq_p1", wrapper, tok, eval_mixed, expert_sds,
        parser_s1_prompts, p1_s1_exps, _parser_s2_builder, _p1_route_s2, base_1shot_outs,
        max_stage_tokens=max_stage_tokens, batch_size=batch_size,
        extra_cost={"stage1_router_cost": p1_s1_rcost},
    )
    all_arm_rows["autonomous_parser_seq_p1"] = rows_auto1
    all_arm_summaries["autonomous_parser_seq_p1"] = sum_auto1
    print(
        f"[p2] {'autonomous_parser_seq_p1':30s} | itt_acc={sum_auto1['itt_acc']:.4f} | s1_acc={sum_auto1['stage1_acc']:.4f} "
        f"| s1_rt={sum_auto1['stage1_route_acc']:.4f} | s2_rt={sum_auto1['stage2_route_acc']:.4f} | mal={sum_auto1['stage1_malformed_fallback_rate']:.4f}",
        flush=True,
    )

    # 5. AUTONOMOUS PLANNER 2: Base-LM Self-Decomposing Planner (Nanbeige4.3-3B discovers its own decomposition!)
    planner_prompts_fmt = [format_lm_planner_prompt(tok, it.prompt) for it in eval_mixed]
    t_pl0 = time.time()
    wrapper.uninstall_modifications()
    lm_plan_outs = wrapper.generate_batched(
        tok, planner_prompts_fmt, max_new_tokens=160, batch_size=batch_size,
        use_chat_template=False, disable_thinking=True, temperature=0.0,
    )
    lm_plan_cost = {
        "n_calls": len(eval_mixed),
        "prefill_tokens": sum(len(tok.encode(p, add_special_tokens=False)) for p in planner_prompts_fmt),
        "decode_tokens": sum(len(tok.encode(o, add_special_tokens=False)) if o else 0 for o in lm_plan_outs),
        "elapsed_s": round(time.time() - t_pl0, 2),
    }
    lm_plan_cost["total_tokens"] = lm_plan_cost["prefill_tokens"] + lm_plan_cost["decode_tokens"]
    lm_s1_prompts: List[Optional[str]] = []
    lm_tvars: List[Optional[str]] = []
    for raw_p in lm_plan_outs:
        s1_p, tv = parse_lm_planner_output(raw_p)
        lm_s1_prompts.append(s1_p)
        lm_tvars.append(tv)
    lm_valid_idx = [i for i, p in enumerate(lm_s1_prompts) if p is not None]
    lm_s1_exps = ["BASE"] * len(eval_mixed)
    if lm_valid_idx:
        exps_v, _, _ = p1_router.route_prompts(wrapper, tok, [str(lm_s1_prompts[i]) for i in lm_valid_idx], batch_size=batch_size)
        for idx, exp in zip(lm_valid_idx, exps_v):
            lm_s1_exps[idx] = exp

    def _lm_s2_builder(idx: int, s1_out: str):
        tv = lm_tvars[idx]
        if tv is None:
            return None, None, True
        val = parse_stage1_value_strict(s1_out, tv)
        if val is None:
            return None, None, True
        return _build_lm_stage2_prompt_text_only(eval_mixed[idx].prompt, tv, val), val, False

    rows_auto2, sum_auto2 = _run_two_stage_pipeline(
        "autonomous_lm_planner_seq_p1", wrapper, tok, eval_mixed, expert_sds,
        lm_s1_prompts, lm_s1_exps, _lm_s2_builder, _p1_route_s2, base_1shot_outs,
        max_stage_tokens=max_stage_tokens, batch_size=batch_size,
        extra_cost=lm_plan_cost,
    )
    sum_auto2["lm_self_decomposition_parse_rate"] = round(len(lm_valid_idx) / max(len(eval_mixed), 1), 5)
    all_arm_rows["autonomous_lm_planner_seq_p1"] = rows_auto2
    all_arm_summaries["autonomous_lm_planner_seq_p1"] = sum_auto2
    print(
        f"[p2] {'autonomous_lm_planner_seq_p1':30s} | itt_acc={sum_auto2['itt_acc']:.4f} | decomp_ok={len(lm_valid_idx)}/{len(eval_mixed)} "
        f"| s1_acc={sum_auto2['stage1_acc']:.4f} | s1_rt={sum_auto2['stage1_route_acc']:.4f} | s2_rt={sum_auto2['stage2_route_acc']:.4f}",
        flush=True,
    )

    # 6. ORACLE UPPER-LANE DIAGNOSTIC (uses generator metadata, WITH fixed malformed Stage-1 BASE fallback!)
    ora_s1_prompts = [str(it.meta["stage1_prompt"]) for it in eval_mixed]
    ora_s1_exps = [FAMILY_TO_EXPERT[str(it.meta["stage1_family"])] for it in eval_mixed]

    def _oracle_s2_builder(idx: int, s1_out: str):
        it = eval_mixed[idx]
        m = it.meta
        tvar = "r0" if m["stage1_family"] == "bool_circuit" else "X"
        val = parse_stage1_value_strict(s1_out, tvar)
        if val is None:
            return None, None, True  # Fixed parent bug: NEVER coerce malformed Stage-1 to 0/FALSE!
        if m["stage2_family"] == "constraint_order":
            cond = str(m["cond_if_1"]) if val == "1" else str(m["cond_if_0"])
            pool = list(m["pool"])
            clues = list(m["base_clues"]) + [cond]
            p2 = (
                f"Arrange the five items ({', '.join(pool)}) in positions 1 to 5 from left to right. "
                "There is a unique valid ordering satisfying all clues.\n\n"
                "Clues:\n" + "\n".join(f"- {c}" for c in clues) + "\n\n"
                f"Give the 5-letter left-to-right order using each item's first letter ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
                "Think step by step briefly, then end with a single line: FINAL: <5-letter code>"
            )
            return p2, val, False
        cond = str(m["cond_if_1"] if tvar == "r0" else m["cond_if_true"]) if (val in ("1", "TRUE")) else str(m["cond_if_0"] if tvar == "r0" else m["cond_if_false"])
        prems = [cond] + list(m["base_syl_lines"])
        p2 = (
            "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless "
            "'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), "
            "a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).\n\n"
            "Premises:\n" + "\n".join(f"- {p}" for p in prems) + "\n\n"
            f"Conclusion: {m['conclusion']}\n\n"
            "Think step by step briefly, then end with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        return p2, val, False

    rows_ora, sum_ora = _run_two_stage_pipeline(
        "oracle_decomp_oracle_route", wrapper, tok, eval_mixed, expert_sds,
        ora_s1_prompts, ora_s1_exps, _oracle_s2_builder,
        lambda _s2_ps, vidxs: [FAMILY_TO_EXPERT[str(eval_mixed[i].meta["stage2_family"])] for i in vidxs],
        base_1shot_outs, max_stage_tokens=max_stage_tokens, batch_size=batch_size,
    )
    all_arm_rows["oracle_decomp_oracle_route"] = rows_ora
    all_arm_summaries["oracle_decomp_oracle_route"] = sum_ora
    print(f"[p2] {'oracle_decomp_oracle_route':30s} | itt_acc={sum_ora['itt_acc']:.4f} | s1_acc={sum_ora['stage1_acc']:.4f}", flush=True)

    # 7. Paired Statistical Contrasts (PRIMARY: autonomous_parser_seq_p1 vs two_stage_base_base!)
    def _pair(ref_k: str, cand_k: str) -> Dict[str, Any]:
        ps = paired_score(all_arm_rows[ref_k], all_arm_rows[cand_k])
        vals = np.asarray(list(ps["world_effects"].values()), dtype=np.float64)
        rng = np.random.default_rng(20261214)
        bm = vals[rng.integers(0, len(vals), size=(10000, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {
            "ref": ref_k,
            "cand": cand_k,
            "n_worlds": ps["n_worlds"],
            "ref_acc": all_arm_summaries[ref_k]["itt_acc"],
            "cand_acc": all_arm_summaries[cand_k]["itt_acc"],
            "delta_pp": round(ps["item_delta"] * 100.0, 3),
            "ci95_pp": [round(float(lo) * 100.0, 3), round(float(hi) * 100.0, 3)],
            "recoveries": ps["recoveries"],
            "regressions": ps["regressions"],
            "exact_sign_p": exact_mcnemar_two_sided(ps["recoveries"], ps["regressions"]),
        }

    contrasts = {
        "PRIMARY_auto_parser_vs_two_stage_base_base": _pair("two_stage_base_base", "autonomous_parser_seq_p1"),
        "auto_parser_vs_same_expert_e1_e1": _pair("two_stage_same_expert_e1_e1", "autonomous_parser_seq_p1"),
        "auto_parser_vs_same_expert_static": _pair("two_stage_same_expert_static", "autonomous_parser_seq_p1"),
        "auto_parser_vs_single_shot_p1_routed": _pair("single_shot_p1_routed", "autonomous_parser_seq_p1"),
        "auto_parser_vs_single_shot_base": _pair("single_shot_base", "autonomous_parser_seq_p1"),
        "auto_parser_vs_best_static_1shot": _pair("best_static_expert_1shot", "autonomous_parser_seq_p1"),
        "auto_lm_planner_vs_two_stage_base_base": _pair("two_stage_base_base", "autonomous_lm_planner_seq_p1"),
        "auto_lm_planner_vs_auto_parser": _pair("autonomous_parser_seq_p1", "autonomous_lm_planner_seq_p1"),
        "oracle_vs_auto_parser": _pair("autonomous_parser_seq_p1", "oracle_decomp_oracle_route"),
        "oracle_vs_two_stage_base_base": _pair("two_stage_base_base", "oracle_decomp_oracle_route"),
    }
    holm = holm_bonferroni({k: v["exact_sign_p"] for k, v in contrasts.items()})
    for k, hp in holm.items():
        contrasts[k]["holm_p_10"] = hp

    report = {
        "phase": "P2_Autonomous_Sequential_LoopMoLE_No_Metadata",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "worlds04_sha256": sha256_file(worlds_path),
        "locked_p1_router_used": p1_router.name,
        "cache_switch_parity": cache_parity,
        "static_expert_selection_on_12_tune_worlds": {"selected": best_static_expert, "scores": tune_scores},
        "deterministic_text_parser_success_rate": round(parse_ok_count / max(len(eval_mixed), 1), 5),
        "primary_target_ge_8pp_vs_two_stage_base": bool(contrasts["PRIMARY_auto_parser_vs_two_stage_base_base"]["delta_pp"] >= 8.0),
        "arms": all_arm_summaries,
        "paired_contrasts_holm10": contrasts,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    _save_json(out_dir / "SEQUENTIAL_HANDOFF.json", report)
    _save_json(out_dir / "p2_sequential_rows.json", all_arm_rows)

    print("\n=== P2 PRIMARY SEQUENTIAL CONTRAST ===", flush=True)
    print(json.dumps(contrasts["PRIMARY_auto_parser_vs_two_stage_base_base"], indent=2), flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--max-single-tokens", type=int, default=320)
    ap.add_argument("--max-stage-tokens", type=int, default=160)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    args = ap.parse_args()
    run_p2(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, args.max_single_tokens, args.max_stage_tokens, args.eval_batch_size)
    print("P2_SEQUENTIAL_COMPLETE", flush=True)
