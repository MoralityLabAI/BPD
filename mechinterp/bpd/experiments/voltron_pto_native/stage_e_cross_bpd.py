"""Stage E: Cross-model BPD — semantic-boundary alignment, error predictability, 5 translator fits, and causal Goblin recurrence interventions."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT_REPOS = Path(__file__).resolve().parents[5]
_SIB_LT = str(_ROOT_REPOS / "LoopedTransformers" / "experiments" / "voltron_engram_native")
_SIB_DG = str(_ROOT_REPOS / "DataGoblin" / "research" / "voltron_ensemble_native")
_WIN_LT = r"\\wsl.localhost\Ubuntu-24.04\home\tester\voltron-native-01\repos\LoopedTransformers\experiments\voltron_engram_native"
_WIN_DG = r"\\wsl.localhost\Ubuntu-24.04\home\tester\voltron-native-01\repos\DataGoblin\research\voltron_ensemble_native"
_LNX_LT = "/home/tester/voltron-native-01/repos/LoopedTransformers/experiments/voltron_engram_native"
_LNX_DG = "/home/tester/voltron-native-01/repos/DataGoblin/research/voltron_ensemble_native"
for _p in (_SIB_LT, _SIB_DG, _WIN_LT, _WIN_DG, _LNX_LT, _LNX_DG):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from stage_a_profile import fast_ngram_init, patch_lfm3_cache_kwarg  # noqa: E402
from stage_b_roster import VERIFIERS, build_roster, extract_final_text  # noqa: E402
from goblin_adapter import load_native_aleph  # noqa: E402
from stage_d_ensemble import format_goblin_prompt, format_voltron_prompt  # noqa: E402
from translators import (  # noqa: E402
    build_all_translators,
    fit_error_probe_and_incremental_value,
    fit_ridge_map,
    LinearAffineTranslator,
    make_matched_dose_random_delta,
)


def capture_voltron_boundary_states(model_dir: str, items: list[dict], table_device: str = "cpu") -> list[dict]:
    """Capture last-token hidden state, layer-22 Engram gate/vec norms, and entropy at prompt semantic boundary."""
    mdir = Path(model_dir)
    if str(mdir) not in sys.path:
        sys.path.insert(0, str(mdir))
    from voltron_ngram import get_ngram_modules, load_ngram_mmap_dir, reset_ngram_caches

    tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    with fast_ngram_init(True):
        ples = load_ngram_mmap_dir(model, str(mdir / "ngram_mmap"), table_device=table_device)
    patch_lfm3_cache_kwarg(model)
    model.eval()

    # Hook last PLE layer (layer 22) output contribution & gate scalar
    captured_ple: dict[str, torch.Tensor] = {}
    last_ple = ples[-1]
    orig_proj = last_ple.proj.forward if hasattr(last_ple, "proj") else None

    gate_vals: list[torch.Tensor] = []
    ple_deltas: list[torch.Tensor] = []

    def _ple_hook(mod, inp, out):
        # Capture semantic-boundary delta = out - inp[0]
        h_in = inp[0] if isinstance(inp, tuple) else inp
        ple_deltas.append((out[:, -1, :] - h_in[:, -1, :]).detach().float().cpu())

    h_handle = last_ple.register_forward_hook(_ple_hook)
    rows = []
    try:
        for it in items:
            reset_ngram_caches(model)
            ple_deltas.clear()
            vp = format_voltron_prompt(tok, it["prompt"])
            ids = tok(vp, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
            with torch.inference_mode():
                out = model(ids, output_hidden_states=True, use_cache=False)
                h_last = out.hidden_states[-1][0, -1, :].detach().float().cpu()
                logits = out.logits[0, -1, :].float()
                probs = F.softmax(logits, dim=-1)
                ent = float(-(probs * (probs + 1e-12).log()).sum().item())
                # Short 64-tok hint for text-mediated control
                gen = model.generate(ids, max_new_tokens=64, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                hint = extract_final_text(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False).replace("<|im_end|>", ""))[:160]
            engram_delta = ple_deltas[-1].squeeze(0) if ple_deltas else torch.zeros_like(h_last)
            rows.append({
                "id": it["id"],
                "h_last": h_last,
                "engram_delta": engram_delta,
                "entropy": ent,
                "hint_text": hint,
            })
    finally:
        h_handle.remove()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def capture_goblin_states(goblin, g_tok, items: list[dict], max_new: int = 128) -> list[dict]:
    """Capture visit=1 (pre-loop), visit=11 (post-loop1), visit=21 (post-loop2), entropy, and baseline accuracy."""
    rows = []
    for it in items:
        fp = format_goblin_prompt(it)
        prefix = "```python\ndef " if it["domain"] == "python_code" else (it["spec"].get("theorem_header", "") + " := by\n  " if it["domain"] == "lean_proof" else "")
        ids = g_tok(fp, return_tensors="pt")["input_ids"].to("cuda")
        if ids.shape[1] > 1800:
            ids = ids[:, -1800:]
        with torch.inference_mode():
            logits, traces = goblin.forward_with_trace(ids, r=2, capture_visits={1, 11, 21})
            probs = F.softmax(logits[0, -1, :].float(), dim=-1)
            ent = float(-(probs * (probs + 1e-12).log()).sum().item())
            out = goblin.generate_greedy(ids, max_new_tokens=max_new, r=2, eos_token_id=g_tok.eos_token_id)
        txt = prefix + g_tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        if it["domain"] == "python_code" and not txt.rstrip().endswith("```") and "```python" in txt:
            txt = txt.split("```", 2)[1] if txt.count("```") >= 2 else txt + "\n```"
        ok, _ = VERIFIERS[it["domain"]](txt, it["spec"])
        rows.append({
            "id": it["id"],
            "h_v1": traces[1][0, -1, :].detach().float().cpu(),
            "h_v11": traces[11][0, -1, :].detach().float().cpu(),
            "h_v21": traces[21][0, -1, :].detach().float().cpu(),
            "entropy": ent,
            "passed": bool(ok),
        })
    return rows


def eval_goblin_intervention(goblin, g_tok, items: list[dict], baseline_passed: list[bool], deltas: list[torch.Tensor] | None, alpha: float = 0.25, max_new: int = 128, text_hints: list[str] | None = None) -> dict:
    w2r = r2w = n_fail = n_pass = 0
    for idx, it in enumerate(items):
        fp = format_goblin_prompt(it)
        if text_hints is not None:
            fp = f"Hint: {text_hints[idx]}\n\n{fp}"
        prefix = "```python\ndef " if it["domain"] == "python_code" else (it["spec"].get("theorem_header", "") + " := by\n  " if it["domain"] == "lean_proof" else "")
        ids = g_tok(fp, return_tensors="pt")["input_ids"].to("cuda")
        if ids.shape[1] > 1800:
            ids = ids[:, -1800:]
        interventions = None
        if deltas is not None:
            d_vec = (deltas[idx] * alpha).to(device="cuda", dtype=torch.bfloat16)
            def _hook(x, dv=d_vec):
                x2 = x.clone()
                x2[:, -1, :] = x2[:, -1, :] + dv
                return x2
            interventions = {11: _hook}
        with torch.inference_mode():
            out = goblin.generate_greedy(ids, max_new_tokens=max_new, r=2, eos_token_id=g_tok.eos_token_id, interventions=interventions)
        txt = prefix + g_tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        if it["domain"] == "python_code" and not txt.rstrip().endswith("```") and "```python" in txt:
            txt = txt.split("```", 2)[1] if txt.count("```") >= 2 else txt + "\n```"
        ok, _ = VERIFIERS[it["domain"]](txt, it["spec"])
        base = baseline_passed[idx]
        if base:
            n_pass += 1
            if not ok:
                r2w += 1
        else:
            n_fail += 1
            if ok:
                w2r += 1
    return {
        "n_total": len(items),
        "n_baseline_pass": n_pass,
        "n_baseline_fail": n_fail,
        "wrong_to_right_count": w2r,
        "right_to_wrong_count": r2w,
        "wrong_to_right_rate": round(w2r / max(n_fail, 1), 4),
        "right_to_wrong_rate": round(r2w / max(n_pass, 1), 4),
        "net_acc": round((n_pass - r2w + w2r) / max(len(items), 1), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voltron-dir", default=r"D:\models\voltron-1.2-mini")
    ap.add_argument("--goblin-weights", default=r"C:\Users\patri\.gemini\antigravity\scratch\aleph-step8751-2.29b\native_bf16.safetensors")
    ap.add_argument("--goblin-tok", default=r"C:\Users\patri\aleph-100m-export\llama24")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--disable-triton-conv", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.disable_triton_conv:
        sys.modules["triton"] = None  # type: ignore[assignment]

    roster = build_roster(seed=20261207)
    dev_items = [x for i, x in enumerate(roster) if i % 2 == 0]
    eval_items = [x for i, x in enumerate(roster) if i % 2 == 1]

    # 1. Capture Voltron semantic-boundary activations
    v_dev = capture_voltron_boundary_states(args.voltron_dir, dev_items)
    v_ev = capture_voltron_boundary_states(args.voltron_dir, eval_items)

    # 2. Load Goblin sequentially & capture states across recurrences
    goblin, g_tok = load_native_aleph(args.goblin_weights, tokenizer_dir=args.goblin_tok, device="cuda", dtype=torch.bfloat16)
    g_dev = capture_goblin_states(goblin, g_tok, dev_items, max_new=args.max_new_tokens)
    g_ev = capture_goblin_states(goblin, g_tok, eval_items, max_new=args.max_new_tokens)

    # Save semantic-boundary traces to artifact tensor file (non-Git or compact summary)
    xv_dev = torch.stack([r["h_last"] for r in v_dev])
    xv_ev = torch.stack([r["h_last"] for r in v_ev])
    xg_dev_v11 = torch.stack([r["h_v11"] for r in g_dev])
    xg_ev_v11 = torch.stack([r["h_v11"] for r in g_ev])
    xg_dev_v21 = torch.stack([r["h_v21"] for r in g_dev])
    xg_ev_v21 = torch.stack([r["h_v21"] for r in g_ev])
    # Target repair delta: shift toward visit=21 residual trajectory & correct-class centroid contrast
    yg_dev_right = torch.tensor([r["passed"] for r in g_dev])
    yg_ev_right = torch.tensor([r["passed"] for r in g_ev])

    # 3. Does Voltron representation add information beyond Goblin's own state?
    ent_v_dev = torch.tensor([[r["entropy"], float(r["engram_delta"].norm().item())] for r in v_dev])
    ent_v_ev = torch.tensor([[r["entropy"], float(r["engram_delta"].norm().item())] for r in v_ev])
    g_feat_dev = torch.cat([torch.tensor([[r["entropy"]] for r in g_dev]), xg_dev_v11[:, :16]], dim=1)
    g_feat_ev = torch.cat([torch.tensor([[r["entropy"]] for r in g_ev]), xg_ev_v11[:, :16]], dim=1)
    v_feat_dev = torch.cat([ent_v_dev, xv_dev[:, :16]], dim=1)
    v_feat_ev = torch.cat([ent_v_ev, xv_ev[:, :16]], dim=1)
    probe_report = fit_error_probe_and_incremental_value(
        g_feat_dev, v_feat_dev, yg_dev_right.float(),
        g_feat_ev, v_feat_ev, yg_ev_right.float(),
        lam=10.0,
    )

    # 4. Fit all 5 translators mapping Voltron h_last -> Goblin h_v21
    translators = build_all_translators(xv_dev, xg_dev_v21, yg_dev_right, rank=16, lam=25.0)
    # Also fit target-only control: Goblin h_v1 -> Goblin h_v21
    xg_dev_v1 = torch.stack([r["h_v1"] for r in g_dev])
    xg_ev_v1 = torch.stack([r["h_v1"] for r in g_ev])
    w_t, mx_t, my_t = fit_ridge_map(xg_dev_v1, xg_dev_v21, lam=25.0)
    target_only_tr = LinearAffineTranslator(w_t, mx_t, my_t, name="target_only")

    fit_metrics = {}
    deltas_by_arm: dict[str, list[torch.Tensor]] = {}
    for name, tr in translators.items():
        with torch.no_grad():
            pred = tr(xv_ev).float()
        cos = float(F.cosine_similarity(pred, xg_ev_v21, dim=-1).mean().item())
        mse = float(F.mse_loss(pred, xg_ev_v21).item())
        fit_metrics[name] = {"eval_cosine": round(cos, 4), "eval_mse": round(mse, 4)}
        deltas_by_arm[name] = [pred[i] - xg_ev_v11[i] for i in range(len(eval_items))]

    with torch.no_grad():
        pred_to = target_only_tr(xg_ev_v1).float()
    fit_metrics["target_only"] = {
        "eval_cosine": round(float(F.cosine_similarity(pred_to, xg_ev_v21, dim=-1).mean().item()), 4),
        "eval_mse": round(float(F.mse_loss(pred_to, xg_ev_v21).item()), 4),
    }

    # 5. Execute actual causal interventions on held-out eval items
    base_ev = [r["passed"] for r in g_ev]
    interventions_report = {
        "intact": eval_goblin_intervention(goblin, g_tok, eval_items, base_ev, None, max_new=args.max_new_tokens),
        "target_only": eval_goblin_intervention(
            goblin, g_tok, eval_items, base_ev, [pred_to[i] - xg_ev_v11[i] for i in range(len(eval_items))],
            alpha=args.alpha, max_new=args.max_new_tokens,
        ),
        "text_mediated": eval_goblin_intervention(
            goblin, g_tok, eval_items, base_ev, None,
            max_new=args.max_new_tokens, text_hints=[r["hint_text"] for r in v_ev],
        ),
    }
    for name, d_list in deltas_by_arm.items():
        interventions_report[f"translator_{name}"] = eval_goblin_intervention(
            goblin, g_tok, eval_items, base_ev, d_list, alpha=args.alpha, max_new=args.max_new_tokens
        )

    # Shuffled-source, random-direction, and matched-dose controls (referenced to bpd_subspace translator)
    ref_deltas = deltas_by_arm["bpd_subspace"]
    shuffled_deltas = [ref_deltas[(i + 1) % len(ref_deltas)] for i in range(len(ref_deltas))]
    interventions_report["ctrl_shuffled_source"] = eval_goblin_intervention(
        goblin, g_tok, eval_items, base_ev, shuffled_deltas, alpha=args.alpha, max_new=args.max_new_tokens
    )
    matched_deltas = [make_matched_dose_random_delta(d, seed=300 + i) for i, d in enumerate(ref_deltas)]
    interventions_report["ctrl_matched_dose"] = eval_goblin_intervention(
        goblin, g_tok, eval_items, base_ev, matched_deltas, alpha=args.alpha, max_new=args.max_new_tokens
    )
    mean_norm = float(torch.stack([d.norm() for d in ref_deltas]).mean().item())
    g = torch.Generator().manual_seed(999)
    rand_dir = torch.randn(ref_deltas[0].shape, generator=g, dtype=ref_deltas[0].dtype)
    rand_dir = rand_dir / rand_dir.norm().clamp_min(1e-8) * mean_norm
    interventions_report["ctrl_random_direction"] = eval_goblin_intervention(
        goblin, g_tok, eval_items, base_ev, [rand_dir for _ in ref_deltas], alpha=args.alpha, max_new=args.max_new_tokens
    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Save compact activation bundle alongside receipt (outside git or local scratch)
    report = {
        "schema": "voltron-native-01/stage-e-cross-bpd",
        "dev_n": len(dev_items),
        "eval_n": len(eval_items),
        "alpha": args.alpha,
        "error_probe_incremental_value": probe_report,
        "translator_fit_metrics": fit_metrics,
        "causal_interventions_eval": interventions_report,
    }
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DONE Stage E:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
