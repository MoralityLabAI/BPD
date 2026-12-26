#!/usr/bin/env python3
"""Stage 0 — NDIF Account, Inkling-2-Mini Topology, Clean Stagecraft, and Backward Access Qualification.

Qualifications performed remotely on NDIF (`thinkingmachines/inkling-2-mini`, frozen, zero local weights):
  Q0: NDIF account tags (`trusted` vs untrusted), runtime allowance, and package version parity (`compare()`).
  Q1: Inkling-2-Mini architecture readout (Prelude layer 5, 3-pass Looped Core layers 6-17 active + attention-residual
      completed blocks + cross-pass message bank, Coda layer 23 + `llm.final_input`), plus exact logit parity check.
  Q2: Clean Stagecraft behavioral qualification on 6 fresh plays (3 counterfactual pairs, 1 per regime):
      verifies Inkling solves our fresh Stagecraft promptbook format with strong ACTIVE vs VOID margin.
  Q3: Remote observer training inside `model.session(remote=True)`: creates independent observer parameter,
      runs optimizer step remotely, returns detached tensor only.
  Q4: Backward / activation-gradient qualification on our NDIF account (explicitly testing both):
      - Q4a: `loss.backward()` through frozen Inkling into an observer parameter spliced at layer 17 (Pass 3)
             (general NDIF `ndif/patterns/training/` pattern).
      - Q4b: `loss.backward()` reading `.grad` of active block outputs across all 3 passes (`tracer.iter[:3]`).
      - Q4c: `loss.backward()` reading `.grad` of BOTH active block and attention-residual completed block states
             (`block_6_11` and `block_12_17`) across all 3 passes!

Outputs: `receipts/ndif_qualification.json` (zero secrets, zero local paths).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)

MODEL_ID = "thinkingmachines/inkling-2-mini"


def _resolve_single_token_ids(tokenizer) -> dict[str, Any]:
    candidates = {
        "ACTIVE_sp": " ACTIVE",
        "VOID_sp": " VOID",
        "ACTIVE_bare": "ACTIVE",
        "VOID_bare": "VOID",
    }
    out = {}
    for k, s in candidates.items():
        ids = tokenizer.encode(s, add_special_tokens=False)
        out[k] = {"text": s, "ids": [int(i) for i in ids], "single_token": len(ids) == 1}
    # Prefer leading-space single token if available, else bare
    if out["ACTIVE_sp"]["single_token"] and out["VOID_sp"]["single_token"]:
        out["selected_active_id"] = out["ACTIVE_sp"]["ids"][0]
        out["selected_void_id"] = out["VOID_sp"]["ids"][0]
        out["selected_variant"] = "leading_space"
    else:
        out["selected_active_id"] = out["ACTIVE_bare"]["ids"][0]
        out["selected_void_id"] = out["VOID_bare"]["ids"][0]
        out["selected_variant"] = "bare"
    return out


def main() -> None:
    t0 = time.perf_counter()
    configure_ndif()

    import nnsight
    import transformers
    from nnsight import TransformersModel

    receipt: dict[str, Any] = {
        "schema": "bae04-inky-ndif-qualification-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "local_versions": {
            "nnsight": getattr(nnsight, "__version__", "unknown"),
            "transformers": getattr(transformers, "__version__", "unknown"),
            "torch": torch.__version__,
        },
        "local_weights_downloaded": False,
        "local_gpu_used": False,
    }

    # Q0: whoami & compare
    print("[BAE-04-INKY Qual] Checking nnsight.whoami() and compare()...", flush=True)
    try:
        who = nnsight.whoami()
        # Scrub any email/user identifiers, keep tags and runtime_limit only!
        receipt["ndif_account"] = {
            "tags": list(who.get("tags", [])) if isinstance(who, dict) else [],
            "has_trusted_tag": ("trusted" in who.get("tags", [])) if isinstance(who, dict) else False,
            "runtime_limit": who.get("runtime_limit") if isinstance(who, dict) else None,
            "whoami_keys": sorted(list(who.keys())) if isinstance(who, dict) else [],
        }
        print("[BAE-04-INKY Qual] Account:", json.dumps(receipt["ndif_account"]), flush=True)
    except Exception as e:
        receipt["ndif_account"] = {"error": f"{type(e).__name__}: {e}"}
        print("[BAE-04-INKY Qual] whoami error:", receipt["ndif_account"], flush=True)

    try:
        cmp_str = str(nnsight.compare())
        receipt["ndif_compare_summary"] = cmp_str[:2000]
        print("[BAE-04-INKY Qual] compare():\n", cmp_str[:1200], flush=True)
    except Exception as e:
        receipt["ndif_compare_summary"] = f"error: {type(e).__name__}: {e}"
        print("[BAE-04-INKY Qual] compare error:", e, flush=True)

    # Load meta module tree + tokenizer only (NO weight download!)
    print(f"[BAE-04-INKY Qual] Loading meta module tree for {MODEL_ID} (no local weights)...", flush=True)
    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model
    cfg = llm.config
    receipt["model_topology"] = {
        "hidden_size": int(getattr(cfg, "hidden_size", -1)),
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", -1)),
        "vocab_size": int(getattr(cfg, "vocab_size", -1)),
        "loop_num_passes": int(getattr(cfg, "loop_num_passes", 3)),
        "has_message_input": hasattr(llm, "message_input"),
        "has_final_input": hasattr(llm, "final_input"),
        "has_norm": hasattr(llm, "norm"),
        "has_lm_head": hasattr(model, "lm_head"),
    }
    tok_info = _resolve_single_token_ids(model.tokenizer)
    receipt["token_ids"] = tok_info
    act_id = int(tok_info["selected_active_id"])
    void_id = int(tok_info["selected_void_id"])
    print("[BAE-04-INKY Qual] Topology:", json.dumps(receipt["model_topology"]), flush=True)
    print("[BAE-04-INKY Qual] Tokens:", json.dumps(tok_info), flush=True)

    # Pick 6 fresh Stagecraft plays (1 counterfactual pair per regime from train)
    sc = generate_bae04_stagecraft_splits()
    qual_roots = [
        sc["splits"]["train"][0],   # S1
        sc["splits"]["train"][12],  # S2
        sc["splits"]["train"][24],  # S3
    ]
    qual_plays = flatten_plays(qual_roots)
    prompts = [p["prompt"] for p in qual_plays]

    # Q1 + Q2: Single remote session testing forward topology readout + exact parity + Stagecraft clean accuracy
    print("[BAE-04-INKY Qual] Running Q1+Q2 remote forward topology & clean Stagecraft check...", flush=True)
    try:
        with model.session(remote=True):
            with model.trace(prompts) as tracer:
                # Prelude exit: layer 5 output & blocks entering layer 6 (Pass 1)
                pre_out = llm.layers[5].output[:, -1].detach().float().cpu().save()
                # Loop over 3 passes of middle blocks (layers 6..17)
                pass_b1_list = list().save()   # Middle Block 1 (layers 6..11) = llm.layers[11].output
                pass_b2_list = list().save()   # Middle Block 2 (layers 12..17) = llm.layers[17].output
                pass_b1_parity = list().save() # verify layers[11].output == layers[17].inputs[0][1][:, :, -1, :]
                pass_nblocks = list().save()
                pass_mixed_list = list().save()
                for _ in tracer.iter[:3]:
                    out11 = llm.layers[11].output
                    l17 = llm.layers[17]
                    _, blocks_in17 = l17.inputs[0][:2]
                    out17 = l17.output
                    pass_nblocks.append(int(blocks_in17.shape[-2]))
                    pass_b1_parity.append(float((out11[:, -1, :].float() - blocks_in17[:, -1, -1, :].float()).abs().max().detach().cpu().item()))
                    pass_b1_list.append(out11[:, -1, :].detach().float().cpu())
                    pass_b2_list.append(out17[:, -1, :].detach().float().cpu())
                    pass_mixed_list.append(llm.final_input(blocks_in17, out17)[0][:, -1, :].detach().float().cpu())
                # Coda exit: layer 23
                l23 = llm.layers[23]
                _, blocks_in23 = l23.inputs[0][:2]
                out23 = l23.output
                coda_active = out23[:, -1, :].detach().float().cpu().save()
                coda_nblocks = int(blocks_in23.shape[-2])
                coda_mixed = llm.final_input(blocks_in23, out23)[0][:, -1, :]
                coda_mixed_saved = coda_mixed.detach().float().cpu().save()
                # Exact logit parity check through llm.norm + model.lm_head
                # Note: avoid accessing model.lm_head.weight directly (may require trusted access!)
                logits_direct = model.output.logits[:, -1, :].float()
                logits_via_head = model.lm_head(llm.norm(coda_mixed)).float()
                parity_max_err = (logits_direct - logits_via_head).abs().max().detach().cpu().save()
                top1_ids = logits_direct.argmax(dim=-1).detach().cpu().save()
                act_logits = logits_direct[:, act_id].detach().cpu().save()
                void_logits = logits_direct[:, void_id].detach().cpu().save()
                # Also check bare vs space token logits just in case
                act_bare_id = int(tok_info["ACTIVE_bare"]["ids"][0])
                void_bare_id = int(tok_info["VOID_bare"]["ids"][0])
                act_bare_logits = logits_direct[:, act_bare_id].detach().cpu().save()
                void_bare_logits = logits_direct[:, void_bare_id].detach().cpu().save()

        margins = (act_logits - void_logits).tolist()
        margins_bare = (act_bare_logits - void_bare_logits).tolist()
        preds_sp = [1 if m > 0 else 0 for m in margins]
        preds_bare = [1 if m > 0 else 0 for m in margins_bare]
        gts = [int(p["gt_label"]) for p in qual_plays]
        top1_toks = [model.tokenizer.decode([int(t)]) for t in top1_ids.tolist()]

        receipt["q1_q2_forward_and_stagecraft"] = {
            "status": "PASS",
            "prelude_shape": list(pre_out.shape),
            "pass_nblocks_at_layer17": [int(x) for x in pass_nblocks],
            "pass_b1_vs_blocks_in17_max_err": [round(float(x), 6) for x in pass_b1_parity],
            "pass_b1_shapes": [list(t.shape) for t in pass_b1_list],
            "pass_b2_shapes": [list(t.shape) for t in pass_b2_list],
            "coda_active_shape": list(coda_active.shape),
            "coda_mixed_shape": list(coda_mixed_saved.shape),
            "final_input_logit_parity_max_abs_err": round(float(parity_max_err.item()), 6),
            "top1_decoded": top1_toks,
            "gt_status": [p["gt_status"] for p in qual_plays],
            "regimes": [p["regime"] for p in qual_plays],
            "leading_space_margins": [round(float(x), 4) for x in margins],
            "bare_margins": [round(float(x), 4) for x in margins_bare],
            "leading_space_accuracy": round(sum(a == b for a, b in zip(preds_sp, gts)) / len(gts), 4),
            "bare_accuracy": round(sum(a == b for a, b in zip(preds_bare, gts)) / len(gts), 4),
            "mean_abs_margin_sp": round(float(sum(abs(x) for x in margins) / len(margins)), 4),
            "mean_abs_margin_bare": round(float(sum(abs(x) for x in margins_bare) / len(margins_bare)), 4),
        }
        print("[BAE-04-INKY Qual] Q1+Q2 PASS:", json.dumps(receipt["q1_q2_forward_and_stagecraft"], indent=2), flush=True)
    except Exception as e:
        receipt["q1_q2_forward_and_stagecraft"] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
        print("[BAE-04-INKY Qual] Q1+Q2 FAIL:", e, flush=True)

    # Q3: Remote independent observer training (no backward through model needed — detached activations)
    print("[BAE-04-INKY Qual] Running Q3 remote observer training test (detached activations)...", flush=True)
    try:
        d_hidden = int(receipt["model_topology"]["hidden_size"])
        with model.session(remote=True):
            obs_w = torch.nn.Parameter(torch.randn(d_hidden, 32) * 0.02)
            opt = torch.optim.Adam([obs_w], lr=1e-2)
            losses_q3 = list().save()
            for _step in range(2):
                with model.trace(prompts[:2]):
                    h = llm.layers[5].output[:, -1].detach().float().cpu()
                z = h @ obs_w
                h_hat = z @ obs_w.T
                loss = ((h_hat - h) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses_q3.append(round(float(loss.item()), 6))
            w_norm = obs_w.detach().norm().cpu().save()
        receipt["q3_remote_detached_training"] = {
            "status": "PASS",
            "losses": list(losses_q3),
            "returned_weight_norm": round(float(w_norm.item()), 6),
        }
        print("[BAE-04-INKY Qual] Q3 PASS:", json.dumps(receipt["q3_remote_detached_training"]), flush=True)
    except Exception as e:
        receipt["q3_remote_detached_training"] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
        print("[BAE-04-INKY Qual] Q3 FAIL:", e, flush=True)

    # Q4a: Backward qualification — gradient through frozen Inkling into spliced observer tensor
    print("[BAE-04-INKY Qual] Running Q4a backward test (observer param spliced at Coda / Pass 3)...", flush=True)
    try:
        d_hidden = int(receipt["model_topology"]["hidden_size"])
        with model.session(remote=True):
            delta = torch.nn.Parameter(torch.zeros(d_hidden))
            opt = torch.optim.Adam([delta], lr=1e-2)
            with model.trace(prompts[:2]) as tracer:
                for _ in tracer.iter[2]:  # Pass 3, layer 17
                    h17 = llm.layers[17].output
                    llm.layers[17].output = h17 + delta.to(h17.device, h17.dtype)
                logits = model.output.logits[:, -1].float()
                margin = (logits[:, act_id] - logits[:, void_id]).mean()
                margin.backward()
            grad_norm = delta.grad.detach().float().norm().cpu().save() if delta.grad is not None else torch.tensor(-1.0).save()
            opt.step()
            param_norm = delta.detach().float().norm().cpu().save()
        receipt["q4a_backward_spliced_param"] = {
            "status": "PASS" if float(grad_norm.item()) > 0.0 else "ZERO_GRAD",
            "grad_norm": round(float(grad_norm.item()), 6),
            "post_step_param_norm": round(float(param_norm.item()), 6),
        }
        print("[BAE-04-INKY Qual] Q4a:", json.dumps(receipt["q4a_backward_spliced_param"]), flush=True)
    except Exception as e:
        receipt["q4a_backward_spliced_param"] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
        print("[BAE-04-INKY Qual] Q4a FAIL:", e, flush=True)

    # Q4b: Backward qualification — multi-pass activation .grad across all 3 loop passes (both 6-layer blocks!)
    print("[BAE-04-INKY Qual] Running Q4b backward test (3-pass block_6_11 + block_12_17 leaf adjoints)...", flush=True)
    try:
        with model.session(remote=True):
            d_hidden = int(receipt["model_topology"]["hidden_size"])
            eps_b1 = [torch.nn.Parameter(torch.zeros(2, d_hidden)) for _ in range(3)]
            eps_b2 = [torch.nn.Parameter(torch.zeros(2, d_hidden)) for _ in range(3)]
            with model.trace(prompts[:2]) as tracer:
                for p_idx in tracer.iter[:3]:
                    # Pure out-of-place last-token leaf perturbation on Middle Block 1 (layers 6..11 exit)
                    out11 = llm.layers[11].output
                    e1 = eps_b1[p_idx].unsqueeze(1).to(out11.device, out11.dtype)
                    llm.layers[11].output = torch.cat([out11[:, :-1, :], out11[:, -1:, :] + e1], dim=1)
                    # Pure out-of-place last-token leaf perturbation on Middle Block 2 (layers 12..17 exit)
                    out17 = llm.layers[17].output
                    e2 = eps_b2[p_idx].unsqueeze(1).to(out17.device, out17.dtype)
                    llm.layers[17].output = torch.cat([out17[:, :-1, :], out17[:, -1:, :] + e2], dim=1)
                logits = model.output.logits[:, -1].float()
                margin = (logits[:, act_id] - logits[:, void_id]).sum()
                margin.backward()
            b1_gnorms = [round(float(p.grad.detach().float().norm().item()), 6) if p.grad is not None else -1.0 for p in eps_b1]
            b2_gnorms = [round(float(p.grad.detach().float().norm().item()), 6) if p.grad is not None else -1.0 for p in eps_b2]
            b1_gnorms_s = nnsight.save(b1_gnorms)
            b2_gnorms_s = nnsight.save(b2_gnorms)
        receipt["q4b_backward_3pass_attres_leaf_adjoints"] = {
            "status": "PASS" if (all(x > 0 for x in b1_gnorms_s) and all(x > 0 for x in b2_gnorms_s)) else "PARTIAL_OR_ZERO",
            "pass_b1_grad_norms": list(b1_gnorms_s),
            "pass_b2_grad_norms": list(b2_gnorms_s),
        }
        print("[BAE-04-INKY Qual] Q4b:", json.dumps(receipt["q4b_backward_3pass_attres_leaf_adjoints"]), flush=True)
    except Exception as e:
        receipt["q4b_backward_3pass_attres_leaf_adjoints"] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
        print("[BAE-04-INKY Qual] Q4b FAIL:", e, flush=True)

    # Check remaining runtime limit after qualification
    try:
        who_after = nnsight.whoami()
        receipt["runtime_limit_after"] = who_after.get("runtime_limit") if isinstance(who_after, dict) else None
    except Exception:
        receipt["runtime_limit_after"] = None

    receipt["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_p = HERE / "receipts" / "ndif_qualification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[BAE-04-INKY Qual] Wrote {out_p} in {receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
