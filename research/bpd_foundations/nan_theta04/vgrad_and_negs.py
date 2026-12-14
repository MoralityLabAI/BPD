"""NAN-THETA-04 Prep Module: All-5-Family Train-Only V_grad Priors (V0, V1, V_tied) & Frozen Base Greedy Negatives.

Strictly train-only (uses ONLY authorized historical TRAIN items from NAN-THETA-02 dataset_frozen.json;
zero val, heldout, or dev04 exposure):
  1. Computes exact FP32 per-loop gradients (g0, g1) and tied gradient (g0 + g1) across all 70 adapted matrices
     for all 5 logic families under the exact clean v2 supervision traces:
       - constraint_order : it.gold_trace (compact latent direct ordering)
       - syllogism_fol    : build_computable_proof_trace(it)
       - knights_knaves   : build_computable_proof_trace(it)
       - bool_circuit     : build_computable_proof_trace(it)
       - prop_deduction   : prop_native_star_corpus verified native Base CoTs (fallback: build_computable_proof_trace)
  2. Saves exact top-32 right singular bases (V0, V1, V_tied) in FP16 to `phase_b_vgrad_all5.pt`.
  3. Harvests a frozen, arm-independent bank of Base model greedy wrong outputs on all 960 historical TRAIN
     items (`base_train_greedy_negs_all5.json`), reusing cached NAN-THETA-02 Base train evaluations so every
     arm in Phase B SimPO receives 100% identical (chosen, rejected) streams.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, LogicItem, check_answer, extract_answer
from ..nan_theta02.nanbeige_deep_mod import TARGET_PROJS, load_nanbeige43_bf16
from ..nan_theta02.proof_traces import build_computable_proof_trace
from ..nan_theta03.harness import DEFAULT_NANBEIGE_DIR, DEFAULT_RUN02_DIR, DissectableNanbeigeWrapper
from ..nan_theta03.phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS
from ..nan_theta03.phase_c_geometry import _collect_loop_gradients_for_subset, _effective_rank, _exact_right_spectrum_gpu

FAM_TO_V2_CLUSTER: Dict[str, int] = {v: k for k, v in V2_CLUSTER_FAMILY.items()}


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def get_clean_v2_train_traces(train_items: Sequence[LogicItem], run02_dir: Path) -> Tuple[Dict[str, str], set]:
    """Return exact clean v2 supervision trace per historical train item_id + set of rescued hard prop IDs."""
    prop_star_path = run02_dir / "prop_native_star_corpus.json"
    prop_verified: Dict[str, str] = {}
    prop_rescued: set = set()
    if prop_star_path.is_file():
        d = json.loads(prop_star_path.read_text(encoding="utf-8"))
        prop_verified = dict(d.get("verified_traces", {}))
        prop_rescued = set(d.get("rescued_hard_ids", []))

    traces: Dict[str, str] = {}
    for it in train_items:
        if it.family == "constraint_order":
            traces[it.id] = it.gold_trace
        elif it.family == "prop_deduction" and it.id in prop_verified:
            traces[it.id] = prop_verified[it.id]
        else:
            traces[it.id] = build_computable_proof_trace(it)
    return traces, prop_rescued


def run_vgrad_and_negs(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    nan02_manifest: Path,
    n_fit_per_family: int = 32,
    eval_batch_size: int = 8,
    max_new_tokens: int = 320,
) -> Dict[str, object]:
    print("=== NAN-THETA-04 PREP: ALL-5-FAMILY V_GRAD PRIORS & FROZEN BASE TRAIN NEGATIVES ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    d02 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
    train_items = [LogicItem(**r) for r in d02["splits"]["train"]]
    traces, _ = get_clean_v2_train_traces(train_items, run02_dir)

    vgrad_path = out_dir / "phase_b_vgrad_all5.pt"
    negs_path = out_dir / "base_train_greedy_negs_all5.json"

    need_vgrad = not vgrad_path.is_file()
    need_negs = not negs_path.is_file()
    if not need_vgrad and not need_negs:
        print("[prep] Both phase_b_vgrad_all5.pt and base_train_greedy_negs_all5.json already cached.", flush=True)
        return {"cached": True}

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # 1. Compute train-only V_grad (V0, V1, V_tied) for all 5 families across all 70 adapted matrices
    vgrad_audit: Dict[str, object] = {}
    if need_vgrad:
        vgrad_priors: Dict[str, object] = {}
        by_fam: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for it in train_items:
            by_fam[it.family].append((it.prompt, traces[it.id]))

        for fam in LOGIC_FAMILIES:
            tf = time.time()
            cid = FAM_TO_V2_CLUSTER[fam]
            layers = list(V2_EXPERT_LAYERS[cid])
            keys = [
                f"model.layers.{li}.{'self_attn' if p in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{p}.weight"
                for li in layers
                for p in TARGET_PROJS
            ]
            fit_pairs = by_fam[fam][:n_fit_per_family]
            print(f"[vgrad] Collecting exact Loop-0/Loop-1 gradients for {fam} (cid={cid}, {len(keys)} matrices, n={len(fit_pairs)})...", flush=True)
            g_map, _ = _collect_loop_gradients_for_subset(wrapper, tok, fit_pairs, keys, verify_additivity=False)

            bases_l01: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            bases_tied: Dict[str, torch.Tensor] = {}
            fam_diag: Dict[str, object] = {}
            for k in keys:
                g0, g1 = g_map[k]
                gt = g0 + g1
                e0, v0, tot0 = _exact_right_spectrum_gpu([g0], top_k=32)
                e1, v1, tot1 = _exact_right_spectrum_gpu([g1], top_k=32)
                et, vt, tott = _exact_right_spectrum_gpu([gt], top_k=32)
                bases_l01[k] = (v0.to(torch.float16), v1.to(torch.float16))
                bases_tied[k] = vt.to(torch.float16)
                if k.endswith("21.mlp.down_proj.weight") or k.endswith("14.mlp.down_proj.weight"):
                    cos01 = float((g0.float() * g1.float()).sum().item() / max(float(g0.float().norm().item() * g1.float().norm().item()), 1e-12))
                    fam_diag[k] = {
                        "eff_rank_l0": round(_effective_rank(e0, tot0), 3),
                        "eff_rank_l1": round(_effective_rank(e1, tot1), 3),
                        "eff_rank_tied": round(_effective_rank(et, tott), 3),
                        "cos_g0_g1": round(cos01, 5),
                    }
            del g_map
            gc.collect()
            torch.cuda.empty_cache()

            vgrad_priors[fam] = {
                "cluster_id": cid,
                "layers": layers,
                "n_fit": len(fit_pairs),
                "bases_by_key": bases_l01,
                "tied_bases_by_key": bases_tied,
                "diagnostics": fam_diag,
            }
            vgrad_audit[fam] = {"elapsed_s": round(time.time() - tf, 2), "diagnostics": fam_diag}
            print(f"  [vgrad] {fam} done in {time.time()-tf:.1f}s | diag={fam_diag}", flush=True)

        torch.save(vgrad_priors, vgrad_path)
        _save_json(out_dir / "phase_b_vgrad_audit.json", vgrad_audit)
        print(f"[vgrad] Saved {vgrad_path}", flush=True)

    # 2. Build complete frozen Base greedy wrong negatives across all 960 train items
    if need_negs:
        neg_map: Dict[str, str] = {}
        evaluated_ids: set = set()
        base_correct_by_fam: Counter = Counter()
        base_total_by_fam: Counter = Counter()

        # Reuse NAN-THETA-02 cached Base train predictions (240 items)
        p_tr02 = run02_dir / "preds_base_train.json"
        if p_tr02.is_file():
            for r in json.loads(p_tr02.read_text(encoding="utf-8")):
                evaluated_ids.add(r["id"])
                base_total_by_fam[r["family"]] += 1
                if r["correct"]:
                    base_correct_by_fam[r["family"]] += 1
                elif r.get("output"):
                    neg_map[r["id"]] = str(r["output"])

        # Reuse NAN-THETA-02 prop_native_star greedy wrong outputs (covers all 192 prop_deduction items!)
        p_prop = run02_dir / "prop_native_star_corpus.json"
        if p_prop.is_file():
            dprop = json.loads(p_prop.read_text(encoding="utf-8"))
            for iid, txt in dprop.get("greedy_neg_preds", {}).items():
                if txt:
                    neg_map[iid] = str(txt)
            # Mark all prop_deduction train items as already covered
            for it in train_items:
                if it.family == "prop_deduction":
                    evaluated_ids.add(it.id)

        # Harvest untouched Base greedy outputs on remaining un-evaluated train items
        missing = [it for it in train_items if it.id not in evaluated_ids]
        print(f"[negs] Harvesting untouched Base greedy outputs on {len(missing)} remaining train items (bs={eval_batch_size})...", flush=True)
        tn = time.time()
        wrapper.uninstall_modifications()
        if missing:
            outs = wrapper.generate_batched(
                tok,
                [it.prompt for it in missing],
                max_new_tokens=max_new_tokens,
                batch_size=eval_batch_size,
                use_chat_template=True,
                disable_thinking=True,
                temperature=0.0,
            )
            for it, txt in zip(missing, outs):
                ok = check_answer(it.family, extract_answer(it.family, txt), it.gold)
                base_total_by_fam[it.family] += 1
                if ok:
                    base_correct_by_fam[it.family] += 1
                elif txt and txt.strip():
                    neg_map[it.id] = txt

        neg_counts_by_fam = Counter()
        id_to_fam = {it.id: it.family for it in train_items}
        for iid in neg_map:
            if iid in id_to_fam:
                neg_counts_by_fam[id_to_fam[iid]] += 1

        payload = {
            "n_total_negatives": len(neg_map),
            "negatives_by_family": dict(neg_counts_by_fam),
            "harvest_elapsed_s": round(time.time() - tn, 2),
            "neg_map": neg_map,
        }
        _save_json(negs_path, payload)
        print(f"[negs] Saved {len(neg_map)} frozen Base greedy train negatives in {time.time()-tn:.1f}s: {dict(neg_counts_by_fam)}", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    print(f"=== PREP COMPLETE in {time.time()-t0:.1f}s | peak_vram={peak_gb:.2f} GiB ===", flush=True)
    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return {"elapsed_s": round(time.time() - t0, 2), "peak_vram_gb": peak_gb, "vgrad_audit": vgrad_audit}


def main() -> None:
    p = argparse.ArgumentParser(description="NAN-THETA-04 All-5-Family V_grad Priors & Frozen Base Negatives")
    p.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    p.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    p.add_argument("--nan02-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json")
    p.add_argument("--n-fit", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=8)
    args = p.parse_args()
    run_vgrad_and_negs(
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        nan02_manifest=args.nan02_manifest,
        n_fit_per_family=args.n_fit,
        eval_batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()
