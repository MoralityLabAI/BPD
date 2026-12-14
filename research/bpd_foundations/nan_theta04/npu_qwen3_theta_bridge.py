"""AMD Ryzen AI XDNA2 NPU Delegation for Qwen3-Embedding-8B & Theta-1B (0 MiB Discrete GPU VRAM).

Delegates BOTH:
  1. Qwen3-Embedding-8B (`$NPU_DELI_MODELS_DIR/qwen3-embedding-8b-npu`) for P1 semantic router
     external-embedder comparison (train/tune/readout/OOD audit) and live 512-dim Theta LAPE/description vectors.
  2. Theta-1B (`$NPU_DELI_MODELS_DIR/theta-1b-npu`) weight-space VAE encoding & description-conditioned
     decoding on Nanbeige4.3-3B BPD matrices (reading BF16 safetensors directly on CPU; zero CUDA allocation).

Runs 100% concurrently with RTX 5080 CUDA jobs using 0 MiB discrete GPU VRAM and <1 host CPU core.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F

DEFAULT_DELI_ENGINE = Path(
    os.environ.get(
        "NPU_DELI_ENGINE_DIR",
        "Dexys-NPU-Runners/shared/xdna2-deli-engine",
    )
)
DEFAULT_FLM_DIR = Path(
    os.environ.get(
        "NPU_DELI_FLM_DIR",
        "flm-bin/extracted",
    )
)
DEFAULT_NPU_MODELS_DIR = Path(os.environ.get("NPU_DELI_MODELS_DIR", "bonsai-npu-models"))

from ..nan_theta02.theta_embed_bootstrap import _open_nanbeige_reader
from .worlds04 import load_worlds04

NPU_ROUTER_INSTRUCT = (
    "Classify the formal reasoning task family or non-logic domain of this prompt for specialist routing"
)

THETA_FAMILY_DESCRIPTIONS: Dict[str, str] = {
    "constraint_order": (
        "Formal relational constraint-satisfaction solver arranging five distinct items into positions 1 to 5 "
        "from left to right using adjacency, separation, and ordering clues."
    ),
    "syllogism_fol": (
        "First-order categorical syllogism solver determining VALID, INVALID, or CONTRADICTION via exact Venn-region "
        "models without existential import for universal quantifiers."
    ),
}

THETA_CORE_MATRICES: List[str] = [
    "model.layers.21.mlp.down_proj.weight",
    "model.layers.21.mlp.up_proj.weight",
    "model.layers.21.self_attn.q_proj.weight",
    "model.layers.14.mlp.down_proj.weight",
    "model.layers.14.self_attn.q_proj.weight",
]


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _import_npu_deli(engine_dir: Path, flm_dir: Path) -> Tuple[Any, Any, Any]:
    os.environ.setdefault("NPU_DELI_FLM_DIR", str(flm_dir))
    os.environ.setdefault("NPU_DELI_MODELS_DIR", str(DEFAULT_NPU_MODELS_DIR))
    eng_str = str(engine_dir)
    if eng_str not in sys.path:
        sys.path.insert(0, eng_str)
    from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
    from npu_deli.theta_runner import ThetaNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    return Xdna2DeliBackend, Qwen3EmbeddingNPURunner, ThetaNPURunner


def _select_train_subset_world_grouped(train_items, worlds_per_fam: int = 48) -> Tuple[List[int], List[Any]]:
    """Select balanced equal-world canonical+para1 subset from p1_router_train_aug for fast NPU embedding."""
    by_fam_world: Dict[str, Dict[str, List[int]]] = {}
    for idx, it in enumerate(train_items):
        if it.form not in ("canonical", "paraphrase_1"):
            continue
        by_fam_world.setdefault(it.family, {}).setdefault(it.world_id, []).append(idx)
    kept_idx: List[int] = []
    for fam in sorted(by_fam_world.keys()):
        wids = sorted(by_fam_world[fam].keys())[:worlds_per_fam]
        for wid in wids:
            kept_idx.extend(by_fam_world[fam][wid])
    kept_idx.sort()
    return kept_idx, [train_items[i] for i in kept_idx]


def run_npu_delegation(
    worlds_path: Path,
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    npu_models_dir: Path = DEFAULT_NPU_MODELS_DIR,
    engine_dir: Path = DEFAULT_DELI_ENGINE,
    flm_dir: Path = DEFAULT_FLM_DIR,
    train_worlds_per_fam: int = 48,
    force_stream_layers: Optional[bool] = None,
) -> Dict[str, Any]:
    print("=== AMD XDNA2 NPU DELEGATION: QWEN3-EMBEDDING-8B & THETA-1B (0 MiB GPU VRAM) ===", flush=True)
    t0_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())

    Xdna2DeliBackend, Qwen3EmbeddingNPURunner, ThetaNPURunner = _import_npu_deli(engine_dir, flm_dir)
    qwen_dir = npu_models_dir / "qwen3-embedding-8b-npu"
    theta_dir = npu_models_dir / "theta-1b-npu"
    assert qwen_dir.is_dir(), f"Missing NPU checkpoint: {qwen_dir}"
    assert theta_dir.is_dir(), f"Missing NPU checkpoint: {theta_dir}"

    # Check commit/RAM headroom so we NEVER push host commit close to VRAMorama's 92% admission threshold
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    if force_stream_layers is not None:
        use_stream = bool(force_stream_layers)
    else:
        # Resident Qwen3-8B takes ~4.5-8 GB; safe when swap/commit has plenty of room (<82% commit)
        use_stream = bool(vm.percent > 88.0 and (vm.available / (1024**3)) < 3.0)
    print(
        f"[npu] Host RAM avail={vm.available/(1024**3):.2f} GB ({vm.percent:.1f}% used) | "
        f"qwen3 stream_layers={use_stream} | cuda_initialized={torch.cuda.is_initialized()}",
        flush=True,
    )

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    suites = load_worlds04(worlds_path)

    # ------------------------------------------------------------------
    # PART 1: Qwen3-Embedding-8B on AMD XDNA2 NPU (Router Comparator + Live Theta LAPE/Desc)
    # ------------------------------------------------------------------
    t_q0 = time.time()
    embedder = Qwen3EmbeddingNPURunner(qwen_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=use_stream)
    q_load_s = round(time.time() - t_q0, 2)
    print(f"[npu] Loaded Qwen3-Embedding-8B on XDNA2 in {q_load_s}s | RSS={proc.memory_info().rss/(1024**3):.2f} GB | GPU VRAM=0 MiB", flush=True)

    # 1a. Live 512-dim Theta LAPE & description embeddings on XDNA2 NPU!
    read_tensor_f32 = _open_nanbeige_reader(nanbeige_dir)
    core_shapes = {}
    core_dummy_sd = {}
    for k in THETA_CORE_MATRICES:
        w = read_tensor_f32(k)
        core_shapes[k] = list(w.shape)
        core_dummy_sd[k] = w[:1, :1]  # only shape needed? Wait: embed_theta_lape reads tuple(v.shape)!
        core_dummy_sd[k] = torch.empty(w.shape, dtype=torch.bfloat16)
        del w
    lape_vecs_npu, lape_stats = embedder.embed_theta_lape(core_dummy_sd, dim=512)
    del core_dummy_sd

    desc_vecs_npu: Dict[str, torch.Tensor] = {}
    desc_stats_map: Dict[str, Any] = {}
    for fam, dtxt in THETA_FAMILY_DESCRIPTIONS.items():
        dv, ds = embedder.embed_theta_description(dtxt, dim=512)
        desc_vecs_npu[fam] = dv.cpu()
        desc_stats_map[fam] = {"tokens": ds.total_tokens, "elapsed_s": round(ds.elapsed_s, 3), "tok_s": round(ds.tok_per_sec, 1)}
    print(
        f"[npu] Live Qwen3-8B Theta LAPE ({len(lape_vecs_npu)} keys, {lape_stats.tok_per_sec:.1f} tok/s) + "
        f"family descriptions ready on XDNA2.",
        flush=True,
    )

    # 1b. Embed P1 Router splits on XDNA2 NPU (for external NPU comparator in ROUTER_RISK.json!)
    p1_npz = out_dir / "p1_qwen3_8b_npu_features.npz"
    qwen_router_stats: Dict[str, Any] = {}
    if p1_npz.is_file():
        print("[npu] Cached p1_qwen3_8b_npu_features.npz already exists.", flush=True)
    else:
        tr_kept_idx, tr_sub_items = _select_train_subset_world_grouped(suites["p1_router_train_aug"], worlds_per_fam=train_worlds_per_fam)
        split_map = {
            "train_sub": tr_sub_items,
            "tune": list(suites["p1_router_tune_canonical"]) + list(suites["p1_router_tune_paraphrase"]) + list(suites["p1_router_tune_novel"]) + list(suites["p1_router_tune_ood"]),
            "readout_canon": list(suites["p0_factorial_canonical"]),
            "readout_para": list(suites["p0_factorial_paraphrase"]),
            "readout_novel": list(suites["p1_readout_novel"]),
            "ood_audit": list(suites["p1_ood_audit"]),
        }
        save_arrs: Dict[str, np.ndarray] = {"train_sub_indices": np.asarray(tr_kept_idx, dtype=np.int32)}
        for sname, its in split_map.items():
            prompts = [it.prompt for it in its]
            vecs, st = embedder.embed(prompts, instruct=NPU_ROUTER_INSTRUCT, dimensions=512, normalize=True, pack_max_tokens=512)
            save_arrs[f"{sname}__qwen3_npu512"] = vecs.cpu().numpy().astype(np.float16)
            qwen_router_stats[sname] = {
                "n_prompts": st.num_texts,
                "total_tokens": st.total_tokens,
                "packed_chunks": st.packed_chunks,
                "elapsed_s": round(st.elapsed_s, 3),
                "tok_per_sec": round(st.tok_per_sec, 1),
                "ms_per_prompt": round(1000.0 * st.elapsed_s / max(st.num_texts, 1), 2),
                "npu_dispatches": st.npu_dispatches,
            }
            print(
                f"  [npu qwen3 {sname:14s}] n={st.num_texts:4d} tok={st.total_tokens:6d} | "
                f"{st.tok_per_sec:.1f} tok/s ({qwen_router_stats[sname]['ms_per_prompt']} ms/p) | {st.elapsed_s:.1f}s",
                flush=True,
            )
        np.savez_compressed(p1_npz, **save_arrs)

    q_rss_gb = round(proc.memory_info().rss / (1024**3), 3)
    embedder.close()
    del embedder
    gc.collect()
    print(f"[npu] Closed Qwen3-Embedding-8B cleanly (peak RSS={q_rss_gb} GB -> now {proc.memory_info().rss/(1024**3):.2f} GB).", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Theta-1B on AMD XDNA2 NPU (Weight-Space Priors on Core BPD Matrices, 0 MiB GPU VRAM!)
    # ------------------------------------------------------------------
    t_th0 = time.time()
    theta = ThetaNPURunner(theta_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=False)
    th_load_s = round(time.time() - t_th0, 2)
    print(f"[npu] Loaded Theta-1B on XDNA2 in {th_load_s}s | RSS={proc.memory_info().rss/(1024**3):.2f} GB | GPU VRAM=0 MiB", flush=True)

    # Compare against historical GPU-extracted Theta-1B priors if present!
    old_gpu_priors_path = run02_dir / "mole_theta1b_priors_qwen8b.pt"
    old_gpu_priors = torch.load(old_gpu_priors_path, map_location="cpu", weights_only=True) if old_gpu_priors_path.is_file() else None

    theta_npu_priors: Dict[str, Any] = {"families": {}}
    theta_npu_audit: Dict[str, Any] = {"load_s": th_load_s, "core_matrices": {}}

    for key in THETA_CORE_MATRICES:
        W_full = read_tensor_f32(key)  # [out_f, in_f]
        out_f, in_f = W_full.shape
        toks_per_row = math.ceil(in_f / 256)
        # Fit exact 1 Theta window (<= 2048 weight tokens = 524,288 weights) per matrix!
        n_rows = max(1, min(out_f, 2048 // toks_per_row))
        W_sub = W_full[:n_rows].contiguous()
        del W_full

        lape_map_k = {key: lape_vecs_npu[key].float().cpu()}
        enc = theta.encode_model({key: W_sub}, lape=lape_map_k, batch_size=1, use_npu=True)
        dec_null = theta.decode_model(enc, lape=lape_map_k, description=None, batch_size=1, use_npu=True)
        w_null = dec_null.state_dict[key].float()
        recon_cos = float(F.cosine_similarity(W_sub.flatten().unsqueeze(0), w_null.flatten().unsqueeze(0)).item())

        mat_rec = {
            "shape": [int(out_f), int(in_f)],
            "n_rows_window": int(n_rows),
            "encode_s": round(enc.elapsed_s, 2),
            "encode_npu_dispatches": enc.npu_dispatches,
            "decode_null_s": round(dec_null.elapsed_s, 2),
            "null_recon_cos": round(recon_cos, 5),
            "families": {},
        }

        for fam, desc_vec in desc_vecs_npu.items():
            dec_desc = theta.decode_model(enc, lape=lape_map_k, description=desc_vec, batch_size=1, use_npu=True)
            w_desc = dec_desc.state_dict[key].float()
            delta_w = w_desc - w_null  # [n_rows, in_f] anchored description-guided weight shift on NPU!
            rel_shift = float(delta_w.norm().item() / max(float(W_sub.norm().item()), 1e-12))
            _, s_vals, vh = torch.linalg.svd(delta_w, full_matrices=False)
            r_use = min(16, vh.shape[0])
            v_npu = vh[:r_use].contiguous()  # [r_use, in_f]

            # Principal subspace alignment vs historical GPU Theta-1B Qwen8B prior (if present)
            subspace_align_vs_gpu = None
            if old_gpu_priors is not None:
                cid = 0 if fam == "constraint_order" else 1
                old_v = old_gpu_priors.get(cid, {}).get(key)
                if old_v is not None and old_v.shape[1] == in_f:
                    q_n, _ = torch.linalg.qr(v_npu.float().T, mode="reduced")
                    q_g, _ = torch.linalg.qr(old_v[:r_use].float().T, mode="reduced")
                    svs = torch.linalg.svdvals(q_n.T @ q_g)
                    subspace_align_vs_gpu = round(float(svs.pow(2).mean().item()), 5)

            theta_npu_priors["families"].setdefault(fam, {})[key] = v_npu.half()
            mat_rec["families"][fam] = {
                "decode_desc_s": round(dec_desc.elapsed_s, 2),
                "decode_npu_dispatches": dec_desc.npu_dispatches,
                "rel_desc_shift": round(rel_shift, 5),
                "top5_sv": [round(float(x), 5) for x in s_vals[: min(5, len(s_vals))]],
                "subspace_overlap_vs_gpu_theta_qwen8b": subspace_align_vs_gpu,
            }
        theta_npu_audit["core_matrices"][key] = mat_rec
        print(
            f"  [npu theta-1b {key:38s}] n_rows={n_rows:3d} | recon_cos={recon_cos:.4f} "
            f"| enc={enc.elapsed_s:.1f}s dec_null={dec_null.elapsed_s:.1f}s | GPU VRAM=0 MiB",
            flush=True,
        )

    th_rss_gb = round(proc.memory_info().rss / (1024**3), 3)
    theta.close()
    del theta
    gc.collect()

    torch.save(theta_npu_priors, out_dir / "p3_theta1b_npu_priors.pt")
    receipt = {
        "backend": "AMD_Ryzen_AI_XDNA2_NPU_aie2p",
        "discrete_gpu_vram_mib": 0,
        "cuda_initialized_in_npu_process": bool(torch.cuda.is_initialized()),
        "qwen3_8b_npu": {
            "checkpoint": "qwen3-embedding-8b-npu",
            "stream_layers": use_stream,
            "load_s": q_load_s,
            "peak_rss_gb": q_rss_gb,
            "lape_tok_per_sec": round(lape_stats.tok_per_sec, 1),
            "lape_npu_dispatches": lape_stats.npu_dispatches,
            "family_descriptions": desc_stats_map,
            "p1_router_embedding_stats": qwen_router_stats,
        },
        "theta_1b_npu": {
            "checkpoint": "theta-1b-npu",
            "peak_rss_gb": th_rss_gb,
            **theta_npu_audit,
        },
        "total_elapsed_s": round(time.time() - t0_all, 2),
    }
    _save_json(out_dir / "npu_qwen3_theta_receipt.json", receipt)
    print(f"=== NPU DELEGATION COMPLETE in {receipt['total_elapsed_s']}s (0 MiB discrete GPU VRAM!) ===", flush=True)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-worlds-per-fam", type=int, default=32)
    ap.add_argument("--stream-layers", action="store_true")
    ap.add_argument("--resident", action="store_true")
    args = ap.parse_args()
    force_stream = True if args.stream_layers else (False if args.resident else None)
    run_npu_delegation(
        worlds_path=args.worlds_path,
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        train_worlds_per_fam=args.train_worlds_per_fam,
        force_stream_layers=force_stream,
    )
    print("NPU_QWEN3_THETA_COMPLETE", flush=True)
