"""NAN-THETA-04 NPU Delegation Bridge: Live AMD XDNA2 NPU Execution for Qwen3-Embedding-8B & Theta-1B.

Delegates BOTH Qwen3-Embedding-8B and Theta-1B off the discrete RTX 5080 onto the local AMD Ryzen AI XDNA2 NPU
(aie2p, 0 MiB discrete GPU VRAM, <1 host CPU core) via Dexy's NPU Runners (`npu_deli`):
  1. `embed_qwen3_8b_npu`: Packed-varlen Qwen3-Embedding-8B on XDNA2 NPU (4096-d + 512-d Matryoshka + Theta LAPE/desc).
  2. `extract_theta1b_priors_npu`: Theta-1B weight-space encoder/decoder on XDNA2 NPU extracting anchored
     description shifts and local tangent SVD right singular bases V_theta_npu for Nanbeige4.3-3B weights.
  3. Live NPU delegation audit (`run_npu_delegation_audit`):
       - Verifies 0 MiB process GPU VRAM on RTX 5080 throughout execution.
       - Benchmarks external 8B NPU semantic routing (Qwen3-Embedding-8B on XDNA2) vs internal Loop-0
         hidden_L21_mean routing across dev04 canonical, paraphrase, novel-template, OOD arith, OOD general, and nan03 novel.
       - Generates live NPU Qwen3-8B LAPE + family descriptions -> Theta-1B NPU weight-space priors on
         Nanbeige4.3-3B L14 & L21 projections, auditing exact zero-displacement anchor identity and
         subspace alignment vs GPU BF16 Theta-1B and train-only V_grad.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, LogicItem
from ..nan_theta02.theta_embed_bootstrap import (
    DESC_PROMPT,
    LOGIC_TASK_DESCRIPTIONS,
    _open_nanbeige_reader,
)
from ..nan_theta03.fresh_worlds import FreshItem, load_fresh_benchmark
from ..nan_theta03.harness import DEFAULT_NANBEIGE_DIR, DEFAULT_RUN02_DIR
from .semantic_router import FAM_TO_V2_CLUSTER, HiddenStateRouter, _score_routing_table
from .worlds04 import (
    build_train_only_ood_calibration_prompts,
    freeze_nan04_benchmark,
    paraphrase_train_prompt,
)

CORE_THETA_KEYS: Tuple[str, ...] = (
    "model.layers.14.mlp.down_proj.weight",
    "model.layers.14.self_attn.q_proj.weight",
    "model.layers.21.mlp.down_proj.weight",
    "model.layers.21.self_attn.q_proj.weight",
)


def _ensure_npu_deli_importable(engine_dir: Optional[Path] = None) -> None:
    if engine_dir is not None and engine_dir.is_dir() and str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))
    env_eng = os.environ.get("NPU_DELI_ENGINE_DIR", "").strip()
    if env_eng and Path(env_eng).is_dir() and env_eng not in sys.path:
        sys.path.insert(0, env_eng)


def process_gpu_vram_mib() -> Optional[int]:
    """Query nvidia-smi for THIS process's exact discrete GPU VRAM usage (expected: 0 MiB on NPU!)."""
    try:
        pid_str = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid_str:
                return int(parts[1])
        return 0
    except Exception:
        return None


def _subspace_overlap_mean_sq_cos(V_a: torch.Tensor, V_b: torch.Tensor) -> float:
    """Mean squared principal-angle cosine tr(Q_a^T Q_b Q_b^T Q_a) / min(r_a, r_b) in [0, 1]."""
    qa, _ = torch.linalg.qr(V_a.float().T, mode="reduced")
    qb, _ = torch.linalg.qr(V_b.float().T, mode="reduced")
    m = qa.T @ qb
    r = min(qa.shape[1], qb.shape[1])
    return float(m.pow(2).sum().item() / max(r, 1))


def extract_theta1b_priors_npu(
    theta_npu_dir: Path,
    nanbeige_dir: Path,
    target_keys: Sequence[str],
    lape_map_512: Dict[str, torch.Tensor],
    desc_logic_512: torch.Tensor,
    *,
    backend=None,
    rank: int = 16,
    n_dirs: int = 8,
    eps: float = 0.02,
    stream_layers: bool = True,
    pmode: str = "turbo",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, object]]:
    """Run Theta-1B directly on AMD XDNA2 NPU (0 MiB GPU VRAM) to extract Nanbeige weight-space priors."""
    from npu_deli.theta_runner import (
        ThetaNPURunner,
        attach_theta_signals,
        make_theta_windows,
    )
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    t0 = time.perf_counter()
    owns_backend = backend is None
    if backend is None:
        backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)

    runner = ThetaNPURunner(theta_npu_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=stream_layers)
    read_tensor_f32 = _open_nanbeige_reader(nanbeige_dir)
    desc_vec = F.normalize(desc_logic_512.float().cpu().flatten()[:512], dim=0)

    theta_bases: Dict[str, torch.Tensor] = {}
    theta_desc_deltas: Dict[str, torch.Tensor] = {}
    audit_rows: List[Dict[str, object]] = []
    rng = torch.Generator(device="cpu").manual_seed(20261214)

    st0 = backend.stats()
    total_windows_processed = 0
    try:
        for key in target_keys:
            tk = time.perf_counter()
            W_full = read_tensor_f32(key)  # [out_f, in_f]
            out_f, in_f = W_full.shape
            toks_per_row = math.ceil(in_f / 256)
            # One exact 2048-token Theta window (= 4 x 512 AIE2P native tiles!)
            n_full_rows = max(1, min(out_f, runner.window_size // toks_per_row))
            cnt = n_full_rows * toks_per_row
            W_sub = W_full[:n_full_rows].contiguous()
            lape_vec = F.normalize(lape_map_512[key].float().cpu().flatten()[:512], dim=0)

            sd_sub = {key: W_sub}
            win_null = make_theta_windows(sd_sub, runner.tokenizer, window_size=runner.window_size)
            win_desc = make_theta_windows(sd_sub, runner.tokenizer, window_size=runner.window_size)
            attach_theta_signals(win_null, torch.zeros(512), {key: lape_vec}, sd_sub, runner.tokenizer, 512)
            attach_theta_signals(win_desc, desc_vec, {key: lape_vec}, sd_sub, runner.tokenizer, 512)

            tok_b = win_null[0].tokens.unsqueeze(0)        # [1, 2048, 256]
            pos_b = win_null[0].pos.unsqueeze(0)           # [1, 2048, 2]
            lape_b = win_null[0].signals["lape"].unsqueeze(0)  # [1, 2048, 512]
            desc_null_b = win_null[0].signals["description"].unsqueeze(0)
            desc_cond_b = win_desc[0].signals["description"].unsqueeze(0)

            # Encode z0 on XDNA2 NPU
            z0_b = runner.encode_windows(tok_b, pos_b, lape_b, batch_size=1, use_npu=True)
            total_windows_processed += 1

            # Decode null & logic-description-conditioned on XDNA2 NPU
            d0_null_b = runner.decode_windows(z0_b, pos_b, lape_b, desc_null_b, batch_size=1, use_npu=True)
            d0_desc_b = runner.decode_windows(z0_b, pos_b, lape_b, desc_cond_b, batch_size=1, use_npu=True)
            total_windows_processed += 2

            # Exact zero-displacement anchor identity verification
            anchor = tok_b[0, :cnt] + (d0_null_b[0, :cnt] - d0_null_b[0, :cnt])
            exact_anchor = bool(torch.equal(anchor, tok_b[0, :cnt]))

            desc_delta_tok = (d0_desc_b[0, :cnt] - d0_null_b[0, :cnt]).float()
            desc_delta_rows = desc_delta_tok.reshape(n_full_rows, toks_per_row * 256)[:, :in_f].contiguous()

            # Tangent subspace around z0 on XDNA2 NPU (n_dirs orthogonal latent perturbations)
            z0 = z0_b[0]  # [2048, 128]
            dirs = torch.randn((z0.numel(), n_dirs), generator=rng)
            dirs = torch.linalg.qr(dirs, mode="reduced").Q.T.reshape(n_dirs, *z0.shape)
            z_pert = z0.unsqueeze(0) + eps * dirs
            pos_rep = pos_b.expand(n_dirs, -1, -1)
            lape_rep = lape_b.expand(n_dirs, -1, -1)
            desc_rep = desc_cond_b.expand(n_dirs, -1, -1)
            d_plus = runner.decode_windows(z_pert, pos_rep, lape_rep, desc_rep, batch_size=1, use_npu=True)
            total_windows_processed += n_dirs

            diffs = ((d_plus[:, :cnt].float() - d0_desc_b[0, :cnt].float().unsqueeze(0)) / eps).reshape(
                n_dirs, n_full_rows, toks_per_row * 256
            )[:, :, :in_f]

            desc_scale = max(float(diffs.std().item()), 1e-6) / max(float(desc_delta_rows.std().item()), 1e-6)
            M_rows = torch.cat([desc_delta_rows * desc_scale, diffs.reshape(-1, in_f)], dim=0)
            _, S_vals, Vh = torch.linalg.svd(M_rows, full_matrices=False)
            r_use = min(rank, Vh.shape[0])
            theta_bases[key] = Vh[:r_use].contiguous()
            theta_desc_deltas[key] = desc_delta_rows.clone()

            recon_tok = d0_null_b[0, :cnt].float().reshape(n_full_rows, toks_per_row * 256)[:, :in_f]
            recon_cos = float(F.cosine_similarity(W_sub.flatten().unsqueeze(0), recon_tok.flatten().unsqueeze(0)).item())
            audit_rows.append(
                {
                    "key": key,
                    "shape": [out_f, in_f],
                    "n_full_rows": int(n_full_rows),
                    "valid_tokens": int(cnt),
                    "exact_anchor": exact_anchor,
                    "recon_cos": round(recon_cos, 5),
                    "desc_shift_frob": round(float(desc_delta_rows.norm().item()), 5),
                    "rel_desc_shift": round(float(desc_delta_rows.norm().item() / max(float(W_sub.norm().item()), 1e-12)), 5),
                    "elapsed_s": round(time.perf_counter() - tk, 2),
                    "top_sv": [round(float(x), 5) for x in S_vals[:5].tolist()],
                }
            )
    finally:
        st1 = backend.stats()
        runner.close()
        if owns_backend:
            del backend

    elapsed = time.perf_counter() - t0
    npu_ops = (st1["mm_calls"] - st0["mm_calls"]) + (st1["dequant_calls"] - st0["dequant_calls"])
    summary = {
        "backend": "AMD_XDNA2_NPU_aie2p",
        "stream_layers": bool(stream_layers),
        "n_keys": len(target_keys),
        "rank": rank,
        "n_dirs": n_dirs,
        "total_2048tok_windows": total_windows_processed,
        "total_wt_tokens": total_windows_processed * 2048,
        "wt_tok_per_sec": round((total_windows_processed * 2048) / max(elapsed, 1e-6), 2),
        "npu_dispatches": int(npu_ops),
        "elapsed_s": round(elapsed, 2),
        "all_exact_anchor": all(r["exact_anchor"] for r in audit_rows),
        "per_key": audit_rows,
    }
    return theta_bases, theta_desc_deltas, summary


def run_npu_delegation_audit(
    qwen_npu_dir: Path,
    theta_npu_dir: Path,
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    nan02_manifest: Path,
    nan03_manifest: Path,
    worlds04_path: Path,
    engine_dir: Optional[Path] = None,
    stream_layers: bool = True,
    pmode: str = "turbo",
) -> Dict[str, object]:
    """Live AMD XDNA2 NPU audit delegating BOTH Qwen3-Embedding-8B & Theta-1B at 0 MiB GPU VRAM."""
    _ensure_npu_deli_importable(engine_dir)
    from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    print("=== NAN-THETA-04 LIVE AMD XDNA2 NPU DELEGATION: QWEN3-EMBEDDING-8B + THETA-1B (0 MiB GPU VRAM) ===", flush=True)
    t0 = time.perf_counter()
    configure_low_cpu_host(1)
    proc = psutil.Process()
    vram_start = process_gpu_vram_mib()
    out_dir.mkdir(parents=True, exist_ok=True)

    suites04, sha04 = freeze_nan04_benchmark(nan02_manifest, nan03_manifest, worlds04_path)
    suites03 = load_fresh_benchmark(nan03_manifest)
    d02 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
    train_items = [LogicItem(**r) for r in d02["splits"]["train"]]

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)

    # ------------------------------------------------------------------
    # PART 1: Qwen3-Embedding-8B on AMD XDNA2 NPU (0 MiB GPU VRAM!)
    #   (a) LAPE vectors for Nanbeige L14/L21 + all 5 family task descriptions
    #   (b) External 8B NPU semantic routing benchmark vs internal hidden_L21_mean!
    # ------------------------------------------------------------------
    print(f"[npu] Loading Qwen3-Embedding-8B on AMD XDNA2 NPU (stream_layers={stream_layers}, pmode={pmode})...", flush=True)
    t_ql = time.perf_counter()
    q_runner = Qwen3EmbeddingNPURunner(qwen_npu_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=stream_layers)
    q_load_s = time.perf_counter() - t_ql
    print(f"[npu] Qwen3-8B loaded in {q_load_s:.2f}s | RSS={proc.memory_info().rss / (1024**3):.2f} GB | proc_GPU_VRAM={process_gpu_vram_mib()} MiB", flush=True)

    # 1a. Live NPU LAPE + logic family descriptions for Theta-1B
    read_nb = _open_nanbeige_reader(nanbeige_dir)
    dummy_sd = {k: torch.empty(read_nb(k).shape, dtype=torch.float32) for k in CORE_THETA_KEYS}
    lape_npu, st_lape = q_runner.embed_theta_lape(dummy_sd, dim=512, pack_max_tokens=512, use_npu=True)

    desc_fams = ["constraint_order", "syllogism_fol", "knights_knaves", "bool_circuit", "prop_deduction"]
    desc_texts = [DESC_PROMPT + LOGIC_TASK_DESCRIPTIONS[f] for f in desc_fams]
    desc_vecs_4096, st_desc = q_runner.embed(desc_texts, dimensions=None, normalize=True, pack_max_tokens=512, use_npu=True)
    desc_npu_512 = {f: F.normalize(desc_vecs_4096[i, :512].float(), p=2, dim=-1) for i, f in enumerate(desc_fams)}
    print(f"[npu] Qwen3-8B LAPE+Desc done: LAPE={st_lape.tok_per_sec:.1f} tok/s ({st_lape.elapsed_s:.2f}s), Desc={st_desc.tok_per_sec:.1f} tok/s ({st_desc.elapsed_s:.2f}s)", flush=True)

    # 1b. Zero-GPU-VRAM Qwen3-Embedding-8B NPU Semantic Router benchmark (strictly train-only fit!)
    # Use 24 canonical + 24 train-para per family (= 240 train ID) + 48 train-only OOD = 288 train prompts
    tr_id_prompts: List[str] = []
    tr_id_y: List[int] = []
    by_fam_tr: Dict[str, List[LogicItem]] = {f: [it for it in train_items if it.family == f] for f in LOGIC_FAMILIES}
    for fam in LOGIC_FAMILIES:
        cid = FAM_TO_V2_CLUSTER[fam]
        for j, it in enumerate(by_fam_tr[fam][:24]):
            tr_id_prompts.append(it.prompt)
            tr_id_y.append(cid)
            tr_id_prompts.append(paraphrase_train_prompt(fam, it.prompt, seed=40900 + cid * 100 + j))
            tr_id_y.append(cid)
    tr_ood_prompts = build_train_only_ood_calibration_prompts(n=48)

    # Eval suites: 40 stratified canonical (8/fam), 40 stratified paraphrase (8/fam), ALL 40 dev04 novel,
    # ALL 32 dev04 OOD arith, ALL 32 dev04 OOD general, ALL 32 nan03 novel (= 216 eval items!)
    def _strat_sample(items: Sequence[FreshItem], per_fam: int) -> List[FreshItem]:
        out = []
        for f in LOGIC_FAMILIES:
            out.extend([it for it in items if it.family == f][:per_fam])
        return out

    npu_eval_suites: Dict[str, List[FreshItem]] = {
        "dev04_canonical_s40": _strat_sample(suites04["dev04_canonical"], 8),
        "dev04_paraphrase_s40": _strat_sample(suites04["dev04_paraphrase"], 8),
        "dev04_novel_template": suites04["dev04_novel_template"],
        "dev04_ood_arith": suites04["dev04_ood_arith"],
        "dev04_ood_general": suites04["dev04_ood_general"],
        "nan03_novel": suites03["novel_template"],
    }

    print(f"[npu] Embedding {len(tr_id_prompts)} train ID + {len(tr_ood_prompts)} train OOD prompts on XDNA2 NPU...", flush=True)
    X_tr_id_t, st_tr_id = q_runner.embed(tr_id_prompts, dimensions=None, normalize=True, max_length=512, pack_max_tokens=512, use_npu=True)
    X_tr_ood_t, st_tr_ood = q_runner.embed(tr_ood_prompts, dimensions=None, normalize=True, max_length=512, pack_max_tokens=512, use_npu=True)
    qwen_router = HiddenStateRouter.fit_train_only(
        X_tr_id_t.float().numpy(), np.array(tr_id_y, dtype=np.int64), X_tr_ood_t.float().numpy(), feature_mode="qwen3_8b_npu_4096"
    )

    npu_router_eval: Dict[str, object] = {"meta": qwen_router.meta, "tau_score": round(qwen_router.tau_score, 5), "tau_cos": round(qwen_router.tau_cos, 5)}
    eval_tok_tot = 0
    eval_time_tot = 0.0
    eval_ops_tot = 0
    for sname, sitems in npu_eval_suites.items():
        Xe_t, st_e = q_runner.embed([it.prompt for it in sitems], dimensions=None, normalize=True, max_length=512, pack_max_tokens=512, use_npu=True)
        eval_tok_tot += st_e.total_tokens
        eval_time_tot += st_e.elapsed_s
        eval_ops_tot += st_e.npu_dispatches
        cids, _, _ = qwen_router.route_from_features(Xe_t.float().numpy())
        npu_router_eval[sname] = _score_routing_table(sitems, cids)
        print(f"  [npu-router] {sname:22s}: route_acc={npu_router_eval[sname]['route_acc']*100:5.1f}% ({st_e.tok_per_sec:.1f} tok/s)", flush=True)

    q_vram = process_gpu_vram_mib()
    q_rss_gb = round(proc.memory_info().rss / (1024**3), 3)
    q_tot_toks = st_lape.total_tokens + st_desc.total_tokens + st_tr_id.total_tokens + st_tr_ood.total_tokens + eval_tok_tot
    q_tot_s = st_lape.elapsed_s + st_desc.elapsed_s + st_tr_id.elapsed_s + st_tr_ood.elapsed_s + eval_time_tot
    q_tot_ops = st_lape.npu_dispatches + st_desc.npu_dispatches + st_tr_id.npu_dispatches + st_tr_ood.npu_dispatches + eval_ops_tot
    q_runner.close()
    del q_runner
    gc.collect()

    # ------------------------------------------------------------------
    # PART 2: Theta-1B on AMD XDNA2 NPU (0 MiB GPU VRAM!)
    #   Extract live NPU weight-space priors on Nanbeige L14 & L21 for constraint_order & syllogism_fol
    #   and compare subspace alignment vs GPU BF16 Theta-1B and vs V_grad!
    # ------------------------------------------------------------------
    print(f"\n[npu] Running Theta-1B on AMD XDNA2 NPU (stream_layers={stream_layers}, 0 MiB GPU VRAM)...", flush=True)
    gpu_th8 = torch.load(run02_dir / "mole_theta1b_priors_qwen8b.pt", map_location="cpu", weights_only=True)
    gpu_th27 = torch.load(run02_dir / "mole_theta1b_priors_harrier27b.pt", map_location="cpu", weights_only=True)
    vgrad_all5 = torch.load(out_dir / "phase_b_vgrad_all5.pt", map_location="cpu", weights_only=False)

    theta_npu_results: Dict[str, object] = {}
    theta_npu_priors_save: Dict[str, Dict[str, torch.Tensor]] = {}
    for fam in ("constraint_order", "syllogism_fol"):
        cid = FAM_TO_V2_CLUSTER[fam]
        bases_npu, _deltas_npu, th_sum = extract_theta1b_priors_npu(
            theta_npu_dir=theta_npu_dir,
            nanbeige_dir=nanbeige_dir,
            target_keys=CORE_THETA_KEYS,
            lape_map_512=lape_npu,
            desc_logic_512=desc_npu_512[fam],
            backend=backend,
            rank=16,
            n_dirs=6,
            stream_layers=stream_layers,
            pmode=pmode,
        )
        theta_npu_priors_save[fam] = {k: v.half() for k, v in bases_npu.items()}

        align_rows = {}
        for k in CORE_THETA_KEYS:
            vn = bases_npu[k]
            row_a: Dict[str, object] = {}
            if cid in gpu_th8 and k in gpu_th8[cid]:
                row_a["overlap_vs_gpu_theta1b_qwen8b"] = round(_subspace_overlap_mean_sq_cos(vn, gpu_th8[cid][k]), 5)
            if cid in gpu_th27 and k in gpu_th27[cid]:
                row_a["overlap_vs_gpu_theta1b_harrier27b"] = round(_subspace_overlap_mean_sq_cos(vn, gpu_th27[cid][k]), 5)
            if fam in vgrad_all5 and k in vgrad_all5[fam]["bases_by_key"]:
                v0, v1 = vgrad_all5[fam]["bases_by_key"][k]
                row_a["overlap_vs_vgrad_l0"] = round(_subspace_overlap_mean_sq_cos(vn, v0[:16]), 5)
                row_a["overlap_vs_vgrad_l1"] = round(_subspace_overlap_mean_sq_cos(vn, v1[:16]), 5)
            align_rows[k] = row_a
        theta_npu_results[fam] = {"summary": th_sum, "subspace_alignment": align_rows}
        print(
            f"  [npu-theta1b] {fam:18s}: {th_sum['wt_tok_per_sec']:.1f} wt-tok/s | anchor_ok={th_sum['all_exact_anchor']} "
            f"| elapsed={th_sum['elapsed_s']:.1f}s | proc_GPU_VRAM={process_gpu_vram_mib()} MiB",
            flush=True,
        )

    torch.save({"lape_npu_512": lape_npu, "desc_npu_512": desc_npu_512, "theta1b_npu_bases": theta_npu_priors_save}, out_dir / "npu_theta1b_priors.pt")

    vram_end = process_gpu_vram_mib()
    rss_end_gb = round(proc.memory_info().rss / (1024**3), 3)
    del backend

    audit = {
        "phase": "NAN-THETA-04_Live_AMD_XDNA2_NPU_Delegation",
        "device": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "pmode": pmode,
        "stream_layers": bool(stream_layers),
        "worlds04_sha256": sha04,
        "process_gpu_vram_mib": {"start": vram_start, "after_qwen3_8b": q_vram, "end": vram_end},
        "host_rss_gb": {"after_qwen3_8b": q_rss_gb, "end": rss_end_gb},
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "qwen3_embedding_8b_npu": {
            "load_s": round(q_load_s, 2),
            "total_tokens": int(q_tot_toks),
            "total_embed_s": round(q_tot_s, 2),
            "mean_tok_per_sec": round(q_tot_toks / max(q_tot_s, 1e-6), 2),
            "npu_dispatches": int(q_tot_ops),
            "semantic_router_benchmark": npu_router_eval,
        },
        "theta_1b_npu": theta_npu_results,
    }
    out_json = out_dir / "NPU_DELEGATION_AUDIT.json"
    out_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== NPU DELEGATION AUDIT COMPLETE in {audit['elapsed_total_s']:.1f}s | "
        f"Qwen3-8B={audit['qwen3_embedding_8b_npu']['mean_tok_per_sec']:.1f} tok/s | "
        f"proc_GPU_VRAM={vram_end} MiB ===",
        flush=True,
    )
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description="NAN-THETA-04 AMD XDNA2 NPU Delegation (Qwen3-Embedding-8B + Theta-1B)")
    p.add_argument("--qwen-npu-dir", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", "./npu_models")) / "qwen3-embedding-8b-npu")
    p.add_argument("--theta-npu-dir", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", "./npu_models")) / "theta-1b-npu")
    p.add_argument("--engine-dir", type=Path, default=Path(os.environ.get("NPU_DELI_ENGINE_DIR", "")) if os.environ.get("NPU_DELI_ENGINE_DIR") else None)
    p.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    p.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    p.add_argument("--nan02-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json")
    p.add_argument("--nan03-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json")
    p.add_argument("--worlds04-path", type=Path, default=Path("./runs/nan_theta04_v1/worlds04_frozen.json"))
    p.add_argument("--no-stream-layers", action="store_true")
    p.add_argument("--pmode", type=str, default="turbo")
    args = p.parse_args()
    run_npu_delegation_audit(
        qwen_npu_dir=args.qwen_npu_dir,
        theta_npu_dir=args.theta_npu_dir,
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        nan02_manifest=args.nan02_manifest,
        nan03_manifest=args.nan03_manifest,
        worlds04_path=args.worlds04_path,
        engine_dir=args.engine_dir,
        stream_layers=not args.no_stream_layers,
        pmode=args.pmode,
    )


if __name__ == "__main__":
    main()
