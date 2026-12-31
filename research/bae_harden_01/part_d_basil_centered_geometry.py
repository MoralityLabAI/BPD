#!/usr/bin/env python3
"""BAE-HARDEN-01 Part D Supplement: Exact Basil-1B Centered Dynamic Geometry Measurement.

Closes the empirical gap flagged in Astra BAE-CONFORMAL-01 §2 and Part A/D:
BAE-01 (#448) archived ONLY raw row excess kurtosis (740.9..782.1), never visit-mean-subtracted
centered dynamic kurtosis `kurt_ctrD`, native concentration `C`, balanced reuse `U`, or radius CV `V`.

Runs strictly forward-only (`torch.no_grad()`, frozen BF16 `Rhine-AI/basil-1b`, safetensors SHA-256
verified) on 48 fresh benign Stagecraft roots (`seed_band [998001..998048]`, zero historic or sealed
cohorts!), keeping diffusion-step `alpha_t` and recurrent-visit index `r in {0,1,2,3}` strictly separate.
Scheduled exclusively via VRAMorama (`--vram 3500M --max-commit 92`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fresh_stagecraft_primeenv import generate_fresh_harden_cohorts  # noqa: E402
from part_d_architectural_bifurcation import frozen_astra_ordinal_predict, frozen_bae05_predict_observer_regime  # noqa: E402

EXPECTED_BASIL_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_basil_modules(src_dir: Path) -> tuple[Any, Any, Any]:
    pkg_dir = src_dir / "basil_infer"
    pkg_name = "_bh01_basil_notriton"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def _ld(short: str) -> Any:
        full = f"{pkg_name}.{short}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{short}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    return _ld("dit"), _ld("formatting"), _ld("model")


def _row_excess_kurtosis(X: np.ndarray) -> float:
    """Mean across rows of per-row excess kurtosis along feature dimension D (matching BAE-05 / Astra!)."""
    Xc = X - X.mean(axis=-1, keepdims=True)
    m2 = np.mean(Xc**2, axis=-1)
    m4 = np.mean(Xc**4, axis=-1)
    kurt = np.where(m2 > 1e-18, m4 / np.maximum(m2**2, 1e-36) - 3.0, 0.0)
    return float(np.mean(kurt))


def _row_hoyer(X: np.ndarray) -> float:
    d = X.shape[-1]
    l1 = np.sum(np.abs(X), axis=-1)
    l2 = np.sqrt(np.sum(X**2, axis=-1)) + 1e-12
    sq_d = math.sqrt(d)
    return float(np.mean((sq_d - l1 / l2) / (sq_d - 1.0)))


def _erank(X: np.ndarray) -> float:
    t = torch.from_numpy(X).float()
    if torch.cuda.is_available():
        t = t.cuda()
    t = t - t.mean(dim=0, keepdim=True)
    # Gram eigenvalues on min(N, D) side: O(min(N,D)^2 * max(N,D)) -> <10ms on CUDA!
    n, d = t.shape
    gram = (t @ t.T) if n <= d else (t.T @ t)
    ev = torch.linalg.eigvalsh(gram).clamp_min(0.0).cpu().numpy()
    tot = float(ev.sum())
    if tot <= 1e-18:
        return 0.0
    p = ev / tot
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _astra_describe_tensor(H: np.ndarray, budget_bytes: int) -> dict[str, Any]:
    """Compute exact Astra BAE-CONFORMAL-01 geometry summary (K, C, U, V, legacy_ratio) on H [N, R, D]."""
    n, r, d = H.shape
    mu = H.mean(axis=0, keepdims=True)  # [1, R, D]
    E = H - mu  # visit-mean-subtracted dynamic residuals!

    # Sparse slots per visit for budget B (4 bytes per sparse entry)
    tot_slots = budget_bytes // 4
    base_k = tot_slots // r
    rem = tot_slots % r
    ks = [base_k + (1 if i < rem else 0) for i in range(r)]

    raw_kurts, ctr_kurts, concs, cvs, ranks, rms_list, hoyer_raw, hoyer_ctr = [], [], [], [], [], [], [], []
    for vi in range(r):
        Hv = H[:, vi, :]
        Ev = E[:, vi, :]
        raw_kurts.append(round(_row_excess_kurtosis(Hv), 4))
        ctr_kurts.append(round(_row_excess_kurtosis(Ev), 4))
        hoyer_raw.append(round(_row_hoyer(Hv), 4))
        hoyer_ctr.append(round(_row_hoyer(Ev), 4))
        rms_list.append(round(float(np.sqrt(np.mean(Hv**2))), 5))
        ranks.append(round(_erank(Hv), 4))
        # Native concentration C: median over rows of fraction of energy in top-k native coords of Ev
        ev2 = Ev**2
        tot_e = np.sum(ev2, axis=-1) + 1e-18
        top_e = np.sum(np.partition(ev2, -ks[vi], axis=-1)[:, -ks[vi]:], axis=-1)
        concs.append(float(np.median(top_e / tot_e)))
        # Radius CV V: population CV across samples of ||Ev||_2
        rad = np.sqrt(tot_e)
        cvs.append(float(np.std(rad) / max(float(np.mean(rad)), 1e-12)))

    # Unbalanced stacked erank & balanced reuse U (per BAE-CONFORMAL-01 THEORY.md / BAE-05 geometry.py!)
    stack_erank = _erank(E.reshape(n, r * d))
    sum_ranks = float(sum(ranks))
    legacy_ratio = sum_ranks / max(stack_erank, 1e-8)

    # Balanced stack: divide each visit residual by its RMS across (N, D) so each visit has equal variance!
    E_bal = np.concatenate(
        [E[:, vi, :] / max(float(np.sqrt(np.mean(E[:, vi, :] ** 2))), 1e-12) for vi in range(r)],
        axis=-1,
    )
    bal_stack_erank = _erank(E_bal)
    max_single_rank = max(ranks)
    # Reuse U = (sum(ranks) - bal_stack_erank) / max(sum(ranks) - max_single_rank, 1e-8) clipped to [0, 1]
    reuse_u = float(np.clip((sum_ranks - bal_stack_erank) / max(sum_ranks - max_single_rank, 1e-8), 0.0, 1.0))

    # Consecutive visit cosines (raw AND centered!)
    cos_raw, cos_ctr = [], []
    for vi in range(r - 1):
        a_r, b_r = H[:, vi, :], H[:, vi + 1, :]
        cr = np.sum(a_r * b_r, axis=-1) / (np.linalg.norm(a_r, axis=-1) * np.linalg.norm(b_r, axis=-1) + 1e-12)
        cos_raw.append(round(float(np.mean(cr)), 5))
        a_c, b_c = E[:, vi, :], E[:, vi + 1, :]
        cc = np.sum(a_c * b_c, axis=-1) / (np.linalg.norm(a_c, axis=-1) * np.linalg.norm(b_c, axis=-1) + 1e-12)
        cos_ctr.append(round(float(np.mean(cc)), 5))

    return {
        "n": int(n),
        "visits": int(r),
        "width": int(d),
        "budget": int(budget_bytes),
        "raw_kurt_per_visit": raw_kurts,
        "ctr_kurt_per_visit": ctr_kurts,
        "kurt_K": round(float(np.median(ctr_kurts)), 4),
        "concentration_C": round(float(np.median(concs)), 5),
        "radius_cv_V": round(float(np.median(cvs)), 5),
        "hoyer_raw_per_visit": hoyer_raw,
        "hoyer_ctr_per_visit": hoyer_ctr,
        "rms_per_visit": rms_list,
        "ranks": ranks,
        "stack_erank": round(stack_erank, 4),
        "balanced_stack_erank": round(bal_stack_erank, 4),
        "legacy_ratio": round(legacy_ratio, 4),
        "reuse_U": round(reuse_u, 5),
        "consecutive_visit_cosine_raw": cos_raw,
        "consecutive_visit_cosine_ctr": cos_ctr,
        "static_visit_mean_fraction": round(
            float(np.mean(mu**2) / max(float(np.mean(H**2)), 1e-12)), 5
        ),
    }


def run_basil_centered_geometry(model_dir: Path, upstream_src: Path, n_roots: int = 48) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required for fast BF16 Basil-1B forward pass"
    device = torch.device("cuda")

    st_path = model_dir / "model.safetensors"
    cfg_path = model_dir / "config.json"
    st_sha = _sha256_file(st_path)
    assert st_sha == EXPECTED_BASIL_SHA256, f"Basil SHA mismatch: {st_sha}"

    _, fmt_mod, model_mod = _load_basil_modules(upstream_src)
    cfg = model_mod.BasilConfig.from_json(cfg_path)
    tokenizer = fmt_mod.ChatTokenizer(str(model_dir / "tokenizer"), cfg.special_tokens)
    model = model_mod.BasilModel(cfg)
    weights = load_file(str(st_path), device="cpu")
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(device=device, dtype=torch.bfloat16)
    model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    inf = model_mod.BasilInference(model, tokenizer, device=device)
    bb = model.backbone
    schedule, _ = bb._schedule(int(cfg.loop_inference_loops))
    block_size = int(cfg.block_size)
    dim = int(cfg.dim)
    vocab_size = int(cfg.vocab_size)

    cohorts = generate_fresh_harden_cohorts()
    roots = cohorts["splits"]["train_seen"][:n_roots]
    prompts = [r["plays"]["orig"]["prompt"] for r in roots]

    # Measure separately at two diffusion steps (alpha_t=0.5 mid-diffusion & alpha_t=0.9 near-clean)
    # keeping diffusion-step and recurrent-visit indices strictly separate!
    captures_by_alpha: dict[str, list[np.ndarray]] = {"alpha_0.5": [], "alpha_0.9": []}

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for r_idx, prompt in enumerate(prompts):
            prompt_ids = inf.build_prompt(prompt, reserve=block_size, think=False)
            p_len = len(prompt_ids)
            x0 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            cache = model_mod.X0KVCache()
            rows = torch.arange(0, p_len, device=device)
            mask = ((rows[:, None] // block_size) >= (rows[None, :] // block_size))[None, None]
            g_pre = torch.Generator().manual_seed(10000 + r_idx)
            s0_pre = (torch.randn((1, p_len, dim), dtype=torch.float32, generator=g_pre) * (dim**-0.5)).to(device=device, dtype=torch.bfloat16)

            hidden = bb.tok_embeddings(x0)
            rotary = bb.rotary_emb(rows.unsqueeze(0), dtype=hidden.dtype)
            base_cond = F.silu(inf._cond_tokens(0.0, 1, p_len))
            write_src = None
            new_kvs = []
            for step, (index, iteration) in enumerate(schedule):
                if iteration is not None and bb.loop_write is not None and index == bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                    if iteration == 0 and bb.loop_state_init == "noise":
                        hidden = s0_pre
                    hidden = bb.loop_write(hidden, write_src)
                hidden, kv = bb.layers[str(index)](
                    hidden, rotary, c=base_cond, attn_mask=mask, cond_index=None, past_kv=None, return_kv=True
                )
                new_kvs.append(kv)
            cache.extend(new_kvs, p_len)
            past_kvs = cache.past()

            # Block step on uniform-noise discrete diffusion block xt_0 (exact Basil-1B DuoDiT convention!)
            g_xt = torch.Generator().manual_seed(30000 + r_idx)
            xt = torch.randint(0, vocab_size, (1, block_size), generator=g_xt, dtype=torch.long).to(device)
            positions = torch.arange(p_len, p_len + block_size, device=device).unsqueeze(0)
            rot_b = bb.rotary_emb(positions, dtype=torch.bfloat16)

            for a_key, alpha_t in (("alpha_0.5", 0.5), ("alpha_0.9", 0.9)):
                sigma_val = float(-math.log(max(alpha_t, 1e-12)))
                g_b = torch.Generator().manual_seed(20000 + r_idx + int(alpha_t * 100))
                s0_b = (torch.randn((1, block_size, dim), dtype=torch.float32, generator=g_b) * (dim**-0.5)).to(device=device, dtype=torch.bfloat16)
                h = bb.tok_embeddings(xt)
                bc = F.silu(inf._cond_tokens(sigma_val, 1, block_size))
                ws = None
                visits = []
                for step, (index, iteration) in enumerate(schedule):
                    if iteration is not None and bb.loop_write is not None and index == bb.loop_layers[0]:
                        if ws is None:
                            ws = h
                        if iteration == 0 and bb.loop_state_init == "noise":
                            h = s0_b
                        h = bb.loop_write(h, ws)
                    h = bb.layers[str(index)](
                        h, rot_b, c=bc, attn_mask=None, cond_index=None, past_kv=past_kvs[step], return_kv=False
                    )
                    if iteration is not None and index == bb.loop_layers[-1]:
                        # Capture ALL block positions [B_sz, D] (flattened across tokens or pos 0 separately)
                        visits.append(h[0].detach().float().cpu().numpy())
                captures_by_alpha[a_key].append(np.stack(visits, axis=0))  # [4, B_sz, D]

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    summary_by_alpha: dict[str, Any] = {}
    for a_key, caps in captures_by_alpha.items():
        # caps: list of [4, B_sz, D] -> stack [N_roots, 4, B_sz, D]
        arr = np.stack(caps, axis=0)
        # Convention 1: pos-0 answer token across N_roots ([N_roots, 4, D])
        H_pos0 = arr[:, :, 0, :]
        # Convention 2: all block token positions pooled ([N_roots * B_sz, 4, D], matching BAE-01 stage1_geometry!)
        H_alltok = np.transpose(arr, (0, 2, 1, 3)).reshape(-1, 4, dim)

        g_pos0_256 = _astra_describe_tensor(H_pos0, 256)
        g_pos0_512 = _astra_describe_tensor(H_pos0, 512)
        g_all_256 = _astra_describe_tensor(H_alltok, 256)
        g_all_512 = _astra_describe_tensor(H_alltok, 512)

        summary_by_alpha[a_key] = {
            "pos0_token": {
                "astra_256B": g_pos0_256,
                "astra_512B": g_pos0_512,
                "frozen_bae05_selector": frozen_bae05_predict_observer_regime(
                    kurt_ctrD=g_pos0_256["kurt_K"],
                    trajectory_redundancy=g_pos0_256["legacy_ratio"],
                    conformal_log_std=None,
                    rot_mean_angle_deg=11.0,
                ),
                "frozen_astra_defect_ablation_256B": frozen_astra_ordinal_predict(
                    g_pos0_256, 256, defect=0.21, loss=0.0, stable=True
                ),
                "frozen_astra_defect_ablation_512B": frozen_astra_ordinal_predict(
                    g_pos0_512, 512, defect=0.21, loss=0.0, stable=True
                ),
            },
            "all_block_tokens_pooled": {
                "astra_256B": g_all_256,
                "astra_512B": g_all_512,
                "frozen_bae05_selector": frozen_bae05_predict_observer_regime(
                    kurt_ctrD=g_all_256["kurt_K"],
                    trajectory_redundancy=g_all_256["legacy_ratio"],
                    conformal_log_std=None,
                    rot_mean_angle_deg=11.0,
                ),
                "frozen_astra_defect_ablation_256B": frozen_astra_ordinal_predict(
                    g_all_256, 256, defect=0.21, loss=0.0, stable=True
                ),
                "frozen_astra_defect_ablation_512B": frozen_astra_ordinal_predict(
                    g_all_512, 512, defect=0.21, loss=0.0, stable=True
                ),
            },
        }

    payload = {
        "schema": "bae-harden-01-part-d-basil-centered-geometry-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": "Rhine-AI/basil-1b",
        "schedule": "P2_R5x4_C7",
        "safetensors_sha256": st_sha,
        "forward_only_read_only": True,
        "n_fresh_roots": n_roots,
        "seed_band": [roots[0]["seed"], roots[-1]["seed"]],
        "peak_vram_mib": peak_vram_mib,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_diffusion_step": summary_by_alpha,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_p = RECEIPTS_DIR / "part_d_basil_centered_geometry.json"
    out_p.write_text(raw, encoding="utf-8", newline="\n")
    print(f"[Basil Geo] Wrote {out_p.name} sha256={hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]} in {payload['elapsed_s']}s (peak {peak_vram_mib} MiB)")
    for a_key, d in summary_by_alpha.items():
        for conv in ("pos0_token", "all_block_tokens_pooled"):
            g = d[conv]["astra_256B"]
            sel = d[conv]["frozen_bae05_selector"]
            ast = d[conv]["frozen_astra_defect_ablation_256B"]
            print(
                f"  {a_key} / {conv:23s} | rawK={g['raw_kurt_per_visit']} | ctrK={g['ctr_kurt_per_visit']} (med={g['kurt_K']}) | "
                f"C={g['concentration_C']} U={g['reuse_U']} V={g['radius_cv_V']} ratio={g['legacy_ratio']} | "
                f"BAE05={sel['predicted_fixed_byte_recon_winner']} | Astra={ast[0]}"
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure true centered dynamic kurtosis on frozen BF16 Basil-1B.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--upstream-src", type=Path, required=True)
    parser.add_argument("--n-roots", type=int, default=48)
    args = parser.parse_args()
    run_basil_centered_geometry(args.model_dir, args.upstream_src, args.n_roots)


if __name__ == "__main__":
    main()
