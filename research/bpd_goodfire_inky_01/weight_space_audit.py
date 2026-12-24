"""Exact Official 26.4B Static Weight-Space Architectural Audit for BPD-GOODFIRE-INKY-01.

Streams exact official BF16/F32 tensors layer-by-layer via HTTP Range requests directly from
pinned HuggingFace revisions (ZERO persisted model weight storage on disk, ZERO GPU VRAM):
  - Stock control: thinkingmachines/Inkling-2-Mini @ 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c
  - Modified arm:  Goodfire/Inkling-2-Mini-QK-Neurons @ 272377ffb77459d7a369b01a90b8f3e68657ed00

Evidence class (EvalMath CLV-01): `exact_static_weight_telemetry_official_26b`.
Does NOT claim behavioral competence or activation-space causal reliability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

STOCK_REPO = "thinkingmachines/Inkling-2-Mini"
STOCK_REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
QK_REPO = "Goodfire/Inkling-2-Mini-QK-Neurons"
QK_REV = "272377ffb77459d7a369b01a90b8f3e68657ed00"

STOCK_URL = f"https://huggingface.co/{STOCK_REPO}/resolve/{STOCK_REV}/model-00001-of-00001.safetensors"
QK_URL = f"https://huggingface.co/{QK_REPO}/resolve/{QK_REV}/qk_neurons.safetensors"

GLOBAL_LAYERS = {5, 11, 17, 23}
D_MODEL = 2304
N_QH = 24
N_KVH = 8
HEAD_DIM = 128
M_NEURONS = 256
OUTLIER_COORD = 2027  # Goodfire Nov 2026 cross-loop coordination outlier d_2027


def _load_hf_token(token_file: str | None = None) -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if token_file and os.path.isfile(token_file):
        t = Path(token_file).read_text(encoding="utf-8").strip()
        if t:
            return t
    return None


def fetch_range(url: str, start: int, end: int, hf_token: str | None = None, retries: int = 4) -> bytes:
    headers = {"User-Agent": "BPD-Goodfire-Inky01-Audit/1.0", "Range": f"bytes={start}-{end}"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                expected = end - start + 1
                if len(data) != expected:
                    raise IOError(f"Short read: got {len(data)}, expected {expected}")
                return data
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed range {start}-{end} on {url}: {last_err}")


def fetch_header(url: str, hf_token: str | None = None) -> tuple[int, dict[str, Any], str]:
    prefix = fetch_range(url, 0, 7, hf_token=hf_token)
    hdr_len = struct.unpack("<Q", prefix)[0]
    hdr_bytes = fetch_range(url, 8, 8 + hdr_len - 1, hf_token=hf_token)
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    hdr.pop("__metadata__", None)
    return 8 + hdr_len, hdr, hashlib.sha256(hdr_bytes).hexdigest()


def fetch_tensor(url: str, base_off: int, hdr: dict[str, Any], key: str, hf_token: str | None = None) -> torch.Tensor:
    meta = hdr[key]
    s, e = meta["data_offsets"]
    raw = fetch_range(url, base_off + s, base_off + e - 1, hf_token=hf_token)
    dt_str = meta["dtype"]
    shape = tuple(meta["shape"])
    buf = bytearray(raw)
    if dt_str == "BF16":
        return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shape).float()
    if dt_str == "F32":
        return torch.frombuffer(buf, dtype=torch.float32).reshape(shape).clone()
    if dt_str == "F16":
        return torch.frombuffer(buf, dtype=torch.float16).reshape(shape).float()
    raise ValueError(f"Unsupported dtype {dt_str} for {key}")


def eff_rank_from_sv(sv: torch.Tensor) -> float:
    e = sv.double().pow(2)
    total = e.sum().item()
    if total <= 0.0:
        return 0.0
    p = e / total
    p = p[p > 1e-18]
    return float(math.exp(-(p * torch.log(p)).sum().item()))


def analyze_decoders(dec: torch.Tensor) -> dict[str, float]:
    H, M, _ = dec.shape
    norms = torch.linalg.vector_norm(dec, dim=-1)
    unit = dec / norms.clamp(min=1e-12).unsqueeze(-1)
    gram = torch.bmm(unit, unit.transpose(1, 2))
    eye = torch.eye(M, dtype=torch.bool).unsqueeze(0)
    min_cos = gram.masked_fill(eye, 2.0).min(dim=-1).values
    max_pos_cos = gram.masked_fill(eye, -2.0).max(dim=-1).values
    svs = torch.linalg.svdvals(dec)
    eranks = [eff_rank_from_sv(svs[h]) for h in range(H)]
    e2 = norms.pow(2)
    top10_share = torch.topk(e2, 10, dim=-1).values.sum(dim=-1) / e2.sum(dim=-1).clamp(min=1e-12)
    cv = norms.std(dim=-1) / norms.mean(dim=-1).clamp(min=1e-12)
    return {
        "antipodal_min_cos_mean": float(min_cos.mean().item()),
        "antipodal_min_cos_median": float(min_cos.median().item()),
        "antipodal_frac_lt_neg09": float((min_cos < -0.9).float().mean().item()),
        "antipodal_frac_lt_neg05": float((min_cos < -0.5).float().mean().item()),
        "max_pos_cos_mean": float(max_pos_cos.mean().item()),
        "max_pos_cos_p95": float(torch.quantile(max_pos_cos.reshape(-1), 0.95).item()),
        "max_pos_cos_frac_gt_05": float((max_pos_cos > 0.5).float().mean().item()),
        "dec_eff_rank_mean": float(sum(eranks) / len(eranks)),
        "dec_eff_rank_min": float(min(eranks)),
        "dec_norm_mean": float(norms.mean().item()),
        "dec_norm_cv": float(cv.mean().item()),
        "dec_top10_energy_share": float(top10_share.mean().item()),
    }


def analyze_subspace_alignment(
    w_stock: torch.Tensor,
    w_gf: torch.Tensor,
    q_depth: torch.Tensor,
    q_xloop: torch.Tensor,
    q_all104: torch.Tensor,
) -> dict[str, float]:
    H = w_stock.shape[0]
    grassmann_cov, min_pcos, stock_eranks, gf_eranks, orth_leak_fracs = [], [], [], [], []
    for h in range(H):
        ws, wg = w_stock[h], w_gf[h]
        qs, _ = torch.linalg.qr(ws.T, mode="reduced")
        qg, _ = torch.linalg.qr(wg.T, mode="reduced")
        s_ang = torch.linalg.svdvals(qg.T @ qs)
        grassmann_cov.append(float(s_ang.pow(2).mean().item()))
        min_pcos.append(float(s_ang.min().item()))
        tot_e = wg.pow(2).sum().item()
        in_e = (wg @ qs).pow(2).sum().item()
        orth_leak_fracs.append(float(max(0.0, 1.0 - in_e / max(tot_e, 1e-12))))
        stock_eranks.append(eff_rank_from_sv(torch.linalg.svdvals(ws)))
        gf_eranks.append(eff_rank_from_sv(torch.linalg.svdvals(wg)))

    ws_flat = w_stock.reshape(-1, D_MODEL)
    wg_flat = w_gf.reshape(-1, D_MODEL)
    ws_e = ws_flat.pow(2).sum().item()
    wg_e = wg_flat.pow(2).sum().item()
    d2027_stock = float(ws_flat[:, OUTLIER_COORD].pow(2).sum().item() / max(ws_e, 1e-12))
    d2027_gf = float(wg_flat[:, OUTLIER_COORD].pow(2).sum().item() / max(wg_e, 1e-12))
    wg_row_e = wg_flat.pow(2).sum(dim=-1).clamp(min=1e-12)
    ws_row_e = ws_flat.pow(2).sum(dim=-1).clamp(min=1e-12)

    def sub_frac(mat: torch.Tensor, q_basis: torch.Tensor, tot: float) -> float:
        return float((mat @ q_basis).pow(2).sum().item() / max(tot, 1e-12))

    return {
        "grassmann_stock_coverage_mean": float(sum(grassmann_cov) / H),
        "grassmann_stock_coverage_min": float(min(grassmann_cov)),
        "min_principal_angle_cos_mean": float(sum(min_pcos) / H),
        "gf_orth_leak_outside_stock_mean": float(sum(orth_leak_fracs) / H),
        "gf_orth_leak_outside_stock_max": float(max(orth_leak_fracs)),
        "stock_enc_eff_rank_mean": float(sum(stock_eranks) / H),
        "gf_enc_eff_rank_mean": float(sum(gf_eranks) / H),
        "d2027_energy_frac_stock": d2027_stock,
        "d2027_energy_frac_gf": d2027_gf,
        "d2027_ratio_gf_over_stock": float(d2027_gf / max(d2027_stock, 1e-12)),
        "d2027_max_row_share_stock": float((ws_flat[:, OUTLIER_COORD].pow(2) / ws_row_e).max().item()),
        "d2027_max_neuron_share_gf": float((wg_flat[:, OUTLIER_COORD].pow(2) / wg_row_e).max().item()),
        "reader_depth_energy_frac_stock": sub_frac(ws_flat, q_depth, ws_e),
        "reader_depth_energy_frac_gf": sub_frac(wg_flat, q_depth, wg_e),
        "reader_xloop_energy_frac_stock": sub_frac(ws_flat, q_xloop, ws_e),
        "reader_xloop_energy_frac_gf": sub_frac(wg_flat, q_xloop, wg_e),
        "reader_all104_energy_frac_stock": sub_frac(ws_flat, q_all104, ws_e),
        "reader_all104_energy_frac_gf": sub_frac(wg_flat, q_all104, wg_e),
    }


def analyze_bilinear_qk(dec_q: torch.Tensor, dec_k: torch.Tensor, q_scale: torch.Tensor) -> dict[str, float]:
    eranks, top10_shares, top100_shares, pos_fracs, spikiness = [], [], [], [], []
    for h in range(N_QH):
        g = h // 3
        B = (dec_q[h] * q_scale[h].unsqueeze(0)) @ dec_k[g].T
        eranks.append(eff_rank_from_sv(torch.linalg.svdvals(B)))
        B2 = B.pow(2).reshape(-1)
        tot = B2.sum().item()
        top10_shares.append(float(torch.topk(B2, 10).values.sum().item() / max(tot, 1e-12)))
        top100_shares.append(float(torch.topk(B2, 100).values.sum().item() / max(tot, 1e-12)))
        pos_fracs.append(float(B.clamp(min=0.0).pow(2).sum().item() / max(tot, 1e-12)))
        rms = math.sqrt(tot / B2.numel())
        spikiness.append(float(B.abs().max().item() / max(rms, 1e-12)))
    return {
        "bilinear_qk_eff_rank_mean": float(sum(eranks) / N_QH),
        "bilinear_top10_pair_energy_share": float(sum(top10_shares) / N_QH),
        "bilinear_top100_pair_energy_share": float(sum(top100_shares) / N_QH),
        "bilinear_pos_energy_frac": float(sum(pos_fracs) / N_QH),
        "bilinear_max_over_rms": float(sum(spikiness) / N_QH),
    }


def bias_stats(b: torch.Tensor) -> dict[str, float]:
    bf = b.float().reshape(-1)
    return {
        "mean": float(bf.mean().item()),
        "median": float(bf.median().item()),
        "std": float(bf.std().item()),
        "p05": float(torch.quantile(bf, 0.05).item()),
        "p95": float(torch.quantile(bf, 0.95).item()),
        "frac_neg": float((bf < 0.0).float().mean().item()),
        "frac_pos": float((bf > 0.0).float().mean().item()),
    }


def region_name(li: int) -> str:
    if li < 6:
        return "prelude_B1_L0_L5"
    if li < 12:
        return "loop_core_B2_L6_L11"
    if li < 18:
        return "loop_core_B3_L12_L17"
    return "coda_B4_L18_L23"


def run_audit(out_path: Path, token_file: str | None = None) -> dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    assert not torch.cuda.is_initialized(), "Must remain strictly CPU-only (0 MiB GPU VRAM)"
    hf_token = _load_hf_token(token_file)

    stock_base, stock_hdr, stock_hdr_sha = fetch_header(STOCK_URL, hf_token)
    qk_base, qk_hdr, qk_hdr_sha = fetch_header(QK_URL, hf_token)

    depth_vecs = [
        fetch_tensor(STOCK_URL, stock_base, stock_hdr, k, hf_token).reshape(-1, D_MODEL)
        for k in sorted(stock_hdr.keys()) if k.startswith("model.llm.attn_res.")
    ]
    depth_mat = torch.cat(depth_vecs, dim=0)
    xloop_mat = torch.cat([
        fetch_tensor(STOCK_URL, stock_base, stock_hdr, k, hf_token).reshape(-1, D_MODEL)
        for k in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries")
    ], dim=0)
    all104_mat = torch.cat([depth_mat, xloop_mat], dim=0)
    q_depth, _ = torch.linalg.qr(depth_mat.T, mode="reduced")
    q_xloop, _ = torch.linalg.qr(xloop_mat.T, mode="reduced")
    q_all104, _ = torch.linalg.qr(all104_mat.T, mode="reduced")

    layers_out = []
    bytes_streamed = 0
    for li in range(24):
        s_keys = [
            f"model.llm.layers.{li}.attn.wq_du.weight",
            f"model.llm.layers.{li}.attn.wk_dv.weight",
            f"model.llm.layers.{li}.attn.q_l2_clip.scale",
        ]
        q_keys = [
            f"layers.{li}.wq", f"layers.{li}.bq", f"layers.{li}.dec_q",
            f"layers.{li}.wk", f"layers.{li}.bk", f"layers.{li}.dec_k",
        ]
        for k in s_keys:
            a, b = stock_hdr[k]["data_offsets"]
            bytes_streamed += (b - a)
        for k in q_keys:
            a, b = qk_hdr[k]["data_offsets"]
            bytes_streamed += (b - a)

        wq_stock = fetch_tensor(STOCK_URL, stock_base, stock_hdr, s_keys[0], hf_token).reshape(N_QH, HEAD_DIM, D_MODEL)
        wk_stock = fetch_tensor(STOCK_URL, stock_base, stock_hdr, s_keys[1], hf_token).reshape(N_KVH, HEAD_DIM, D_MODEL)
        q_scale = fetch_tensor(STOCK_URL, stock_base, stock_hdr, s_keys[2], hf_token)
        wq_gf = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[0], hf_token).reshape(N_QH, M_NEURONS, D_MODEL)
        bq_gf = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[1], hf_token)
        dec_q = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[2], hf_token)
        wk_gf = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[3], hf_token).reshape(N_KVH, M_NEURONS, D_MODEL)
        bk_gf = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[4], hf_token)
        dec_k = fetch_tensor(QK_URL, qk_base, qk_hdr, q_keys[5], hf_token)

        layers_out.append({
            "layer_idx": li,
            "region": region_name(li),
            "is_global": li in GLOBAL_LAYERS,
            "is_looped": 6 <= li < 18,
            "bias_q": bias_stats(bq_gf),
            "bias_k": bias_stats(bk_gf),
            "dec_q": analyze_decoders(dec_q),
            "dec_k": analyze_decoders(dec_k),
            "subspace_q": analyze_subspace_alignment(wq_stock, wq_gf, q_depth, q_xloop, q_all104),
            "subspace_k": analyze_subspace_alignment(wk_stock, wk_gf, q_depth, q_xloop, q_all104),
            "bilinear_qk": analyze_bilinear_qk(dec_q, dec_k, q_scale),
        })

    def agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        def avg(p0: str, p1: str) -> float:
            return float(sum(x[p0][p1] for x in subset) / len(subset))
        return {
            "n_layers": len(subset),
            "bias_q_mean": avg("bias_q", "mean"),
            "bias_q_frac_neg": avg("bias_q", "frac_neg"),
            "bias_k_mean": avg("bias_k", "mean"),
            "bias_k_frac_neg": avg("bias_k", "frac_neg"),
            "dec_q_antipodal_min_cos": avg("dec_q", "antipodal_min_cos_mean"),
            "dec_q_antipodal_frac_lt_neg09": avg("dec_q", "antipodal_frac_lt_neg09"),
            "dec_q_max_pos_cos": avg("dec_q", "max_pos_cos_mean"),
            "dec_q_eff_rank": avg("dec_q", "dec_eff_rank_mean"),
            "dec_k_antipodal_min_cos": avg("dec_k", "antipodal_min_cos_mean"),
            "dec_k_antipodal_frac_lt_neg09": avg("dec_k", "antipodal_frac_lt_neg09"),
            "dec_k_max_pos_cos": avg("dec_k", "max_pos_cos_mean"),
            "dec_k_eff_rank": avg("dec_k", "dec_eff_rank_mean"),
            "subspace_q_grassmann_cov": avg("subspace_q", "grassmann_stock_coverage_mean"),
            "subspace_q_orth_leak": avg("subspace_q", "gf_orth_leak_outside_stock_mean"),
            "subspace_q_stock_erank": avg("subspace_q", "stock_enc_eff_rank_mean"),
            "subspace_q_gf_erank": avg("subspace_q", "gf_enc_eff_rank_mean"),
            "subspace_k_grassmann_cov": avg("subspace_k", "grassmann_stock_coverage_mean"),
            "subspace_k_orth_leak": avg("subspace_k", "gf_orth_leak_outside_stock_mean"),
            "subspace_k_stock_erank": avg("subspace_k", "stock_enc_eff_rank_mean"),
            "subspace_k_gf_erank": avg("subspace_k", "gf_enc_eff_rank_mean"),
            "bilinear_qk_eff_rank": avg("bilinear_qk", "bilinear_qk_eff_rank_mean"),
            "bilinear_top10_energy_share": avg("bilinear_qk", "bilinear_top10_pair_energy_share"),
            "bilinear_pos_energy_frac": avg("bilinear_qk", "bilinear_pos_energy_frac"),
            "d2027_energy_stock_q": avg("subspace_q", "d2027_energy_frac_stock"),
            "d2027_energy_gf_q": avg("subspace_q", "d2027_energy_frac_gf"),
            "d2027_energy_stock_k": avg("subspace_k", "d2027_energy_frac_stock"),
            "d2027_energy_gf_k": avg("subspace_k", "d2027_energy_frac_gf"),
            "reader104_energy_stock_q": avg("subspace_q", "reader_all104_energy_frac_stock"),
            "reader104_energy_gf_q": avg("subspace_q", "reader_all104_energy_frac_gf"),
            "reader104_energy_stock_k": avg("subspace_k", "reader_all104_energy_frac_stock"),
            "reader104_energy_gf_k": avg("subspace_k", "reader_all104_energy_frac_gf"),
            "xloop48_energy_stock_q": avg("subspace_q", "reader_xloop_energy_frac_stock"),
            "xloop48_energy_gf_q": avg("subspace_q", "reader_xloop_energy_frac_gf"),
            "xloop48_energy_stock_k": avg("subspace_k", "reader_xloop_energy_frac_stock"),
            "xloop48_energy_gf_k": avg("subspace_k", "reader_xloop_energy_frac_gf"),
        }

    result = {
        "schema_version": "bpd-goodfire-inky-01-weight-audit/v1",
        "evidence_class": "exact_static_weight_telemetry_official_26b",
        "pins": {
            "stock_repo": STOCK_REPO,
            "stock_rev": STOCK_REV,
            "stock_header_sha256": stock_hdr_sha,
            "qk_repo": QK_REPO,
            "qk_rev": QK_REV,
            "qk_header_sha256": qk_hdr_sha,
        },
        "runtime": {
            "wall_sec": round(time.time() - t0, 2),
            "bytes_streamed": bytes_streamed,
            "gib_streamed": round(bytes_streamed / (1024**3), 3),
            "persisted_weight_bytes_on_disk": 0,
            "gpu_cuda_initialized": bool(torch.cuda.is_initialized()),
        },
        "lsa_readers_baseline": {
            "n_depth_readers": int(depth_mat.shape[0]),
            "n_xloop_readers": int(xloop_mat.shape[0]),
            "n_all_readers": int(all104_mat.shape[0]),
            "isotropic_single_coord_baseline": 1.0 / D_MODEL,
            "isotropic_reader104_baseline": float(q_all104.shape[1] / D_MODEL),
            "isotropic_xloop48_baseline": float(q_xloop.shape[1] / D_MODEL),
            "depth_readers_d2027_energy_frac": float(depth_mat[:, OUTLIER_COORD].pow(2).sum().item() / depth_mat.pow(2).sum().item()),
            "xloop_readers_d2027_energy_frac": float(xloop_mat[:, OUTLIER_COORD].pow(2).sum().item() / xloop_mat.pow(2).sum().item()),
        },
        "summary_all_24_layers": agg(layers_out),
        "summary_by_region": {
            "prelude_B1_L0_L5": agg([x for x in layers_out if x["region"] == "prelude_B1_L0_L5"]),
            "loop_core_B2_L6_L11": agg([x for x in layers_out if x["region"] == "loop_core_B2_L6_L11"]),
            "loop_core_B3_L12_L17": agg([x for x in layers_out if x["region"] == "loop_core_B3_L12_L17"]),
            "coda_B4_L18_L23": agg([x for x in layers_out if x["region"] == "coda_B4_L18_L23"]),
            "swa_20_layers": agg([x for x in layers_out if not x["is_global"]]),
            "global_4_layers": agg([x for x in layers_out if x["is_global"]]),
        },
        "per_layer": layers_out,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "real_26b_weight_audit.json"))
    ap.add_argument("--token-file", default=None)
    args = ap.parse_args()
    run_audit(Path(args.out), token_file=args.token_file)
