#!/usr/bin/env python3
"""BAE-02 Streamed Frozen Activation Fixture Extractor & Tiny Stock-Qwen Pilot.

Strictly read-only (`base_weight_updates = 0`, pre/post safetensor SHA-256 verified):
  - `--stock-pilot`: Runs a tiny <= 4-quad (16-play) read-only extraction pilot on
    verified Stock Qwen3.5-0.8B (`04b1c301...`) if spare resources fit (never touches
    Q1/Q2, never launches the full tournament).
  - `--live-full`: Refuses (exit code 2) unless ALL THREE pinned checkpoints pass exact
    SHA-256 verification AND an operator-authorized `--lease-approved <LEASE_ID>` is supplied.

Streams compact `.npz` activation fixture shards + SHA-256 `fixture_manifest.json`
to the configured external staging directory (e.g. `E:` volume with >490 GB free).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

from checkpoint_gate import (  # noqa: E402
    PINNED_CHECKPOINTS,
    build_qwen35_24l_schedule,
    require_exclusive_gpu_lease,
    sha256_file,
    verify_checkpoint_file,
)


def write_streamed_shard(
    shard_dir: Path,
    shard_idx: int,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Write one compressed streamed activation fixture shard with SHA-256 digest."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(shard_path, **arrays)
    return {
        "filename": shard_path.name,
        "bytes": int(shard_path.stat().st_size),
        "sha256": sha256_file(shard_path),
        "shapes": {k: list(v.shape) for k, v in arrays.items()},
        "dtypes": {k: str(v.dtype) for k, v in arrays.items()},
    }


def verify_and_load_fixture_dir(fixture_dir: Path) -> dict[str, np.ndarray]:
    """Tamper-evident loader for streamed activation fixture shards."""
    manifest_path = fixture_dir / "fixture_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing fixture_manifest.json in {fixture_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks: dict[str, list[np.ndarray]] = {}
    for entry in manifest["shards"]:
        sp = fixture_dir / entry["filename"]
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard: {entry['filename']}")
        actual_sha = sha256_file(sp)
        if actual_sha != entry["sha256"]:
            raise ValueError(f"Fixture shard SHA-256 mismatch for {entry['filename']}: {actual_sha} != {entry['sha256']}")
        with np.load(sp, allow_pickle=False) as z:
            for k in z.files:
                chunks.setdefault(k, []).append(z[k])
    return {k: np.concatenate(vs, axis=0) for k, vs in chunks.items()}


def _load_text_only_qwen35(model_dir: Path, weights_path: Path, dtype_str: str, device: str) -> tuple[Any, Any]:
    """Load Qwen3.5-0.8B text-only CausalLM read-only from safetensors (zero vision RAM)."""
    import torch
    from safetensors.torch import load_file as st_load
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    # Avoid multimodal wrapper keys & keep weights strictly tied.
    tcfg = Qwen3_5TextConfig(**tcfg_raw)
    tcfg.tie_word_embeddings = True
    torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

    model = Qwen3_5ForCausalLM(tcfg)
    raw_sd = st_load(str(weights_path), device="cpu")
    # Remap Qwen3_5ForConditionalGeneration multimodal prefix if present (stock checkpoint).
    remapped: dict[str, Any] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        if k.startswith("model.language_model."):
            new_k = "model." + k[len("model.language_model."):]
        else:
            new_k = k
        remapped[new_k] = v
    del raw_sd

    # Ensure tied lm_head shares exact embed_tokens weight tensor.
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    del remapped
    if "lm_head.weight" in missing and "model.embed_tokens.weight" in model.state_dict():
        model.tie_weights()
        missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"State-dict mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")

    # Keep norm weights & rotary inv_freq numerically clean; cast backbone to target dtype.
    model = model.to(dtype=torch_dtype)
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor):
            mod.inv_freq = mod.inv_freq.float()
    model = model.to(device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Re-verify tying after dtype/device transfer.
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "lm_head/embed untied!"

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return model, tok


def _extract_adjacent_layer_trajectories_stock(
    model: Any,
    tok: Any,
    prompts: list[str],
    probe_layers: tuple[int, ...],
    *,
    device: str,
    shard_dir: Path,
    shard_size: int = 8,
    collect_vjp: bool = True,
) -> dict[str, Any]:
    """Read-only extraction of adjacent-layer hidden states, logits & optional VJP costates."""
    import torch

    id_active = tok.encode("ACTIVE", add_special_tokens=False)[0]
    id_void = tok.encode("VOID", add_special_tokens=False)[0]
    id_unk = tok.encode("UNKNOWN", add_special_tokens=False)[0]

    # Single-token read-only linear readout difference vector w_q = E[ACTIVE] - E[VOID].
    shards_meta: list[dict[str, Any]] = []
    buf_H: list[np.ndarray] = []
    buf_logits: list[np.ndarray] = []
    buf_vjp: list[np.ndarray] = []
    buf_pert_dy: list[np.ndarray] = []
    buf_pert_dh: list[np.ndarray] = []

    lat_ms: list[float] = []
    vjp_ok_count = 0
    finite_ok = True
    shard_idx = 0

    for i, prompt in enumerate(prompts):
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        t0 = time.perf_counter()

        captured: dict[int, Any] = {}
        handles = []

        def make_hook(li: int) -> Any:
            def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                h_t = out[0] if isinstance(out, tuple) else out
                captured[li] = h_t
                return out
            return _hook

        for li in probe_layers:
            handles.append(model.model.layers[li].register_forward_hook(make_hook(li)))

        try:
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=False)
                last_logits = out.logits[0, -1, [id_active, id_void, id_unk]].float().cpu().numpy()
                hs = [captured[li][0, -1, :].float().cpu().numpy() for li in probe_layers]
                H_row = np.stack(hs, axis=0).astype(np.float32)
        finally:
            for h in handles:
                h.remove()
            captured.clear()

        if not (np.all(np.isfinite(H_row)) and np.all(np.isfinite(last_logits))):
            finite_ok = False

        # Tiny read-only VJP costate probe on last-token hidden states w.r.t. logit[ACTIVE]-logit[VOID].
        lam_row = np.zeros_like(H_row, dtype=np.float32)
        if collect_vjp:
            vjp_caps: dict[int, Any] = {}
            vh = []
            def make_vhook(li: int) -> Any:
                def _vhook(_mod: Any, _inp: Any, out: Any) -> Any:
                    h_t = out[0] if isinstance(out, tuple) else out
                    if h_t.requires_grad:
                        h_t.retain_grad()
                    vjp_caps[li] = h_t
                    return out
                return _vhook
            for li in probe_layers:
                vh.append(model.model.layers[li].register_forward_hook(make_vhook(li)))
            try:
                with torch.enable_grad():
                    emb = model.model.embed_tokens(input_ids).detach().requires_grad_(True)
                    out_g = model(inputs_embeds=emb, use_cache=False)
                    score = out_g.logits[0, -1, id_active].float() - out_g.logits[0, -1, id_void].float()
                    grads = torch.autograd.grad(
                        score,
                        [vjp_caps[li] for li in probe_layers],
                        retain_graph=False,
                        allow_unused=True,
                    )
                    for j, g in enumerate(grads):
                        if g is not None:
                            lam_row[j] = g[0, -1, :].detach().float().cpu().numpy()
                    if np.any(np.abs(lam_row) > 0):
                        vjp_ok_count += 1
            finally:
                for h in vh:
                    h.remove()
                vjp_caps.clear()

        # Benign small read-only residual perturbation at layer probe_layers[1] for F_Delta parity check.
        dy_val = np.array([0.0], dtype=np.float32)
        dh_vec = np.zeros(H_row.shape[1], dtype=np.float32)
        rng = np.random.default_rng(7700 + i)
        d_raw = rng.normal(0.0, 1.0, size=H_row.shape[1]).astype(np.float32)
        d_raw *= float(0.02 * (np.linalg.norm(H_row[1]) + 1e-6) / (np.linalg.norm(d_raw) + 1e-8))
        dh_vec = d_raw
        d_tensor = torch.tensor(d_raw, dtype=model.lm_head.weight.dtype, device=device)

        def _pert_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                h_t = out[0].clone()
                h_t[0, -1, :] = h_t[0, -1, :] + d_tensor
                return (h_t,) + out[1:]
            h_t = out.clone()
            h_t[0, -1, :] = h_t[0, -1, :] + d_tensor
            return h_t

        ph = model.model.layers[probe_layers[1]].register_forward_hook(_pert_hook)
        try:
            with torch.no_grad():
                out_p = model(input_ids=input_ids, use_cache=False)
                lp = out_p.logits[0, -1, [id_active, id_void, id_unk]].float().cpu().numpy()
                dy_val[0] = float((lp[0] - lp[1]) - (last_logits[0] - last_logits[1]))
        finally:
            ph.remove()

        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        buf_H.append(H_row)
        buf_logits.append(last_logits.astype(np.float32))
        buf_vjp.append(lam_row)
        buf_pert_dy.append(dy_val)
        buf_pert_dh.append(dh_vec)

        if len(buf_H) >= shard_size or i == len(prompts) - 1:
            meta = write_streamed_shard(
                shard_dir,
                shard_idx,
                {
                    "H": np.stack(buf_H, axis=0),
                    "logits_active_void_unk": np.stack(buf_logits, axis=0),
                    "vjp_costates": np.stack(buf_vjp, axis=0),
                    "pert_dy_active_minus_void": np.stack(buf_pert_dy, axis=0),
                    "pert_dh_probe1": np.stack(buf_pert_dh, axis=0),
                },
            )
            shards_meta.append(meta)
            shard_idx += 1
            buf_H.clear(); buf_logits.clear(); buf_vjp.clear(); buf_pert_dy.clear(); buf_pert_dh.clear()

    return {
        "n_plays": len(prompts),
        "probe_layers": list(probe_layers),
        "all_finite": finite_ok,
        "vjp_nonzero_count": vjp_ok_count,
        "mean_wall_ms_per_play": round(float(np.mean(lat_ms)), 3),
        "total_wall_s": round(float(np.sum(lat_ms) / 1000.0), 3),
        "answer_token_ids": {"ACTIVE": int(id_active), "VOID": int(id_void), "UNKNOWN": int(id_unk)},
        "shards": shards_meta,
    }


def run_stock_pilot(
    model_dir: Path,
    weights_path: Path,
    cohort_path: Path,
    staging_fixture_dir: Path,
    receipt_out: Path,
    *,
    max_quads: int = 2,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Run a tiny read-only Stock Qwen3.5-0.8B extraction pilot if spare resources fit."""
    import torch

    ver_before = verify_checkpoint_file("stock_qwen08b", weights_path, config_path=model_dir / "config.json")
    if not ver_before["verified"]:
        raise RuntimeError(f"Stock Qwen3.5-0.8B hash gate FAILED: {ver_before}")

    device = "cpu"
    free_mib = None
    total_mib = None
    if prefer_cuda and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_mib = round(free_b / 1048576.0, 1)
        total_mib = round(total_b / 1048576.0, 1)
        if free_b >= int(2500 * 1048576):
            device = "cuda"
        else:
            device = "cpu"

    dtype_str = "bfloat16" if device == "cuda" else "float32"
    model, tok = _load_text_only_qwen35(model_dir, weights_path, dtype_str, device)
    peak_vram_mib = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    quads = cohort["quads"][:max_quads]
    prompts: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    for q in quads:
        for pk, pv in q["plays"].items():
            prompts.append(pv["prompt"])
            meta_rows.append({
                "quad_id": q["quad_id"],
                "play_key": pk,
                "regime": q["regime"],
                "gt_status": pv["gt_status"],
                "observable_support": pv["observable_support"],
            })

    probe_layers = PINNED_CHECKPOINTS["stock_qwen08b"].primary_probe_physical_layers
    ext = _extract_adjacent_layer_trajectories_stock(
        model,
        tok,
        prompts,
        probe_layers,
        device=device,
        shard_dir=staging_fixture_dir,
        shard_size=8,
        collect_vjp=True,
    )
    if device == "cuda":
        peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 2)

    # Confirm zero parameter updates and bit-identical checkpoint SHA-256 post-extraction.
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    ver_after = verify_checkpoint_file("stock_qwen08b", weights_path, config_path=model_dir / "config.json")
    assert ver_after["actual_sha256"] == ver_before["actual_sha256"], "Base model weights mutated!"

    # Write tamper-evident fixture manifest to staging dir.
    fixture_manifest = {
        "schema_version": "bae02.streamed_fixture_manifest.v1",
        "arm_key": "stock_qwen08b",
        "split": cohort["split"],
        "mode": "TINY_STOCK_EXTRACTION_PILOT_ONLY",
        "probe_mode": PINNED_CHECKPOINTS["stock_qwen08b"].primary_probe_mode,
        "probe_layers": list(probe_layers),
        "weights_sha256_before": ver_before["actual_sha256"],
        "weights_sha256_after": ver_after["actual_sha256"],
        "base_weight_updates": 0,
        "play_meta": meta_rows,
        "shards": ext["shards"],
    }
    staging_fixture_dir.mkdir(parents=True, exist_ok=True)
    (staging_fixture_dir / "fixture_manifest.json").write_text(
        json.dumps(fixture_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # Verify round-trip tamper check + summary stats (no raw tensors committed to git).
    loaded = verify_and_load_fixture_dir(staging_fixture_dir)
    H = loaded["H"]
    lam = loaded["vjp_costates"]
    dy = loaded["pert_dy_active_minus_void"][:, 0]
    dh = loaded["pert_dh_probe1"]
    lin_pred = np.array([float(np.dot(lam[i, 1], dh[i])) for i in range(len(H))], dtype=np.float64)
    denom = float(np.linalg.norm(dy) * np.linalg.norm(lin_pred))
    vjp_pert_cos = float(np.dot(dy, lin_pred) / denom) if denom > 1e-12 else 0.0

    # Sanitized repo receipt (zero local absolute paths!).
    receipt = {
        "schema_version": "bae02.stock_qwen_pilot_receipt.v1",
        "executed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_key": "stock_qwen08b",
        "scope_note": "Tiny read-only extraction pilot ONLY; NOT the full 3-architecture tournament.",
        "device": device,
        "dtype": dtype_str,
        "gpu_free_mib_before": free_mib,
        "gpu_total_mib": total_mib,
        "peak_vram_allocated_mib": peak_vram_mib,
        "weights_sha256_before": ver_before["actual_sha256"],
        "weights_sha256_after": ver_after["actual_sha256"],
        "base_weight_updates": 0,
        "schedule_fingerprint": build_qwen35_24l_schedule("Q0")["fingerprint"],
        "n_quads": len(quads),
        "n_plays": ext["n_plays"],
        "probe_layers_adjacent": list(probe_layers),
        "H_shape": list(H.shape),
        "all_finite": ext["all_finite"],
        "vjp_nonzero_plays": ext["vjp_nonzero_count"],
        "vjp_vs_perturbation_cosine": round(vjp_pert_cos, 5),
        "mean_wall_ms_per_play": ext["mean_wall_ms_per_play"],
        "total_wall_s": ext["total_wall_s"],
        "num_shards": len(ext["shards"]),
        "shard_sha256s": [s["sha256"] for s in ext["shards"]],
        "mean_hidden_norm_by_probe": [round(float(np.mean(np.linalg.norm(H[:, j, :], axis=1))), 4) for j in range(H.shape[1])],
        "mean_vjp_norm_by_probe": [round(float(np.mean(np.linalg.norm(lam[:, j, :], axis=1))), 4) for j in range(lam.shape[1])],
        "full_tournament_executed": False,
    }
    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="BAE-02 streamed frozen activation fixture extractor.")
    ap.add_argument("--stock-pilot", action="store_true")
    ap.add_argument("--live-full", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--weights-path", type=Path, default=None)
    ap.add_argument("--q1-dir", type=Path, default=None)
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--cohort-json", type=Path, default=BAE02_DIR / "receipts" / "splits" / "bae02_obs_train.json")
    ap.add_argument("--staging-dir", type=Path, required=False, default=Path("staging/fixtures/stock_pilot"))
    ap.add_argument("--receipt-out", type=Path, default=BAE02_DIR / "receipts" / "stock_pilot" / "stock_qwen_pilot_receipt.json")
    ap.add_argument("--max-quads", type=int, default=2)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--lease-approved", type=str, default=None)
    args = ap.parse_args()

    if args.live_full:
        lease = require_exclusive_gpu_lease(args.lease_approved)
        if not lease["authorized"]:
            print(json.dumps({"gate": "BLOCKED", "reason": lease["status"]}, indent=2))
            return 2
        # Verify all three checkpoints strictly before doing any GPU work.
        if not (args.weights_path and args.q1_dir and args.q2_dir):
            print(json.dumps({"gate": "BLOCKED", "reason": "MISSING_CHECKPOINT_PATHS_FOR_LIVE_FULL"}, indent=2))
            return 2
        for k, wp, mp, cp in (
            ("stock_qwen08b", args.weights_path, None, args.model_dir / "config.json" if args.model_dir else None),
            ("30m_q1_ord", args.q1_dir / "model.safetensors", args.q1_dir / "checkpoint_manifest.json", args.q1_dir / "config.json"),
            ("30m_q2_ord", args.q2_dir / "model.safetensors", args.q2_dir / "checkpoint_manifest.json", args.q2_dir / "config.json"),
        ):
            r = verify_checkpoint_file(k, wp, manifest_path=mp, config_path=cp)
            if not r["verified"]:
                print(json.dumps({"gate": "BLOCKED", "arm": k, "verification": r}, indent=2))
                return 2
        print(json.dumps({"gate": "READY_FOR_FULL_EXTRACTION", "lease": lease}, indent=2))
        return 0

    if args.stock_pilot:
        if args.model_dir is None or args.weights_path is None:
            print(json.dumps({"gate": "BLOCKED", "reason": "SUPPLY_MODEL_DIR_AND_WEIGHTS_PATH"}, indent=2))
            return 2
        rec = run_stock_pilot(
            args.model_dir,
            args.weights_path,
            args.cohort_json,
            args.staging_dir,
            args.receipt_out,
            max_quads=args.max_quads,
            prefer_cuda=not args.cpu_only,
        )
        print(json.dumps(rec, indent=2, sort_keys=True))
        return 0

    ap.error("Specify --stock-pilot or --live-full")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
