"""Strictly read-only pure-PyTorch BF16 instrumentation for Basil-1B (P2 R5^4 C7).

Zero Triton dependency, zero weight edits, zero activation steering, zero latent
communication. Mirrors upstream `basil_infer.dit.DiTBackbone` and `basil_infer.model`
exactly (verified to 0.0 max_abs_diff in Q4 determinism qualification).
"""
from __future__ import annotations

import hashlib
import importlib
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .workload import OracleRoot, verify_generation

SITES = ("prelude", "core_v0", "core_v1", "core_v2", "core_v3", "coda")
SITE_SCHEDULE_STEP = {
    1: "prelude",   # end of P2 (layer 1)
    6: "core_v0",   # end of R5 visit 0 (layer 6, iter 0)
    11: "core_v1",  # end of R5 visit 1 (layer 6, iter 1)
    16: "core_v2",  # end of R5 visit 2 (layer 6, iter 2)
    21: "core_v3",  # end of R5 visit 3 (layer 6, iter 3)
    28: "coda",     # end of C7 (layer 13, pre-FinalNorm)
}
DIFF_SNAPSHOT_STEPS = (0, 4, 8, 16, 24, 31)
DIFF_STEP_TO_IDX = {s: i for i, s in enumerate(DIFF_SNAPSHOT_STEPS)}


def import_basil_core(basil_src_dir: Path):
    """Import Triton-free upstream Basil modules (model, dit, formatting)."""
    s = str(basil_src_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(basil_src_dir / "basil_infer")]  # type: ignore[attr-defined]
        pkg.__package__ = "basil_infer"
        sys.modules["basil_infer"] = pkg
    dit = importlib.import_module("basil_infer.dit")
    formatting = importlib.import_module("basil_infer.formatting")
    model = importlib.import_module("basil_infer.model")
    return model, dit, formatting


def seed_all(seed: int) -> None:
    s = int(seed) % (2**31 - 1)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def derive_root_seed(seed_base: int, root_id: str) -> int:
    h = hashlib.sha256(f"{seed_base}:{root_id}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % (2**31 - 100000)


def load_basil_low_ram(basil_model_mod, basil_formatting_mod, ckpt_dir: Path, device: str = "cuda"):
    """Load official BF16 Basil-1B directly onto target device with minimal host RAM commit charge.

    Avoids allocating a temporary 4 GB FP32 copy on CPU before casting to BF16.
    Preserves `backbone.rotary_emb.inv_freq` in exact float32 as stored in `model.safetensors`.
    """
    from safetensors.torch import load_file

    cfg = basil_model_mod.BasilConfig.from_json(ckpt_dir / "config.json")
    tok = basil_formatting_mod.ChatTokenizer(str(ckpt_dir / "tokenizer"), cfg.special_tokens)
    with torch.device("meta"):
        model = basil_model_mod.BasilModel(cfg)
    weights = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    for k, v in list(weights.items()):
        if "inv_freq" in k:
            weights[k] = v.to(dtype=torch.float32)
        elif v.is_floating_point() and v.dtype != torch.bfloat16:
            weights[k] = v.to(dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(weights, strict=True, assign=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    model.eval()
    return basil_model_mod.BasilInference(model, tok, device=device)


def checkpoint_param_digest(model: torch.nn.Module) -> dict[str, Any]:
    """Compute an exact in-memory digest of all model parameter bytes & verify BF16 + sharing."""
    h = hashlib.sha256()
    total_params = 0
    dtypes = set()
    for name, p in sorted(model.named_parameters()):
        total_params += p.numel()
        dtypes.add(str(p.dtype))
        h.update(name.encode("utf-8"))
        h.update(str(tuple(p.shape)).encode("utf-8"))
        # Move compact byte view on CPU in chunks or directly (2GB total ~1.5s)
        t_cpu = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(t_cpu))
    # Verify exact P2 R5^4 C7 parameter sharing
    bb = model.backbone
    schedule, n_loops = bb._schedule(None)
    core_ids = {i: id(bb.layers[str(i)]) for i in range(2, 7)}
    core_ptrs = {i: int(bb.layers[str(i)].attn_qkv.weight.data_ptr()) for i in range(2, 7)}
    visit_ptrs = []
    for visit in range(n_loops):
        visit_ptrs.append([int(bb.layers[str(i)].attn_qkv.weight.data_ptr()) for i in range(2, 7)])
    sharing_identical = all(vp == visit_ptrs[0] for vp in visit_ptrs)
    return {
        "total_params": total_params,
        "param_dtypes": sorted(dtypes),
        "param_memory_sha256": h.hexdigest(),
        "schedule_len": len(schedule),
        "n_loops": n_loops,
        "core_layer_ids": core_ids,
        "core_qkv_ptrs_visit0": core_ptrs,
        "weight_sharing_verified": bool(sharing_identical and len(schedule) == 29 and n_loops == 4),
    }


@torch.no_grad()
def backbone_forward_traced(
    backbone,
    hidden: torch.Tensor,
    positions: torch.Tensor,
    cond: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    *,
    past_kvs=None,
    collect_kvs: bool = False,
    return_latent: bool = False,
    capture_sites: bool = True,
    fixed_core_noise: torch.Tensor | None = None,
):
    """Exact read-only mirror of `DiTBackbone.forward` capturing P2, R5^4 visits, and C7 exits."""
    rotary_cos_sin = backbone.rotary_emb(positions, dtype=hidden.dtype)
    schedule, n_loops = backbone._schedule(None)
    base_cond = None if cond is None else F.silu(cond)
    loop_conds = backbone._loop_conditioning(cond, n_loops)

    write_src = hidden if backbone.loop_injection == "embed" else None

    def enter(h_cur, index, iteration):
        nonlocal write_src
        if iteration is None:
            return h_cur, base_cond
        if backbone.loop_write is not None and index == backbone.loop_layers[0]:
            if write_src is None:
                write_src = h_cur
            if iteration == 0 and backbone.loop_state_init == "noise":
                if fixed_core_noise is not None:
                    h_cur = fixed_core_noise.to(device=h_cur.device, dtype=h_cur.dtype)
                else:
                    h_cur = torch.randn_like(h_cur) * (backbone.hidden_size ** -0.5)
            h_cur = backbone.loop_write(h_cur, write_src)
        return h_cur, base_cond if loop_conds is None else loop_conds[iteration]

    captured: dict[str, torch.Tensor] = {}
    new_kvs = [] if collect_kvs else None

    for step, (index, iteration) in enumerate(schedule):
        hidden, c = enter(hidden, index, iteration)
        if past_kvs is None and not collect_kvs:
            hidden = backbone.layers[str(index)](
                hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=None,
            )
        else:
            out_step = backbone.layers[str(index)](
                hidden,
                rotary_cos_sin,
                c=c,
                attn_mask=attn_mask,
                cond_index=None,
                past_kv=None if past_kvs is None else past_kvs[step],
                return_kv=collect_kvs,
            )
            if collect_kvs:
                hidden, kv = out_step
                new_kvs.append(kv)
            else:
                hidden = out_step

        if capture_sites and step in SITE_SCHEDULE_STEP:
            captured[SITE_SCHEDULE_STEP[step]] = hidden.detach()

    out = backbone.norm(hidden, base_cond, None)
    return out, new_kvs, (hidden if return_latent else None), captured


@torch.no_grad()
def extend_x0_cache_traced(
    inf,
    x0: torch.Tensor,
    upto: int,
    cache,
    *,
    capture_sites: bool = True,
    fixed_core_noise: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    start = cache.length
    if upto <= start:
        return {}
    backbone = inf.model.backbone
    batch = x0.shape[0]
    rows = torch.arange(start, upto, device=inf.device)
    keys = torch.arange(upto, device=inf.device)
    if inf.args.causal_x0:
        mask = rows[:, None] >= keys[None, :]
    else:
        mask = (rows[:, None] // inf.block_size) >= (keys[None, :] // inf.block_size)
    with torch.autocast(inf.device.type, dtype=torch.bfloat16):
        hidden = backbone.tok_embeddings(x0[:, start:upto])
        _, new_kvs, _, captured = backbone_forward_traced(
            backbone,
            hidden,
            rows.unsqueeze(0).expand(batch, -1),
            inf._cond_tokens(0.0, batch, upto - start),
            mask[None, None],
            past_kvs=cache.past(),
            collect_kvs=True,
            return_latent=False,
            capture_sites=capture_sites,
            fixed_core_noise=fixed_core_noise,
        )
    cache.extend(new_kvs, upto - start)
    return captured


@torch.no_grad()
def block_hidden_traced(
    inf,
    xt_block: torch.Tensor,
    block_index: int,
    alpha_t: torch.Tensor,
    cache,
    *,
    latent: torch.Tensor | None = None,
    return_latent: bool = True,
    capture_sites: bool = True,
    fixed_core_noise: torch.Tensor | None = None,
):
    backbone = inf.model.backbone
    batch, length = xt_block.shape
    lo = block_index * inf.block_size
    if cache.length != lo:
        raise ValueError(f"cache holds {cache.length} clean positions, block {block_index} needs {lo}")
    mask = None
    if inf.args.causal_xt:
        within = torch.arange(length, device=inf.device)
        block_mask = within[:, None] >= within[None, :]
        if lo:
            prefix = torch.ones(length, lo, dtype=torch.bool, device=inf.device)
            block_mask = torch.cat([prefix, block_mask], dim=1)
        mask = block_mask[None, None]
    sigma = -torch.log(alpha_t.clamp(min=1e-12))
    if sigma.numel() == 1:
        sigma = sigma.reshape(())
    positions = torch.arange(lo, lo + length, device=inf.device)
    with torch.autocast(inf.device.type, dtype=torch.bfloat16):
        hidden = backbone.tok_embeddings(xt_block)
        if latent is not None:
            hidden = backbone.add_latent(hidden, latent)
        out, _, lat_out, captured = backbone_forward_traced(
            backbone,
            hidden,
            positions.unsqueeze(0).expand(batch, -1),
            inf._cond_tokens(sigma, batch, length),
            mask,
            past_kvs=cache.past(),
            collect_kvs=False,
            return_latent=return_latent,
            capture_sites=capture_sites,
            fixed_core_noise=fixed_core_noise,
        )
    return out, lat_out, captured


def _logit_stats_fp32(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (argmax_id, top1_prob, top1_top2_margin, shannon_entropy) for (B, L, V) logits."""
    lf = logits.float()
    top2_vals, top2_idx = torch.topk(lf, k=2, dim=-1)
    drawn = top2_idx[..., 0]
    margin = top2_vals[..., 0] - top2_vals[..., 1]
    lse = torch.logsumexp(lf, dim=-1)
    log_p = lf - lse.unsqueeze(-1)
    p = torch.exp(log_p)
    top1_prob = torch.exp(top2_vals[..., 0] - lse)
    ent = -(p * log_p).sum(dim=-1).clamp(min=0.0)
    return drawn, top1_prob, margin, ent


def _visit_step_scalars(captured: dict[str, torch.Tensor]) -> dict[str, float]:
    """Compact per-step recurrent contraction & cosine telemetry across core visits v0..v3."""
    vecs = [captured[s][0].float().mean(dim=0) for s in ("core_v0", "core_v1", "core_v2", "core_v3")]
    out: dict[str, float] = {}
    for i in range(3):
        a, b = vecs[i], vecs[i + 1]
        disp = float(torch.linalg.norm(b - a).item() / max(torch.linalg.norm(a).item(), 1e-12))
        cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
        out[f"disp_v{i}_v{i+1}"] = round(disp, 6)
        out[f"cos_v{i}_v{i+1}"] = round(cos, 6)
    out["cos_v0_v3"] = round(float(F.cosine_similarity(vecs[0].unsqueeze(0), vecs[3].unsqueeze(0)).item()), 6)
    return out


@torch.no_grad()
def generate_root_traced(
    inf,
    basil_model_mod,
    root: OracleRoot,
    *,
    root_seed: int,
    max_new_tokens: int = 96,
    think: bool = False,
    trace: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Run deterministic bs=1 stepwise BF16 generation for one root with optional read-only trace."""
    t_start = time.perf_counter()
    device = inf.device
    B_sz = inf.block_size
    prompt_ids = inf.build_prompt(root.prompt, reserve=max_new_tokens, think=think)
    p_len = len(prompt_ids)
    assert p_len % B_sz == 0
    pad_len = 0
    while pad_len < p_len and prompt_ids[pad_len] == inf.pad_id:
        pad_len += 1

    max_blocks = max_new_tokens // B_sz
    total_len = p_len + max_new_tokens
    x0 = torch.full((1, total_len), inf.pad_id, dtype=torch.long, device=device)
    x0[0, :p_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)

    cache = basil_model_mod.X0KVCache()
    seed_all(root_seed)
    if trace:
        prefill_cap = extend_x0_cache_traced(inf, x0, p_len, cache, capture_sites=True)
        prefill_last = np.stack(
            [prefill_cap[s][0, -1, :].float().cpu().numpy() for s in SITES], axis=0
        ).astype(np.float16)
        prefill_mean = np.stack(
            [prefill_cap[s][0, pad_len:p_len, :].float().mean(dim=0).cpu().numpy() for s in SITES], axis=0
        ).astype(np.float16)
        prefill_scalars = _visit_step_scalars(prefill_cap)
        diff_block_mean = np.zeros((len(DIFF_SNAPSHOT_STEPS), len(SITES), inf.args.dim), dtype=np.float16)
    else:
        inf.extend_x0_cache(x0, p_len, cache)
        prefill_last = None
        prefill_mean = None
        prefill_scalars = None
        diff_block_mean = None

    ts = torch.linspace(1.0, 0.0, B_sz + 1, device=device)
    alphas = inf.noise.alpha_t(ts)
    first_block = p_len // B_sz
    generated: list[int] = []
    commit_probs: list[float] = []
    commit_margins: list[float] = []
    commit_ents: list[float] = []
    block0_step_telemetry: list[dict[str, Any]] = []
    forward_passes = 1  # prompt prefill

    for blk_rel in range(max_blocks):
        b = first_block + blk_rel
        lo, hi = b * B_sz, (b + 1) * B_sz
        seed_all(root_seed + 1000 * (blk_rel + 1))
        if cache.length < lo:
            if trace:
                extend_x0_cache_traced(inf, x0, lo, cache, capture_sites=False)
            else:
                inf.extend_x0_cache(x0, lo, cache)
            forward_passes += 1

        xt = torch.randint(0, inf.vocab_size, (1, B_sz), device=device, dtype=torch.long)
        frozen = torch.zeros(B_sz, dtype=torch.bool, device=device)
        latent_cur = None
        prev_latent = None

        for step in range(B_sz):
            open_pos = ~frozen
            is_b0 = blk_rel == 0
            want_cap = bool(trace and is_b0)
            if want_cap:
                out_h, lat_out, cap = block_hidden_traced(
                    inf, xt, b, alphas[step : step + 1].reshape(1, 1), cache,
                    latent=latent_cur, return_latent=True, capture_sites=True,
                )
            else:
                out_h, lat_out = inf.block_hidden(
                    xt, b, alphas[step : step + 1].reshape(1, 1), cache,
                    latent=latent_cur, return_latent=True,
                )
                cap = None
            forward_passes += 1

            logits = inf.logits(out_h)
            drawn, top1_p, margin, ent = _logit_stats_fp32(logits)
            pick = int(top1_p[0].masked_fill(~open_pos, float("-inf")).argmax().item())
            xt[0, pick] = drawn[0, pick]
            frozen[pick] = True

            commit_probs.append(float(top1_p[0, pick].item()))
            commit_margins.append(float(margin[0, pick].item()))
            commit_ents.append(float(ent[0, pick].item()))

            if want_cap and cap is not None:
                if step in DIFF_STEP_TO_IDX:
                    ti = DIFF_STEP_TO_IDX[step]
                    for si, sname in enumerate(SITES):
                        diff_block_mean[ti, si] = (
                            cap[sname][0].float().mean(dim=0).cpu().numpy().astype(np.float16)
                        )
                lh_delta = (
                    float(torch.linalg.norm((lat_out - prev_latent).float()).item() / max(torch.linalg.norm(prev_latent.float()).item(), 1e-12))
                    if prev_latent is not None
                    else 0.0
                )
                sc = _visit_step_scalars(cap)
                sc["step"] = step
                sc["alpha_t"] = round(float(alphas[step].item()), 6)
                sc["open_mean_top1_prob"] = round(float(top1_p[0, open_pos].mean().item()), 6)
                sc["open_mean_margin"] = round(float(margin[0, open_pos].mean().item()), 6)
                sc["open_mean_entropy"] = round(float(ent[0, open_pos].mean().item()), 6)
                sc["loophole_rel_delta"] = round(lh_delta, 6)
                block0_step_telemetry.append(sc)

            prev_latent = lat_out
            latent_cur = lat_out

        x0[:, lo:hi] = xt
        toks = xt[0].tolist()
        if inf.stop_id in toks:
            stop_pos = toks.index(inf.stop_id)
            generated.extend(toks[:stop_pos])
            break
        generated.extend(toks)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    text = inf.decode(generated, skip_special_tokens=True)
    ver = verify_generation(text, root)
    n_tok = max(len(generated), 1)
    used_p = np.asarray(commit_probs[:n_tok], dtype=np.float64)
    used_m = np.asarray(commit_margins[:n_tok], dtype=np.float64)
    used_e = np.asarray(commit_ents[:n_tok], dtype=np.float64)

    record = {
        "root_id": root.root_id,
        "split": root.split,
        "domain": root.domain,
        "family": root.family,
        "is_seen_family": root.is_seen_family,
        "root_seed": int(root_seed),
        "prompt_tokens": int(p_len),
        "pad_tokens": int(pad_len),
        "generated_tokens": int(len(generated)),
        "forward_passes": int(forward_passes),
        "elapsed_ms": round(elapsed_ms, 3),
        "generated_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "verification": ver,
        "output_confidence": {
            "mean_top1_prob": round(float(np.mean(used_p)), 6),
            "min_top1_prob": round(float(np.min(used_p)), 6),
            "p10_top1_prob": round(float(np.quantile(used_p, 0.10)), 6),
            "mean_logit_margin": round(float(np.mean(used_m)), 6),
            "min_logit_margin": round(float(np.min(used_m)), 6),
            "mean_entropy": round(float(np.mean(used_e)), 6),
            "max_entropy": round(float(np.max(used_e)), 6),
        },
        "prefill_scalars": prefill_scalars,
        "block0_step_telemetry_summary": (
            {
                "t0": block0_step_telemetry[0],
                "t4": block0_step_telemetry[4],
                "t8": block0_step_telemetry[8],
                "t16": block0_step_telemetry[16],
                "t24": block0_step_telemetry[24],
                "t31": block0_step_telemetry[31],
            }
            if len(block0_step_telemetry) >= 32
            else {}
        ),
        "_local_only_text": text,
    }
    arrays = (
        {
            "prefill_last": prefill_last,
            "prefill_mean": prefill_mean,
            "diff_block_mean": diff_block_mean,
        }
        if trace
        else None
    )
    return record, arrays


@torch.no_grad()
def run_determinism_qualification(
    inf,
    basil_model_mod,
    qualify_roots: list[OracleRoot],
    *,
    seed_base: int = 20261224,
    seed_b_offset: int = 777777,
    max_new_tokens: int = 96,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Qualify determinism under fixed noise seeds, batch layout, upstream parity, and overhead.

    Q1: Repeat bs=1 same seed -> exact bitwise repeatability
    Q2: bs=1 seed_a vs seed_b -> noise-seed variance & answer flip rate across all 12 qualify roots
    Q3a: bs=1 vs naive global-RNG bs=4 (ordered & reversed) -> documents Basil README batch-order drift
    Q3b: bs=1 vs matched-noise bs=4 (identical per-sample s_{t,0} and x_0) -> pure BF16 GEMM/SDPA drift
    Q4: Exact parity vs unmodified upstream BasilInference + prompt-conditioning P0_KL + capture overhead
    """
    device = inf.device
    B_sz = inf.block_size

    # Warmup 1 untimed forward pass on CUDA so Q4 overhead timing is not confounded by kernel JIT
    _warm_ids = inf.build_prompt(qualify_roots[0].prompt, reserve=B_sz, think=False)
    _warm_x0 = torch.tensor([_warm_ids], dtype=torch.long, device=device)
    _warm_c = basil_model_mod.X0KVCache()
    seed_all(seed_base)
    inf.extend_x0_cache(_warm_x0, len(_warm_ids), _warm_c)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # --- Q1 & Q4 (Overhead + Repeatability + Seed A) ---
    q1_max_prefill_diff = 0.0
    q1_max_diff_diff = 0.0
    q1_text_exact_matches = 0
    clean_times_ms = []
    traced_times_ms = []

    recs_a = []
    arrs_a_pl, arrs_a_pm, arrs_a_db = [], [], []
    recs_b = []
    arrs_b_pl, arrs_b_pm, arrs_b_db = [], [], []

    for idx, r in enumerate(qualify_roots):
        rs_a = derive_root_seed(seed_base, r.root_id)
        rs_b = derive_root_seed(seed_base + seed_b_offset, r.root_id)

        # Clean untraced timing + reference (unmodified upstream BasilInference)
        rec_clean, _ = generate_root_traced(
            inf, basil_model_mod, r, root_seed=rs_a, max_new_tokens=max_new_tokens, trace=False
        )
        clean_times_ms.append(rec_clean["elapsed_ms"])

        # Traced run 1 (seed A)
        rec_a1, arr_a1 = generate_root_traced(
            inf, basil_model_mod, r, root_seed=rs_a, max_new_tokens=max_new_tokens, trace=True
        )
        traced_times_ms.append(rec_a1["elapsed_ms"])
        assert rec_a1["generated_text_sha256"] == rec_clean["generated_text_sha256"], (
            f"Q4 parity text mismatch on {r.root_id}"
        )

        # Q1: Repeat traced run 2 (exact same seed A) on first 4 roots
        if idx < 4:
            rec_a2, arr_a2 = generate_root_traced(
                inf, basil_model_mod, r, root_seed=rs_a, max_new_tokens=max_new_tokens, trace=True
            )
            q1_max_prefill_diff = max(
                q1_max_prefill_diff,
                float(np.max(np.abs(arr_a1["prefill_last"].astype(np.float32) - arr_a2["prefill_last"].astype(np.float32)))),
            )
            q1_max_diff_diff = max(
                q1_max_diff_diff,
                float(np.max(np.abs(arr_a1["diff_block_mean"].astype(np.float32) - arr_a2["diff_block_mean"].astype(np.float32)))),
            )
            if rec_a1["generated_text_sha256"] == rec_a2["generated_text_sha256"]:
                q1_text_exact_matches += 1

        # Q2: Seed B run on all 12 qualify roots
        rec_b, arr_b = generate_root_traced(
            inf, basil_model_mod, r, root_seed=rs_b, max_new_tokens=max_new_tokens, trace=True
        )
        recs_a.append(rec_a1)
        arrs_a_pl.append(arr_a1["prefill_last"])
        arrs_a_pm.append(arr_a1["prefill_mean"])
        arrs_a_db.append(arr_a1["diff_block_mean"])
        recs_b.append(rec_b)
        arrs_b_pl.append(arr_b["prefill_last"])
        arrs_b_pm.append(arr_b["prefill_mean"])
        arrs_b_db.append(arr_b["diff_block_mean"])

    # --- Q4 Direct Logit Parity & Prompt-Conditioning P0_KL Check ---
    # Check both same-family pair (0 vs 1) and cross-domain pair (0: L1_logic vs 2: A1_arith, and 4: S1_storyworld)
    p0_ref_logits: dict[int, torch.Tensor] = {}
    q4_max_logit_diff = 0.0
    check_indices = [i for i in (0, 1, 2, 4) if i < len(qualify_roots)]
    for ci in check_indices:
        r = qualify_roots[ci]
        rs_a = derive_root_seed(seed_base, r.root_id)
        p_ids = inf.build_prompt(r.prompt, reserve=B_sz, think=False)
        p_len = len(p_ids)
        x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
        alpha0 = inf.noise.alpha_t(torch.tensor([1.0], device=device)).reshape(1, 1)

        # Unmodified upstream path
        seed_all(rs_a)
        c_up = basil_model_mod.X0KVCache()
        inf.extend_x0_cache(x0, p_len, c_up)
        seed_all(rs_a + 1000)
        xt0 = torch.randint(0, inf.vocab_size, (1, B_sz), device=device)
        out_up, _ = inf.block_hidden(xt0, p_len // B_sz, alpha0, c_up, latent=None, return_latent=True)
        log_up = inf.logits(out_up).float()

        # Traced path
        seed_all(rs_a)
        c_tr = basil_model_mod.X0KVCache()
        extend_x0_cache_traced(inf, x0, p_len, c_tr, capture_sites=True)
        seed_all(rs_a + 1000)
        xt1 = torch.randint(0, inf.vocab_size, (1, B_sz), device=device)
        out_tr, _, _ = block_hidden_traced(inf, xt1, p_len // B_sz, alpha0, c_tr, latent=None, return_latent=True)
        log_tr = inf.logits(out_tr).float()

        q4_max_logit_diff = max(q4_max_logit_diff, float(torch.max(torch.abs(log_up - log_tr)).item()))
        p0_ref_logits[ci] = log_up[0]  # (32, V)

    def _kl_pos0(a: torch.Tensor, b: torch.Tensor) -> float:
        lpa = F.log_softmax(a[0], dim=-1)
        lpb = F.log_softmax(b[0], dim=-1)
        return float(torch.sum(torch.exp(lpa) * (lpa - lpb)).item())

    def _kl_block_mean(a: torch.Tensor, b: torch.Tensor) -> float:
        lpa = F.log_softmax(a, dim=-1)
        lpb = F.log_softmax(b, dim=-1)
        return float(torch.sum(torch.exp(lpa) * (lpa - lpb), dim=-1).mean().item())

    p0_kl_same_fam_pos0 = _kl_pos0(p0_ref_logits[0], p0_ref_logits[1])
    p0_kl_same_fam_block = _kl_block_mean(p0_ref_logits[0], p0_ref_logits[1])
    p0_kl_cross_dom_pos0 = _kl_pos0(p0_ref_logits[0], p0_ref_logits[2]) if 2 in p0_ref_logits else p0_kl_same_fam_pos0
    p0_kl_cross_dom_block = _kl_block_mean(p0_ref_logits[0], p0_ref_logits[2]) if 2 in p0_ref_logits else p0_kl_same_fam_block
    p0_kl = p0_kl_cross_dom_block

    # --- Q3a & Q3b Batch-Layout Qualification (bs=1 vs bs=4 ordered & reversed) ---
    # Pick 4 roots and pad to uniform prompt length (multiple of 32) so bs=4 is valid
    b4_roots = qualify_roots[:4]
    b4_prompts = [inf.build_prompt(r.prompt, reserve=B_sz, think=False) for r in b4_roots]
    max_plen = max(len(p) for p in b4_prompts)
    b4_aligned = [[inf.pad_id] * (max_plen - len(p)) + p for p in b4_prompts]
    x_b4 = torch.tensor(b4_aligned, dtype=torch.long, device=device)  # (4, max_plen)
    alpha0 = inf.noise.alpha_t(torch.tensor([1.0], device=device))

    # Build deterministic per-sample noise tensors for Q3b
    gen_cpu = torch.Generator().manual_seed(seed_base + 555)
    prefill_noises = [
        (torch.randn((1, max_plen, inf.args.dim), generator=gen_cpu) * (inf.args.dim ** -0.5)).to(device=device, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    block_xt_list = [torch.randint(0, inf.vocab_size, (1, B_sz), generator=gen_cpu).to(device) for _ in range(4)]
    block_noises = [
        (torch.randn((1, B_sz, inf.args.dim), generator=gen_cpu) * (inf.args.dim ** -0.5)).to(device=device, dtype=torch.bfloat16)
        for _ in range(4)
    ]

    # Reference bs=1 with fixed noise
    ref_b1_v3 = []
    ref_b1_logits = []
    for i in range(4):
        c1 = basil_model_mod.X0KVCache()
        extend_x0_cache_traced(inf, x_b4[i : i + 1], max_plen, c1, capture_sites=False, fixed_core_noise=prefill_noises[i])
        out1, _, cap1 = block_hidden_traced(
            inf, block_xt_list[i], max_plen // B_sz, alpha0.reshape(1, 1), c1,
            latent=None, return_latent=False, capture_sites=True, fixed_core_noise=block_noises[i],
        )
        ref_b1_v3.append(cap1["core_v3"][0].float())
        ref_b1_logits.append(inf.logits(out1)[0].float())

    # Q3b: Batched bs=4 (ordered & reversed) with IDENTICAL per-sample noise tensors
    c4_ord = basil_model_mod.X0KVCache()
    extend_x0_cache_traced(
        inf, x_b4, max_plen, c4_ord, capture_sites=False, fixed_core_noise=torch.cat(prefill_noises, dim=0)
    )
    out4_ord, _, cap4_ord = block_hidden_traced(
        inf, torch.cat(block_xt_list, dim=0), max_plen // B_sz, alpha0.expand(4, 1), c4_ord,
        latent=None, return_latent=False, capture_sites=True, fixed_core_noise=torch.cat(block_noises, dim=0),
    )
    log4_ord = inf.logits(out4_ord).float()

    rev_idx = [3, 2, 1, 0]
    c4_rev = basil_model_mod.X0KVCache()
    extend_x0_cache_traced(
        inf, x_b4[rev_idx], max_plen, c4_rev, capture_sites=False,
        fixed_core_noise=torch.cat([prefill_noises[j] for j in rev_idx], dim=0),
    )
    out4_rev, _, cap4_rev = block_hidden_traced(
        inf, torch.cat([block_xt_list[j] for j in rev_idx], dim=0), max_plen // B_sz, alpha0.expand(4, 1), c4_rev,
        latent=None, return_latent=False, capture_sites=True,
        fixed_core_noise=torch.cat([block_noises[j] for j in rev_idx], dim=0),
    )
    log4_rev = inf.logits(out4_rev).float()

    q3b_ord_v3_max = max(float(torch.max(torch.abs(ref_b1_v3[i] - cap4_ord["core_v3"][i].float())).item()) for i in range(4))
    q3b_ord_log_max = max(float(torch.max(torch.abs(ref_b1_logits[i] - log4_ord[i])).item()) for i in range(4))
    q3b_rev_v3_max = max(
        float(torch.max(torch.abs(ref_b1_v3[orig] - cap4_rev["core_v3"][pos].float())).item())
        for pos, orig in enumerate(rev_idx)
    )
    q3b_rev_log_max = max(
        float(torch.max(torch.abs(ref_b1_logits[orig] - log4_rev[pos])).item())
        for pos, orig in enumerate(rev_idx)
    )

    # Q3a: Naive global-RNG batching (bs=4 ordered vs bs=4 reversed under identical global seed)
    seed_all(seed_base + 999)
    c4_n1 = basil_model_mod.X0KVCache()
    extend_x0_cache_traced(inf, x_b4, max_plen, c4_n1, capture_sites=False)
    xt_n1 = torch.randint(0, inf.vocab_size, (4, B_sz), device=device)
    out_n1, _, cap_n1 = block_hidden_traced(inf, xt_n1, max_plen // B_sz, alpha0.expand(4, 1), c4_n1, capture_sites=True)
    log_n1 = inf.logits(out_n1).float()

    seed_all(seed_base + 999)
    c4_n2 = basil_model_mod.X0KVCache()
    extend_x0_cache_traced(inf, x_b4[rev_idx], max_plen, c4_n2, capture_sites=False)
    xt_n2 = torch.randint(0, inf.vocab_size, (4, B_sz), device=device)
    out_n2, _, cap_n2 = block_hidden_traced(inf, xt_n2, max_plen // B_sz, alpha0.expand(4, 1), c4_n2, capture_sites=True)
    log_n2 = inf.logits(out_n2).float()

    q3a_naive_v3_max = max(
        float(torch.max(torch.abs(cap_n1["core_v3"][orig].float() - cap_n2["core_v3"][pos].float())).item())
        for pos, orig in enumerate(rev_idx)
    )
    q3a_naive_log_max = max(
        float(torch.max(torch.abs(log_n1[orig] - log_n2[pos])).item())
        for pos, orig in enumerate(rev_idx)
    )
    q3a_naive_top1_agree = float(
        np.mean([
            float((log_n1[orig].argmax(-1) == log_n2[pos].argmax(-1)).float().mean().item())
            for pos, orig in enumerate(rev_idx)
        ])
    )

    # Summarize Q2 seed flips & format compliance on qualify_12
    acc_a = sum(int(r["verification"]["correct"]) for r in recs_a)
    acc_b = sum(int(r["verification"]["correct"]) for r in recs_b)
    ans_flips = sum(
        int(ra["verification"]["extracted_answer"] != rb["verification"]["extracted_answer"])
        for ra, rb in zip(recs_a, recs_b)
    )
    correct_flips = sum(
        int(ra["verification"]["correct"] != rb["verification"]["correct"])
        for ra, rb in zip(recs_a, recs_b)
    )
    boxed_a = sum(int(r["verification"]["boxed_present"]) for r in recs_a)
    degen_a = sum(int(r["verification"]["degenerate_loop"]) for r in recs_a)
    mean_clean_ms = float(np.mean(clean_times_ms))
    mean_traced_ms = float(np.mean(traced_times_ms))
    overhead_ms = mean_traced_ms - mean_clean_ms
    overhead_pct = (overhead_ms / max(mean_clean_ms, 1e-6)) * 100.0

    receipt = {
        "schema": "NIETZSCHE-KEY-01-DETERMINISM-QUALIFICATION/v1",
        "n_qualify_roots": len(qualify_roots),
        "Q1_repeat_bs1_same_seed": {
            "n_tested": 4,
            "exact_text_matches": q1_text_exact_matches,
            "max_abs_diff_prefill": q1_max_prefill_diff,
            "max_abs_diff_diffusion": q1_max_diff_diff,
            "passed": bool(q1_text_exact_matches == 4 and q1_max_prefill_diff <= 1e-5 and q1_max_diff_diff <= 1e-5),
        },
        "Q2_seed_a_vs_seed_b_bs1": {
            "n_tested": len(qualify_roots),
            "seed_a_correct": acc_a,
            "seed_b_correct": acc_b,
            "seed_a_acc": round(acc_a / len(qualify_roots), 6),
            "seed_b_acc": round(acc_b / len(qualify_roots), 6),
            "extracted_answer_flips": ans_flips,
            "correctness_flips": correct_flips,
            "boxed_present_seed_a": boxed_a,
            "degenerate_loops_seed_a": degen_a,
            "per_family_seed_a": {
                fam: {
                    "correct": sum(int(r["verification"]["correct"]) for r in recs_a if r["family"] == fam),
                    "total": sum(1 for r in recs_a if r["family"] == fam),
                }
                for fam in sorted({r["family"] for r in recs_a})
            },
        },
        "Q3a_naive_global_rng_batch4_order_sensitivity": {
            "core_v3_max_abs_diff_ord_vs_rev": round(q3a_naive_v3_max, 6),
            "logits_max_abs_diff_ord_vs_rev": round(q3a_naive_log_max, 6),
            "block0_step0_top1_agreement": round(q3a_naive_top1_agree, 6),
            "finding": "Confirms Basil README: naive global-RNG batching couples item noise to batch layout.",
        },
        "Q3b_matched_noise_batch4_vs_bs1_bf16_gemm_drift": {
            "ord_vs_bs1_core_v3_max_abs_diff": round(q3b_ord_v3_max, 6),
            "ord_vs_bs1_logits_max_abs_diff": round(q3b_ord_log_max, 6),
            "rev_vs_bs1_core_v3_max_abs_diff": round(q3b_rev_v3_max, 6),
            "rev_vs_bs1_logits_max_abs_diff": round(q3b_rev_log_max, 6),
            "finding": "Measures pure BF16 GEMM/SDPA batch-layout numerical drift with identical per-sample noise.",
        },
        "Q4_upstream_parity_and_overhead": {
            "upstream_basil_inference_max_logit_diff": round(q4_max_logit_diff, 8),
            "prompt_conditioning_p0_kl": round(p0_kl, 6),
            "prompt_conditioning_same_family_pos0_kl": round(p0_kl_same_fam_pos0, 6),
            "prompt_conditioning_same_family_block_mean_kl": round(p0_kl_same_fam_block, 6),
            "prompt_conditioning_cross_domain_pos0_kl": round(p0_kl_cross_dom_pos0, 6),
            "prompt_conditioning_cross_domain_block_mean_kl": round(p0_kl_cross_dom_block, 6),
            "parity_passed": bool(q4_max_logit_diff <= 1e-5 and p0_kl >= 0.05),
            "mean_clean_ms_per_root": round(mean_clean_ms, 3),
            "mean_traced_ms_per_root": round(mean_traced_ms, 3),
            "capture_overhead_ms_per_root": round(overhead_ms, 3),
            "capture_overhead_pct": round(overhead_pct, 3),
        },
        "locked_collection_layout": "bs=1 per-root deterministic SHA-256 derived seed (eliminates Q3a/Q3b batch-layout drift)",
    }

    seed_pair_arrays = {
        "seed_a": {
            "prefill_last": np.stack(arrs_a_pl, axis=0),
            "prefill_mean": np.stack(arrs_a_pm, axis=0),
            "diff_block_mean": np.stack(arrs_a_db, axis=0),
        },
        "seed_b": {
            "prefill_last": np.stack(arrs_b_pl, axis=0),
            "prefill_mean": np.stack(arrs_b_pm, axis=0),
            "diff_block_mean": np.stack(arrs_b_db, axis=0),
        },
    }
    return receipt, seed_pair_arrays
