"""60-Second RTX 5080 VRAM, Logit-Parity, and Throughput Probe on Real Nanbeige/Nanbeige4.3-3B.

Measures exact unquantized BF16 (or 4-bit NF4) peak CUDA allocated/reserved memory, zero-init
exact logit parity against unmodified `NanbeigeForCausalLM`, `use_cache=True` prefill+decode
parity with an active non-zero `InterPassEBRModule`, and real forward+backward step latency on
actual BLC-21 Stagecraft prompts (`L ~ 530` tokens) before launching full local post-training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_graft_01.src.graft_dataset import (  # noqa: E402
    build_stagecraft_prefix_ids,
    encode_stagecraft_play,
    load_stagecraft_graft_splits,
)
from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_graft_module,
    compute_ebr_graft_loss,
)


def main() -> None:
    p = argparse.ArgumentParser(description="RTX 5080 VRAM & parity probe for Nanbeige 4.3 EBR graft")
    p.add_argument("--model-dir", required=True, help="Local path to Nanbeige/Nanbeige4.3-3B@1839e48b checkpoint")
    p.add_argument("--quant", choices=("bf16", "nf4"), default="bf16")
    p.add_argument("--d-energy", type=int, default=384)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--n-timing-steps", type=int, default=5)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA required for 5080 VRAM probe"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024 * 1024)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    splits = load_stagecraft_graft_splits()
    prefix_ids = build_stagecraft_prefix_ids(tok)
    sample_items = splits["cal"][: max(6, args.n_timing_steps + 1)]
    encoded = [encode_stagecraft_play(tok, prefix_ids, it) for it in sample_items]
    seq_lens = [len(ids) for ids, _ in encoded]

    load_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }
    if args.quant == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(args.model_dir, **load_kwargs).to(device)
    else:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs["device_map"] = {"": 0}
        base = AutoModelForCausalLM.from_pretrained(args.model_dir, **load_kwargs)
    base.eval()
    load_s = time.perf_counter() - t0
    vram_after_load_mib = torch.cuda.memory_allocated(device) / (1024 * 1024)

    d_model = int(base.config.hidden_size)
    assert d_model == 3072 and int(base.config.num_hidden_layers) == 22 and int(base.config.num_loops) == 2

    ebr = build_graft_module("arm2_interpass_ebr", d_model=d_model, d_energy=args.d_energy, num_steps=args.num_steps).to(device)
    mlp = build_graft_module("arm1_ordinary_interpass_mlp", d_model=d_model, d_energy=args.d_energy)
    wrapped = CoupledNanbeige43Graft(base, ebr, freeze_backbone=True, checkpoint_loop1=True)

    # 1. Exact step-0 logit parity vs unmodified NanbeigeForCausalLM
    x0 = torch.tensor([encoded[0][0]], dtype=torch.long, device=device)
    y0 = torch.tensor([encoded[0][1]], dtype=torch.long, device=device)
    wrapped.eval()
    with torch.no_grad():
        ref_logits = base(x0, use_cache=False, logits_to_keep=1).logits.float()
        graft_out0 = wrapped(x0, use_cache=False, logits_to_keep=1, return_pass1_logits=True)
    zero_init_max_abs_diff = float((graft_out0.logits - ref_logits).abs().max().item())

    # 2. Active non-zero graft KV-cache prefill+decode parity
    with torch.no_grad():
        ebr.gamma_gate.fill_(0.05)
        full_act = wrapped(x0, use_cache=False, logits_to_keep=1).logits
        pre = wrapped(x0[:, :-1], use_cache=True, logits_to_keep=1)
        dec = wrapped(x0[:, -1:], past_key_values=pre.past_key_values, use_cache=True, logits_to_keep=1)
        cache_parity_max_abs_diff = float((full_act - dec.logits).abs().max().item())
        ebr.gamma_gate.zero_()

    # 3. Real training fwd+bwd+step VRAM & wall-time benchmark (Loop 0 no_grad + Loop 1 checkpointed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    wrapped.train()
    wrapped.base_model.eval()
    opt = torch.optim.AdamW(wrapped.trainable_parameters(), lr=3e-4, weight_decay=0.01)

    step_times: list[float] = []
    grad_norms: list[float] = []
    losses: list[float] = []
    for i in range(args.n_timing_steps):
        ids_i, gold_i = encoded[i % len(encoded)]
        xi = torch.tensor([ids_i], dtype=torch.long, device=device)
        yi = torch.tensor([gold_i], dtype=torch.long, device=device)
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = wrapped(xi, use_cache=False, logits_to_keep=1)
        loss, _ = compute_ebr_graft_loss(logits_p2=out.logits, target_ids=yi, graft_stats=out.graft_stats)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0).item())
        opt.step()
        torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - ts)
        grad_norms.append(gn)
        losses.append(float(loss.detach().item()))

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
    steady_s = sum(step_times[1:]) / max(1, len(step_times[1:]))
    est_480_x_4ep_min = (steady_s * 480 * 4) / 60.0

    receipt = {
        "study_id": "NB-EBR-GRAFT-01-PROBE",
        "gpu_name": gpu_name,
        "total_vram_mib": round(total_vram_mib, 1),
        "quant": args.quant,
        "load_seconds": round(load_s, 2),
        "seq_lens_tested": seq_lens,
        "ebr_trainable_params": ebr.exact_param_count(),
        "mlp_matched_params": mlp.exact_param_count(),
        "param_rel_diff": round(abs(ebr.exact_param_count() - mlp.exact_param_count()) / ebr.exact_param_count(), 6),
        "zero_init_max_abs_logit_diff": zero_init_max_abs_diff,
        "active_graft_cache_parity_max_abs_diff": cache_parity_max_abs_diff,
        "vram_after_load_mib": round(vram_after_load_mib, 1),
        "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
        "peak_vram_reserved_mib": round(peak_res_mib, 1),
        "fits_16gb_zero_spill": bool(peak_res_mib < 14500.0),
        "step_times_s": [round(x, 4) for x in step_times],
        "steady_s_per_example": round(steady_s, 4),
        "forecast_480x4ep_minutes": round(est_480_x_4ep_min, 2),
        "grad_norms": [round(x, 5) for x in grad_norms],
        "losses": [round(x, 5) for x in losses],
        "sealed_confirm_64_accessed": False,
        "paid_cloud_usd": 0.0,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
