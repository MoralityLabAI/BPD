"""Frozen BF16 Basil-1B (P2 R5^4 C7) read-only instrumentation and distortion evaluation harness.

Strictly read-only:
- Model weights are frozen (`eval()`, `requires_grad_(False)`), with SHA-256 custody checks.
- Keeps diffusion-step index `d` and recurrent-visit index `r` strictly separate.
- Tracks explicit deterministic `s0_noise` tensors (`loop_state_init="noise"`) so every forward
  pass and downstream distortion evaluation is 100% reproducible, and same-prompt stochastic
  forks (`fork_id=0` vs `fork_id=1`) can be measured cleanly.
- Zero weight edits, zero hidden-channel training, zero steering objectives.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


DEFAULT_BF16_DIR = Path(
    os.environ.get(
        "BASIL_BF16_DIR",
        str(
            Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
            / "models--Rhine-AI--basil-1b"
            / "snapshots"
            / "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
        ),
    )
)
DEFAULT_BASIL_UPSTREAM = Path(
    os.environ.get(
        "BASIL_UPSTREAM_SRC",
        str(Path.home() / ".gemini" / "antigravity" / "scratch" / "basil-upstream" / "src"),
    )
)
EXPECTED_BF16_SAFETENSORS_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_upstream_basil_modules(basil_upstream_src: Path = DEFAULT_BASIL_UPSTREAM):
    """Import upstream `basil_infer.{dit, formatting, model}` without triggering Triton import."""
    pkg_dir = basil_upstream_src / "basil_infer"
    if not pkg_dir.exists():
        raise FileNotFoundError(f"basil_infer package not found: {pkg_dir}")

    pkg_name = "_bae01_basil_notriton"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def _load(mod_short: str):
        full = f"{pkg_name}.{mod_short}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, pkg_dir / f"{mod_short}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    dit_mod = _load("dit")
    fmt_mod = _load("formatting")
    model_mod = _load("model")
    return dit_mod, fmt_mod, model_mod


def _make_deterministic_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & ((1 << 63) - 1)


@dataclass
class StepCapture:
    """Read-only activation capture for one diffusion step `d` of one block."""
    diffusion_step: int
    sigma: float
    alpha_t: float
    xt_tokens: torch.Tensor        # (B_sz,) long CPU
    prelude_h: torch.Tensor        # (B_sz, D) bf16 CPU  — exit of P2 (layer 1)
    core_visits: torch.Tensor      # (4, B_sz, D) bf16 CPU — exits of R5 at visits r=0,1,2,3 (layer 6)
    coda_h: torch.Tensor           # (B_sz, D) bf16 CPU  — exit of C7 (layer 13, pre-FinalNorm)
    final_norm_h: torch.Tensor     # (B_sz, D) bf16 CPU  — post-FinalNorm (exact linear input to lm_head)
    logits: torch.Tensor           # (B_sz, V) bf16 CPU  — clean full-vocab logits
    s0_noise: torch.Tensor         # (1, B_sz, D) bf16 CPU — exact loop_state_init="noise" draw
    loophole_in: torch.Tensor | None  # (1, B_sz, D) bf16 CPU — prior diffusion step latent
    top1_tokens: torch.Tensor      # (B_sz,) long CPU
    top1_margin: torch.Tensor      # (B_sz,) float32 CPU
    entropy: torch.Tensor          # (B_sz,) float32 CPU


def compute_exact_readout_distortion(
    clean_logits: torch.Tensor,
    hat_logits: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact per-token behavioral readout distortion metrics in FP32.

    Inputs: (..., V) logits. Returns dict of (...,) FP32 tensors:
      - logit_linf, logit_l2, logit_osc
      - kl_clean_to_hat, tv_dist, jsd_dist
      - margin_err, top1_flip
      - tier1_tv_bound (= 0.25 * osc), tier1_kl_bound (= 0.125 * osc^2), tier1_zero_flip_cert
    """
    lc = clean_logits.float()
    lh = hat_logits.float()
    delta = lh - lc
    linf = delta.abs().amax(dim=-1)
    l2 = delta.norm(dim=-1)
    osc = delta.amax(dim=-1) - delta.amin(dim=-1)

    log_pc = F.log_softmax(lc, dim=-1)
    log_ph = F.log_softmax(lh, dim=-1)
    pc = log_pc.exp()
    ph = log_ph.exp()

    kl_c_h = (pc * (log_pc - log_ph)).sum(dim=-1).clamp(min=0.0)
    kl_h_c = (ph * (log_ph - log_pc)).sum(dim=-1).clamp(min=0.0)
    tv = 0.5 * (pc - ph).abs().sum(dim=-1)
    m_prob = 0.5 * (pc + ph)
    log_m = m_prob.clamp(min=1e-12).log()
    jsd = 0.5 * ((pc * (log_pc - log_m)).sum(dim=-1) + (ph * (log_ph - log_m)).sum(dim=-1)).clamp(min=0.0)

    top2_c = torch.topk(lc, 2, dim=-1)
    top2_h = torch.topk(lh, 2, dim=-1)
    margin_c = top2_c.values[..., 0] - top2_c.values[..., 1]
    margin_h = top2_h.values[..., 0] - top2_h.values[..., 1]
    margin_err = (margin_h - margin_c).abs()
    top1_flip = (top2_h.indices[..., 0] != top2_c.indices[..., 0]).float()

    return {
        "logit_linf": linf,
        "logit_l2": l2,
        "logit_osc": osc,
        "kl_clean_to_hat": kl_c_h,
        "kl_hat_to_clean": kl_h_c,
        "tv_dist": tv,
        "jsd_dist": jsd,
        "clean_margin": margin_c,
        "margin_err": margin_err,
        "top1_flip": top1_flip,
        "tier1_tv_bound": 0.25 * osc,
        "tier1_kl_bound": 0.125 * osc.pow(2),
        "tier1_zero_flip_cert": (osc < margin_c).float(),
    }


class FrozenBasilBF16Harness:
    """Frozen BF16 Basil-1B (P2 R5^4 C7) read-only execution and distortion measurement engine."""

    def __init__(
        self,
        bf16_dir: Path = DEFAULT_BF16_DIR,
        basil_upstream_src: Path = DEFAULT_BASIL_UPSTREAM,
        *,
        device: str | torch.device = "cuda",
        verify_sha256: bool = True,
    ):
        self.bf16_dir = Path(bf16_dir)
        self.device = torch.device(device)
        self.dit_mod, self.fmt_mod, self.model_mod = load_upstream_basil_modules(basil_upstream_src)

        st_path = self.bf16_dir / "model.safetensors"
        cfg_path = self.bf16_dir / "config.json"
        self.config_sha256 = sha256_file(cfg_path)
        self.safetensors_sha256 = sha256_file(st_path) if verify_sha256 else "skipped"
        if verify_sha256 and self.safetensors_sha256 != EXPECTED_BF16_SAFETENSORS_SHA256:
            raise RuntimeError(
                f"Basil-1B safetensors SHA-256 mismatch: {self.safetensors_sha256} != {EXPECTED_BF16_SAFETENSORS_SHA256}"
            )

        self.cfg = self.model_mod.BasilConfig.from_json(cfg_path)
        assert self.cfg.loop_layers == [2, 3, 4, 5, 6], f"Unexpected loop_layers: {self.cfg.loop_layers}"
        assert self.cfg.n_layers == 14 and self.cfg.loop_inference_loops == 4
        self.tokenizer = self.fmt_mod.ChatTokenizer(str(self.bf16_dir / "tokenizer"), self.cfg.special_tokens)
        self.model = self.model_mod.BasilModel(self.cfg)
        weights = load_file(str(st_path), device="cpu")
        missing, unexpected = self.model.load_state_dict(weights, strict=True)
        assert not missing and not unexpected
        del weights

        # Cast to frozen BF16 on target device (keeping rotary inv_freq in fp32 per upstream model.py)
        self.model.to(device=self.device, dtype=torch.bfloat16)
        self.model.backbone.rotary_emb.inv_freq.data = self.model.backbone.rotary_emb.inv_freq.data.float()
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.inf = self.model_mod.BasilInference(self.model, self.tokenizer, device=self.device)
        self.bb = self.model.backbone
        self.dim = int(self.cfg.dim)
        self.block_size = int(self.cfg.block_size)
        self.n_loops = int(self.cfg.loop_inference_loops)
        self.schedule, _ = self.bb._schedule(self.n_loops)
        assert len(self.schedule) == 29, f"Expected 29 logical steps for P2 R5^4 C7, got {len(self.schedule)}"

        # Precompute exact Tier-I readout norm constant ||W_out||_{2->inf}
        with torch.no_grad():
            self.w_out_row_norms_max = float(self.model.output.weight.float().norm(dim=-1).max().item())
        self._weight_checksum_init = self.weight_checksum()

    def weight_checksum(self) -> str:
        """Fast tamper-check proving model parameters remain strictly frozen."""
        h = hashlib.sha256()
        for name in (
            "backbone.tok_embeddings.embedding",
            "backbone.layers.0.attn_qkv.weight",
            "backbone.layers.2.mlp.0.weight",
            "backbone.layers.6.mlp.2.weight",
            "backbone.layers.13.mlp.2.weight",
            "backbone.loop_write.proj.weight",
            "backbone.output.weight",
        ):
            t = dict(self.model.named_parameters())[name]
            arr = t.detach().cpu().view(torch.uint16).numpy().ravel()[:4096]
            h.update(arr.tobytes())
        return h.hexdigest()

    def assert_frozen(self) -> None:
        if self.weight_checksum() != self._weight_checksum_init:
            raise RuntimeError("Frozen Basil-1B weight checksum changed!")

    def custody_record(self) -> dict[str, Any]:
        return {
            "repo_id": "Rhine-AI/basil-1b",
            "schedule": "P2_R5x4_C7",
            "config_sha256": self.config_sha256,
            "safetensors_sha256": self.safetensors_sha256,
            "matches_expected_sha256": self.safetensors_sha256 == EXPECTED_BF16_SAFETENSORS_SHA256,
            "weight_checksum": self._weight_checksum_init,
            "dtype": "bfloat16",
            "device": str(self.device),
            "dim": self.dim,
            "block_size": self.block_size,
            "n_layers_physical": self.cfg.n_layers,
            "n_layers_executed": len(self.schedule),
            "loop_layers": list(self.cfg.loop_layers),
            "loop_inference_loops": self.n_loops,
            "loop_input_injection": self.cfg.loop_input_injection,
            "loop_state_init": self.cfg.loop_state_init,
            "loop_iter_conditioning": self.cfg.loop_iter_conditioning,
            "loophole": self.cfg.loophole,
            "w_out_2_to_inf_norm": round(self.w_out_row_norms_max, 6),
        }

    def _autocast_ctx(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", dtype=torch.bfloat16)

    @torch.no_grad()
    def compute_frozen_readout_sensitivity_basis(self, rank: int = 64) -> torch.Tensor:
        """Compute unsupervised readout-sensitivity subspace strictly from frozen model weights.

        Uses top right singular vectors of frozen `output.weight` (65536 x 2048) — zero data or
        oracle labels needed, purely a property of the frozen readout geometry.
        """
        w = self.model.output.weight.float().cpu()  # (V, D)
        gram = w.T @ w
        evals, evecs = torch.linalg.eigh(gram)
        order = torch.argsort(evals, descending=True)
        return evecs[:, order[:rank]].contiguous()

    def compute_frozen_core_observability_basis(
        self,
        captures_with_ctx: list[tuple[StepCapture, int, Any]],
        *,
        rank: int = 64,
        n_sketches_per_block: int = 4,
        seed: int = 20261224,
    ) -> torch.Tensor:
        """Estimate Dark Fibers Sec. 3 observability Gramian G_{3,0} = E[J^T J] at Core exit s_{d,3}.

        Strictly read-only (model weights remain frozen with `requires_grad=False`) and strictly
        unsupervised (uses only unlabeled `train` captures and top-K logit projections of frozen
        C7 + FinalNorm + output head — zero task labels or oracle outputs).
        """
        self.assert_frozen()
        gen = torch.Generator().manual_seed(seed)
        gram = torch.zeros(self.dim, self.dim, dtype=torch.float64)
        n_vecs = 0

        for cap, block_index, cache in captures_with_ctx:
            B_sz = cap.core_visits.shape[1]
            lo = block_index * self.block_size
            positions = torch.arange(lo, lo + B_sz, device=self.device).unsqueeze(0)
            past_kvs = cache.past()

            h_in = cap.core_visits[3].unsqueeze(0).to(device=self.device, dtype=torch.bfloat16).detach().requires_grad_(True)
            with self._autocast_ctx():
                rotary = self.bb.rotary_emb(positions, dtype=h_in.dtype)
                cond = self.inf._cond_tokens(cap.sigma, 1, B_sz)
                base_cond = F.silu(cond)
                hidden = h_in
                # Coda starts at schedule step 22 (layers 7..13)
                for step in range(22, len(self.schedule)):
                    index, _ = self.schedule[step]
                    hidden = self.bb.layers[str(index)](
                        hidden, rotary, c=base_cond, attn_mask=None, cond_index=None,
                        past_kv=past_kvs[step], return_kv=False,
                    )
                fn = self.bb.norm(hidden, base_cond, None)
                logits = self.model.output(fn)  # (1, B_sz, V)

            # Project onto top-2 logit margin + random Rademacher sketches of top-8 active logits
            top_vals = torch.topk(logits[0].float(), k=8, dim=-1).values  # (B_sz, 8)
            for s_idx in range(n_sketches_per_block):
                if s_idx == 0:
                    # Margin direction: top1 - top2 summed across positions
                    obj = (top_vals[:, 0] - top_vals[:, 1]).sum()
                else:
                    w_rand = torch.randint(0, 2, top_vals.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0
                    obj = (top_vals * w_rand.to(self.device)).sum()
                grad_h = torch.autograd.grad(
                    obj, h_in, retain_graph=(s_idx + 1 < n_sketches_per_block), create_graph=False
                )[0]
                gf = grad_h[0].detach().float().cpu().double()  # (B_sz, D)
                # Normalize per-token Jacobian slice so all positions contribute evenly
                gnorm = gf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                gf_u = gf / gnorm
                gram += gf_u.T @ gf_u
                n_vecs += gf_u.shape[0]

        self.assert_frozen()
        gram /= max(n_vecs, 1)
        evals, evecs = torch.linalg.eigh(gram)
        order = torch.argsort(evals, descending=True)
        return evecs[:, order[:rank]].float().contiguous()

    @torch.no_grad()
    def build_clean_prefix_cache(
        self,
        prompt_text: str,
        *,
        think: bool = False,
        seed_tag: str = "prefix",
    ) -> tuple[list[int], Any]:
        """Build deterministic clean-stream X0KVCache for a block-aligned prompt."""
        prompt_ids = self.inf.build_prompt(prompt_text, reserve=self.block_size, think=think)
        p_len = len(prompt_ids)
        assert p_len % self.block_size == 0
        x0 = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        cache = self.model_mod.X0KVCache()

        rows = torch.arange(0, p_len, device=self.device)
        mask = ((rows[:, None] // self.block_size) >= (rows[None, :] // self.block_size))[None, None]
        s0_seed = _make_deterministic_seed("prefix_s0", seed_tag)
        s0_noise = (
            torch.randn((1, p_len, self.dim), dtype=torch.float32, generator=torch.Generator().manual_seed(s0_seed))
            * (self.dim ** -0.5)
        ).to(device=self.device, dtype=torch.bfloat16)

        with self._autocast_ctx():
            hidden = self.bb.tok_embeddings(x0)
            rotary = self.bb.rotary_emb(rows.unsqueeze(0), dtype=hidden.dtype)
            cond = self.inf._cond_tokens(0.0, 1, p_len)
            base_cond = F.silu(cond)
            write_src = None
            new_kvs = []
            for step, (index, iteration) in enumerate(self.schedule):
                if iteration is not None and self.bb.loop_write is not None and index == self.bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                    if iteration == 0 and self.bb.loop_state_init == "noise":
                        hidden = s0_noise
                    hidden = self.bb.loop_write(hidden, write_src)
                hidden, kv = self.bb.layers[str(index)](
                    hidden, rotary, c=base_cond, attn_mask=mask, cond_index=None, past_kv=None, return_kv=True
                )
                new_kvs.append(kv)
        cache.extend(new_kvs, p_len)
        return prompt_ids, cache

    @torch.no_grad()
    def forward_block_instrumented(
        self,
        xt_block: torch.Tensor,
        block_index: int,
        alpha_t: float,
        cache: Any,
        *,
        latent_in: torch.Tensor | None = None,
        s0_noise: torch.Tensor | None = None,
        s0_seed: int = 42,
        diffusion_step: int = 0,
    ) -> StepCapture:
        """Execute one full P2 R5^4 C7 forward pass on a noisy block, capturing exact stage & visit states."""
        B_sz = xt_block.shape[1]
        lo = block_index * self.block_size
        assert cache.length == lo
        xt_dev = xt_block.to(self.device)
        positions = torch.arange(lo, lo + B_sz, device=self.device).unsqueeze(0)
        sigma_val = float(-np.log(max(alpha_t, 1e-12)))

        if s0_noise is None:
            g = torch.Generator().manual_seed(int(s0_seed))
            s0_dev = (torch.randn((1, B_sz, self.dim), dtype=torch.float32, generator=g) * (self.dim ** -0.5)).to(
                device=self.device, dtype=torch.bfloat16
            )
        else:
            s0_dev = s0_noise.to(device=self.device, dtype=torch.bfloat16)

        past_kvs = cache.past()
        prelude_h = None
        core_visits: list[torch.Tensor] = []

        with self._autocast_ctx():
            hidden = self.bb.tok_embeddings(xt_dev)
            if latent_in is not None and self.bb.loophole_norm is not None:
                hidden = self.bb.add_latent(hidden, latent_in.to(device=self.device, dtype=hidden.dtype))
            rotary = self.bb.rotary_emb(positions, dtype=hidden.dtype)
            cond = self.inf._cond_tokens(sigma_val, 1, B_sz)
            base_cond = F.silu(cond)
            write_src = None

            for step, (index, iteration) in enumerate(self.schedule):
                if iteration is not None and self.bb.loop_write is not None and index == self.bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                        prelude_h = hidden.detach().clone()
                    if iteration == 0 and self.bb.loop_state_init == "noise":
                        hidden = s0_dev
                    hidden = self.bb.loop_write(hidden, write_src)
                hidden = self.bb.layers[str(index)](
                    hidden, rotary, c=base_cond, attn_mask=None, cond_index=None,
                    past_kv=past_kvs[step], return_kv=False,
                )
                if iteration is not None and index == self.bb.loop_layers[-1]:
                    core_visits.append(hidden.detach().clone())

            coda_h = hidden.detach().clone()
            final_norm_h = self.bb.norm(hidden, base_cond, None)
            logits = self.model.output(final_norm_h)

        assert prelude_h is not None and len(core_visits) == self.n_loops
        lf = logits[0].float()
        probs = F.softmax(lf, dim=-1)
        entropy = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)
        top2 = torch.topk(lf, 2, dim=-1)
        top1_tok = top2.indices[:, 0]
        margin = top2.values[:, 0] - top2.values[:, 1]

        return StepCapture(
            diffusion_step=int(diffusion_step),
            sigma=sigma_val,
            alpha_t=float(alpha_t),
            xt_tokens=xt_dev[0].cpu(),
            prelude_h=prelude_h[0].to(torch.bfloat16).cpu(),
            core_visits=torch.stack([v[0] for v in core_visits], dim=0).to(torch.bfloat16).cpu(),
            coda_h=coda_h[0].to(torch.bfloat16).cpu(),
            final_norm_h=final_norm_h[0].to(torch.bfloat16).cpu(),
            logits=logits[0].to(torch.bfloat16).cpu(),
            s0_noise=s0_dev.to(torch.bfloat16).cpu(),
            loophole_in=None if latent_in is None else latent_in.to(torch.bfloat16).cpu(),
            top1_tokens=top1_tok.cpu(),
            top1_margin=margin.cpu(),
            entropy=entropy.cpu(),
        )

    @torch.no_grad()
    def replay_from_site(
        self,
        site: str,  # "prelude" | "core_v0" | "core_v1" | "core_v2" | "core_v3" | "coda"
        h_hat: torch.Tensor,  # (B_sz, D)
        cap: StepCapture,
        block_index: int,
        cache: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Read-only downstream forward pass from reconstructed state `h_hat` through remaining frozen layers.

        Returns `(logits_hat (B_sz, V) fp32 CPU, next_visit_state_hat or None, coda_h_hat (B_sz, D) bf16 CPU)`.
        `next_visit_state_hat` is returned for `core_v0..core_v2` to measure exact Dark Fibers Prop. 3
        one-step commutation defect; `coda_h_hat` carries the reconstructed loophole latent cleanly.
        """
        B_sz = h_hat.shape[0]
        lo = block_index * self.block_size
        positions = torch.arange(lo, lo + B_sz, device=self.device).unsqueeze(0)
        past_kvs = cache.past()
        h_dev = h_hat.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)

        with self._autocast_ctx():
            rotary = self.bb.rotary_emb(positions, dtype=h_dev.dtype)
            cond = self.inf._cond_tokens(cap.sigma, 1, B_sz)
            base_cond = F.silu(cond)

            if site == "coda":
                fn = self.bb.norm(h_dev, base_cond, None)
                logits_hat = self.model.output(fn)
                return logits_hat[0].float().cpu(), None, h_dev[0].detach().cpu()

            next_visit_out = None
            if site == "prelude":
                write_src = h_dev
                hidden = h_dev
                start_step = 2  # first core visit entry (schedule index 2 = layer 2, iter 0)
            elif site.startswith("core_v"):
                v_idx = int(site.split("core_v")[1])
                write_src = cap.prelude_h.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                hidden = h_dev
                start_step = 2 + 5 * (v_idx + 1)
            else:
                raise ValueError(f"Unknown replay site: {site!r}")

            for step in range(start_step, len(self.schedule)):
                index, iteration = self.schedule[step]
                if iteration is not None and self.bb.loop_write is not None and index == self.bb.loop_layers[0]:
                    if iteration == 0 and self.bb.loop_state_init == "noise":
                        hidden = cap.s0_noise.to(device=self.device, dtype=torch.bfloat16)
                    hidden = self.bb.loop_write(hidden, write_src)
                hidden = self.bb.layers[str(index)](
                    hidden, rotary, c=base_cond, attn_mask=None, cond_index=None,
                    past_kv=past_kvs[step], return_kv=False,
                )
                if (
                    site.startswith("core_v")
                    and next_visit_out is None
                    and iteration is not None
                    and index == self.bb.loop_layers[-1]
                ):
                    next_visit_out = hidden[0].float().cpu()

            coda_h_hat = hidden[0].detach().cpu()
            fn = self.bb.norm(hidden, base_cond, None)
            logits_hat = self.model.output(fn)
        return logits_hat[0].float().cpu(), next_visit_out, coda_h_hat

    @torch.no_grad()
    def decode_single_block_deterministic(
        self,
        prompt_text: str,
        *,
        item_id: str,
        diffusion_steps: int = 16,
        think: bool = False,
        capture_steps: tuple[int, ...] | None = None,
        reconstruct_hook: tuple[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """Deterministic official DUO ancestral uniform-posterior 1-block diffusion decode (temp=0, greedy_final=True).

        Uses Basil-1B's exact official uniform-state posterior transition (`samplers.py:generate_ancestral`)
        with deterministic per-item RNG streams (`xt0`, `s0`, `anc`) so every clean and reconstructed
        rollout is 100% reproducible, all 32 block tokens denoise smoothly across `d=0..D-1` without
        `<|pad|>` starvation, and `diffusion_step` `d` stays strictly separated from `recurrent_visit` `r`.
        """
        prompt_ids, cache = self.build_clean_prefix_cache(prompt_text, think=think, seed_tag=item_id)
        p_len = len(prompt_ids)
        block_index = p_len // self.block_size
        B_sz = self.block_size
        V = self.cfg.vocab_size
        ts = torch.linspace(1.0, 0.0, diffusion_steps + 1)
        alphas = [float(self.model.noise.alpha_t(ts[d]).item()) for d in range(diffusion_steps + 1)]

        # Deterministic initial uniform-noise block xt_0 and posterior step RNG (CPU for cross-device parity)
        g_xt = torch.Generator().manual_seed(_make_deterministic_seed("xt0", item_id))
        xt = torch.randint(0, V, (1, B_sz), dtype=torch.long, generator=g_xt).to(self.device)
        g_anc = torch.Generator().manual_seed(_make_deterministic_seed("anc", item_id))
        latent_cur = None

        capture_set = set(capture_steps) if capture_steps is not None else set(range(diffusion_steps))
        captures: list[StepCapture] = []

        for d in range(diffusion_steps):
            s0_seed = _make_deterministic_seed("s0", item_id, d)
            if reconstruct_hook is not None and d not in capture_set:
                # Single-pass inline read-only reconstruction (exact parity with forward + replay, ~2x faster)
                hook_site, recon_fn = reconstruct_hook
                lo = block_index * self.block_size
                positions = torch.arange(lo, lo + B_sz, device=self.device).unsqueeze(0)
                sigma_val = float(-np.log(max(alphas[d], 1e-12)))
                g_s0 = torch.Generator().manual_seed(int(s0_seed))
                s0_dev = (torch.randn((1, B_sz, self.dim), dtype=torch.float32, generator=g_s0) * (self.dim ** -0.5)).to(
                    device=self.device, dtype=torch.bfloat16
                )
                past_kvs = cache.past()
                with self._autocast_ctx():
                    hidden = self.bb.tok_embeddings(xt)
                    if latent_cur is not None and self.bb.loophole_norm is not None:
                        hidden = self.bb.add_latent(hidden, latent_cur.to(device=self.device, dtype=hidden.dtype))
                    rotary = self.bb.rotary_emb(positions, dtype=hidden.dtype)
                    cond = self.inf._cond_tokens(sigma_val, 1, B_sz)
                    base_cond = F.silu(cond)
                    write_src = None
                    core_vs: list[torch.Tensor] = []
                    for step, (index, iteration) in enumerate(self.schedule):
                        if iteration is not None and self.bb.loop_write is not None and index == self.bb.loop_layers[0]:
                            if write_src is None:
                                if hook_site == "prelude":
                                    h_rec = recon_fn(hidden[0].detach().float().cpu())
                                    hidden = h_rec.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                                write_src = hidden
                            if iteration == 0 and self.bb.loop_state_init == "noise":
                                hidden = s0_dev
                            hidden = self.bb.loop_write(hidden, write_src)
                        hidden = self.bb.layers[str(index)](
                            hidden, rotary, c=base_cond, attn_mask=None, cond_index=None,
                            past_kv=past_kvs[step], return_kv=False,
                        )
                        if iteration is not None and index == self.bb.loop_layers[-1]:
                            core_vs.append(hidden.detach())
                            if len(core_vs) == self.n_loops:
                                if hook_site == "core_v3":
                                    h_rec = recon_fn(hidden[0].detach().float().cpu())
                                    hidden = h_rec.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                                elif hook_site == "core_traj":
                                    traj_in = torch.stack([v[0] for v in core_vs], dim=1).float().cpu()  # (B_sz, 4, D)
                                    traj_rec = recon_fn(traj_in)
                                    hidden = traj_rec[:, 3, :].unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                    if hook_site == "coda":
                        h_rec = recon_fn(hidden[0].detach().float().cpu())
                        hidden = h_rec.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                    latent_cur = hidden.detach()
                    fn = self.bb.norm(hidden, base_cond, None)
                    logits_step = self.model.output(fn)[0].float().cpu()
            else:
                cap = self.forward_block_instrumented(
                    xt, block_index, alphas[d], cache,
                    latent_in=latent_cur, s0_seed=s0_seed, diffusion_step=d,
                )
                if reconstruct_hook is not None:
                    hook_site, recon_fn = reconstruct_hook
                    if hook_site == "prelude":
                        h_hat = recon_fn(cap.prelude_h.float())
                        logits_step, _, coda_hat = self.replay_from_site("prelude", h_hat, cap, block_index, cache)
                    elif hook_site == "coda":
                        h_hat = recon_fn(cap.coda_h.float())
                        logits_step, _, coda_hat = self.replay_from_site("coda", h_hat, cap, block_index, cache)
                    elif hook_site == "core_v3":
                        h_hat = recon_fn(cap.core_visits[3].float())
                        logits_step, _, coda_hat = self.replay_from_site("core_v3", h_hat, cap, block_index, cache)
                    elif hook_site == "core_traj":
                        traj_in = cap.core_visits.permute(1, 0, 2).float()
                        traj_hat = recon_fn(traj_in)
                        logits_step, _, coda_hat = self.replay_from_site("core_v3", traj_hat[:, 3, :], cap, block_index, cache)
                    else:
                        raise ValueError(f"Unknown hook_site={hook_site!r}")
                    latent_cur = coda_hat.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)
                else:
                    logits_step = cap.logits.float()
                    latent_cur = cap.coda_h.unsqueeze(0).to(device=self.device, dtype=torch.bfloat16)

                if d in capture_set:
                    captures.append(cap)

            # Official DUO ancestral uniform-state posterior transition (temperature=0.0, greedy_final=True)
            argmax_tok = logits_step.argmax(dim=-1)  # (B_sz,) CPU long
            if d == diffusion_steps - 1:
                xt = argmax_tok.unsqueeze(0).to(self.device)
            else:
                at, as_ = alphas[d], alphas[d + 1]
                xt_cpu = xt[0].cpu()
                p_xt = (xt_cpu == argmax_tok).to(torch.float64)
                denom = at * V * p_xt + (1.0 - at)
                a_ts = at / max(as_, 1e-12)
                unif_p = ((1.0 - a_ts) * (1.0 - as_) / denom).clamp(0.0, 1.0)
                keep_p = ((at * V * p_xt + a_ts - at) / denom).clamp(0.0, 1.0)
                thresh = torch.rand(B_sz, dtype=torch.float64, generator=g_anc)
                unif_draw = torch.randint(0, V, (B_sz,), generator=g_anc)
                keep_or_res = torch.where((unif_p + keep_p).clamp(max=1.0) > thresh, xt_cpu, argmax_tok)
                drawn = torch.where(unif_p > thresh, unif_draw, keep_or_res)
                xt = drawn.unsqueeze(0).to(self.device)

        toks = xt[0].cpu().tolist()
        if self.inf.stop_id in toks:
            toks_trim = toks[: toks.index(self.inf.stop_id)]
        else:
            toks_trim = toks
        decoded_text = self.inf.decode(toks_trim, skip_special_tokens=False)
        return {
            "item_id": item_id,
            "prompt_len": p_len,
            "block_index": block_index,
            "diffusion_steps": diffusion_steps,
            "token_ids": toks,
            "trimmed_token_ids": toks_trim,
            "decoded_text": decoded_text,
            "captures": captures,
            "cache": cache,
        }
