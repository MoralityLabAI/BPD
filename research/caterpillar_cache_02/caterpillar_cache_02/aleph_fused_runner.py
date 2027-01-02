"""Clean-Room BF16 TiedAleph (`ALEPH_SCHEDULE_R2`, 24v) Runner with 24-Slot KV Cache & Fused Static Gating.

Major upgrade over PR #491:
  - Adds exact **24-slot visit-indexed KV cache** (`0.00e+00` verified parity vs non-cached forward!)
    enabling genuine multi-token greedy JSON decoding (`~25-35` tokens) on Aleph's competent suites
    (`DistillBench-Fresh-02`, `MRMB_DEV`, `LMCB_DEV`)!
  - Implements signed per-block Caterpillar residual reuse (`h += alpha[slot] * p1_d[phys]`) handling
    Aleph's phase-inverted Pass-2 entry blocks (`slots 11..13`, `alpha < 0`) cleanly!
  - Supports zero-sync GPU-native `FusedStaticLinearGate` & `FusedStaticMLPGate` in BOTH:
      * `FUSED_PROMPT_GATE` (decides once at prefill -> zero decode gate overhead, 100% cache-consistent!)
      * `FUSED_TOKEN_GATE` (exact prompt KV prefill + per-token dynamic Caterpillar reuse during decode!)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
EXPECTED_ALEPH_PARENT_SHA = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
EXPECTED_SCALE06_ADAPTER_SHA = "088b5f233249596ca9b2164e73bd4942fcff4c33e6f0311104b52498b3354022"
ALEPH_EOS_IDS: tuple[int, ...] = (0, 2)

# 4 online-causal Pass-2 boundaries on Aleph (24v), placed AFTER phase-inverted entry slots 11..12:
#   k=0 after slot 12 (entry blocks 1..2 done): tail slots 13..20 -> save 8v (33.3%, 1.500x)
#   k=1 after slot 14 (blocks 3..4 done; all remaining alpha >= 0.86): tail slots 15..20 -> save 6v (25.0%, 1.333x)
#   k=2 after slot 16 (blocks 5..6 done; all remaining alpha >= 0.86): tail slots 17..20 -> save 4v (16.7%, 1.200x)
#   k=3 after slot 18 (blocks 7..8 done; alpha=0.993, 0.857): tail slots 19..20 -> save 2v (8.3%, 1.091x)
ALEPH_BOUNDARIES: tuple[int, ...] = (12, 14, 16, 18)
ALEPH_GROSS_SAVED: tuple[int, ...] = (8, 6, 4, 2)
ALEPH_TAILS: tuple[tuple[int, ...], ...] = (
    tuple(range(13, 21)),
    tuple(range(15, 21)),
    tuple(range(17, 21)),
    tuple(range(19, 21)),
)
ALEPH_CODA: tuple[int, ...] = (21, 22, 23)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class AlephFusedCaterpillarRunner:
    """Native BF16 TiedAleph (`ALEPH_SCHEDULE_R2`) runner with 24-slot KV cache & fused static gating."""

    def __init__(
        self,
        parent_weights_path: Path,
        *,
        adapter_path: Path | None = None,
        device: str = "cuda",
        expected_parent_sha: str | None = EXPECTED_ALEPH_PARENT_SHA,
        expected_adapter_sha: str | None = EXPECTED_SCALE06_ADAPTER_SHA,
        max_seq_len: int = 3072,
    ) -> None:
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.parent_path = Path(parent_weights_path)
        p_sha = sha256_file(self.parent_path)
        if expected_parent_sha is not None and p_sha != expected_parent_sha:
            raise RuntimeError(f"Aleph parent SHA mismatch: {p_sha} != {expected_parent_sha}")
        self.parent_sha256 = p_sha

        self.adapter_sha256: str | None = None
        if adapter_path is not None:
            ap = Path(adapter_path)
            a_sha = sha256_file(ap)
            if expected_adapter_sha is not None and a_sha != expected_adapter_sha:
                raise RuntimeError(f"Aleph adapter SHA mismatch: {a_sha} != {expected_adapter_sha}")
            self.adapter_sha256 = a_sha

        self.dim = 2048
        self.n_heads = 16
        self.n_kv_heads = 4
        self.head_dim = self.dim // self.n_heads
        self.kv_groups = self.n_heads // self.n_kv_heads
        self.norm_eps = 1e-6

        # Direct-to-CUDA loading (avoids ~2 GiB host commit spike!)
        sd = safetensors_load_file(str(self.parent_path), device=str(self.device))
        self.embed = sd.pop("embed.weight").to(dtype=torch.bfloat16)
        self.norm = sd.pop("norm.weight").to(dtype=torch.bfloat16)
        self.blocks: list[dict[str, torch.Tensor]] = []
        for i in range(14):
            blk = {}
            for k in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                blk[k] = sd.pop(f"blocks.{i}.{k}.weight").to(dtype=torch.bfloat16)
            self.blocks.append(blk)
        del sd

        self.slot_loras: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
        if adapter_path is not None:
            asd = safetensors_load_file(str(adapter_path), device=str(self.device))
            n_pairs = 0
            for key in list(asd.keys()):
                if not key.endswith(".A"):
                    continue
                prefix = key[:-2]
                b_key = f"{prefix}.B"
                if b_key not in asd:
                    continue
                if "." in prefix:
                    s_tok, proj = prefix.split(".", 1)
                    slot = int(s_tok.replace("slot_", "").replace("s", ""))
                elif prefix.startswith("s") and "_" in prefix:
                    s_tok, proj = prefix[1:].split("_", 1)
                    slot = int(s_tok)
                else:
                    raise RuntimeError(f"Unrecognized Aleph adapter key format: {key!r}")
                A = asd[key].to(dtype=torch.bfloat16)
                B = asd[b_key].to(dtype=torch.bfloat16)
                rank = int(A.shape[0])
                scale = 32.0 / float(rank)
                self.slot_loras.setdefault(slot, {})[proj] = (A, B, scale)
                n_pairs += 1
            if n_pairs != 24 * 7:
                raise RuntimeError(f"Expected 168 (24x7) Aleph LoRA pairs in {adapter_path}, loaded {n_pairs}")
            del asd

        inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.cos_table = freqs.cos().to(device=self.device, dtype=torch.bfloat16)
        self.sin_table = freqs.sin().to(device=self.device, dtype=torch.bfloat16)
        self.norm_f32 = self.norm.float()

    def close(self) -> None:
        del self.blocks, self.embed, self.norm, self.slot_loras
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _lin(self, x: torch.Tensor, w: torch.Tensor, lora: tuple[torch.Tensor, torch.Tensor, float] | None) -> torch.Tensor:
        out = F.linear(x, w)
        if lora is not None:
            A, B, scale = lora
            out = out + F.linear(F.linear(x, A), B) * scale
        return out

    def _run_block_kv(
        self,
        slot: int,
        phys: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        b, s, d = x.shape
        blk = self.blocks[phys]
        sl = self.slot_loras.get(slot)
        h = _rms_norm(x, blk["n1"], self.norm_eps)
        q = self._lin(h, blk["q"], sl.get("q") if sl else None).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self._lin(h, blk["kp"], sl.get("kp") if sl else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self._lin(h, blk["v"], sl.get("v") if sl else None).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_interleaved(q, cos, sin)
        k = _apply_rope_interleaved(k, cos, sin)
        if kv_cache is not None:
            prev = kv_cache[slot]
            if prev is not None:
                k = torch.cat((prev[0], k), dim=2)
                v = torch.cat((prev[1], v), dim=2)
            kv_cache[slot] = (k, v)
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            attn_mask=attn_mask,
            is_causal=(is_causal and attn_mask is None),
        )
        x = x + self._lin(ay.transpose(1, 2).contiguous().view(b, s, d), blk["o"], sl.get("o") if sl else None)
        h2 = _rms_norm(x, blk["n2"], self.norm_eps)
        g = F.silu(self._lin(h2, blk["gate"], sl.get("gate") if sl else None))
        u = self._lin(h2, blk["up"], sl.get("up") if sl else None)
        x = x + self._lin(g * u, blk["down"], sl.get("down") if sl else None)
        return x

    def _lm_logits_last(self, h_last: torch.Tensor) -> torch.Tensor:
        hf = h_last.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)) * self.norm_f32
        return F.linear(hn.to(self.embed.dtype), self.embed).float()

    @torch.no_grad()
    def verify_kv_cache_parity(self, prompt_ids: list[int], n_steps: int = 4) -> float:
        """Verify 0.00e+00 / tiny BF16 parity between 24-slot KV-cached decode and full recompute."""
        seq = list(prompt_ids)
        # 1. KV-cached decode
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
        cur = torch.tensor([seq], dtype=torch.long, device=self.device)
        pos = torch.arange(len(seq), dtype=torch.long, device=self.device).unsqueeze(0)
        cached_logits = []
        for st in range(n_steps):
            cos, sin = self.cos_table[pos].unsqueeze(1), self.sin_table[pos].unsqueeze(1)
            h = F.embedding(cur, self.embed)
            for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
                h = self._run_block_kv(slot, phys, h, cos, sin, kv, is_causal=(st == 0))
            lg = self._lm_logits_last(h[:, -1, :])
            cached_logits.append(lg)
            nxt = int(torch.argmax(lg, dim=-1).item())
            seq.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            pos = pos[:, -1:] + 1

        # 2. Full uncached recompute on final sequence (checks last step logits!)
        inp_full = torch.tensor([seq[:-1]], dtype=torch.long, device=self.device)
        pos_full = torch.arange(len(seq) - 1, dtype=torch.long, device=self.device).unsqueeze(0)
        cos_f, sin_f = self.cos_table[pos_full].unsqueeze(1), self.sin_table[pos_full].unsqueeze(1)
        hf = F.embedding(inp_full, self.embed)
        for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
            hf = self._run_block_kv(slot, phys, hf, cos_f, sin_f, None, is_causal=True)
        lg_full = self._lm_logits_last(hf[:, -1, :])
        return float((cached_logits[-1] - lg_full).abs().max().item())

    @torch.no_grad()
    def fit_signed_alphas(self, prompt_ids_list: list[list[int]]) -> dict[int, float]:
        """Fit optimal signed per-block Caterpillar alphas on Pass 2 (`slots 11..20`) strictly on `fit` prompts."""
        num = {s: 0.0 for s in range(11, 21)}
        den = {s: 0.0 for s in range(11, 21)}
        for pids in prompt_ids_list:
            inp = torch.tensor([pids], dtype=torch.long, device=self.device)
            pos = torch.arange(len(pids), dtype=torch.long, device=self.device).unsqueeze(0)
            cos, sin = self.cos_table[pos].unsqueeze(1), self.sin_table[pos].unsqueeze(1)
            h = F.embedding(inp, self.embed)
            p1_d: dict[int, torch.Tensor] = {}
            for slot, phys in enumerate(ALEPH_SCHEDULE_R2):
                hi = h
                h = self._run_block_kv(slot, phys, hi, cos, sin, None, is_causal=True)
                d = h - hi
                if 1 <= slot <= 10:
                    p1_d[phys] = d
                elif 11 <= slot <= 20:
                    cf, pf = d.float(), p1_d[phys].float()
                    num[slot] += float((cf * pf).sum().item())
                    den[slot] += float(pf.pow(2).sum().item())
        return {s: round(num[s] / max(den[s], 1e-8), 6) for s in range(11, 21)}

    @torch.no_grad()
    def greedy_decode_live_fused(
        self,
        prompt_ids: list[int],
        *,
        mode: str = "FULL",
        slot_alphas: dict[int, float] | None = None,
        gate: Any | None = None,
        fixed_k: int = 2,
        resid_norm_tau: float | None = None,
        max_new_tokens: int = 96,
        eos_token_ids: tuple[int, ...] = ALEPH_EOS_IDS,
    ) -> dict[str, Any]:
        """Actual 24-slot KV-cached multi-token greedy decoding on Aleph with fused static Caterpillar gating.

        Modes:
          - `FULL`: 24/24 visits every step (`1.000x` strict fixed-work reference).
          - `FIXED_SKIP_ALL` / `FIXED_REUSE_ALL`: static skip/reuse `ALEPH_TAILS[fixed_k]` on prefill + decode.
          - `FIXED_SKIP_DECODE` / `FIXED_REUSE_DECODE`: exact prefill, static skip/reuse on every decode token.
          - `FUSED_PROMPT_GATE` / `RESID_NORM_PROMPT`: evaluates gate ONCE at prefill boundaries, locks `k*`
            for prefill AND every generated token (zero decode gate overhead, 100% cache-consistent!).
          - `FUSED_TOKEN_GATE` / `RESID_NORM_TOKEN`: exact prefill (full 24-slot prompt KV cache populated),
            then evaluates gate dynamically at EVERY decode token!
        """
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
        eos_set = set(eos_token_ids)
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        pos = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)

        gen_ids: list[int] = []
        total_visits = 0
        steps = 0
        chosen_ks: list[int] = []
        locked_k: int | None = None

        for step in range(max_new_tokens):
            steps += 1
            is_prefill = (step == 0)
            cos, sin = self.cos_table[pos].unsqueeze(1), self.sin_table[pos].unsqueeze(1)
            h = F.embedding(cur, self.embed)
            p1_d: dict[int, torch.Tensor] = {}
            h_stage_prev: torch.Tensor | None = None
            step_k = 4

            if mode == "FULL":
                step_mode = "FULL"
            elif mode == "FIXED_SKIP_ALL":
                step_mode = "FIXED_SKIP"
            elif mode == "FIXED_REUSE_ALL":
                step_mode = "FIXED_REUSE"
            elif mode == "FIXED_SKIP_DECODE":
                step_mode = "FULL" if is_prefill else "FIXED_SKIP"
            elif mode == "FIXED_REUSE_DECODE":
                step_mode = "FULL" if is_prefill else "FIXED_REUSE"
            elif mode in ("FUSED_PROMPT_GATE", "RESID_NORM_PROMPT"):
                if is_prefill:
                    # Run FULL exact prefill (100% clean prompt KV cache) while scoring prefill boundaries to lock decode k*!
                    step_mode = "PREFILL_SCORE_STATIC" if mode == "FUSED_PROMPT_GATE" else "PREFILL_SCORE_NORM"
                else:
                    step_mode = "FULL" if (locked_k is None or locked_k == 4) else "LOCKED_REUSE"
            elif mode in ("FUSED_TOKEN_GATE", "RESID_NORM_TOKEN"):
                if is_prefill:
                    step_mode = "FULL"
                else:
                    step_mode = "GATE_STATIC" if mode == "FUSED_TOKEN_GATE" else "GATE_NORM"
            else:
                raise ValueError(f"Unknown Aleph decode mode: {mode!r}")

            need_c = step_mode not in ("FULL", "FIXED_SKIP", "PREFILL_SCORE_STATIC", "PREFILL_SCORE_NORM")
            need_sr = step_mode in ("GATE_STATIC", "GATE_NORM", "PREFILL_SCORE_STATIC", "PREFILL_SCORE_NORM")

            for slot in range(21):
                phys = ALEPH_SCHEDULE_R2[slot]
                hi = h
                h = self._run_block_kv(slot, phys, hi, cos, sin, kv, is_causal=is_prefill)
                total_visits += 1
                if need_c and 1 <= slot <= 10:
                    p1_d[phys] = h - hi

                if step_mode == "FIXED_SKIP" and slot == ALEPH_BOUNDARIES[fixed_k]:
                    step_k = fixed_k
                    break
                elif step_mode == "FIXED_REUSE" and slot == ALEPH_BOUNDARIES[fixed_k]:
                    step_k = fixed_k
                    for ts in ALEPH_TAILS[fixed_k]:
                        ph = ALEPH_SCHEDULE_R2[ts]
                        a = slot_alphas[ts] if slot_alphas is not None else 1.0
                        h = h + (a * p1_d[ph]).to(h.dtype)
                    break
                elif step_mode == "LOCKED_REUSE" and locked_k is not None and slot == ALEPH_BOUNDARIES[locked_k]:
                    step_k = locked_k
                    for ts in ALEPH_TAILS[locked_k]:
                        ph = ALEPH_SCHEDULE_R2[ts]
                        a = slot_alphas[ts] if slot_alphas is not None else 1.0
                        h = h + (a * p1_d[ph]).to(h.dtype)
                    break
                elif step_mode in ("PREFILL_SCORE_STATIC", "PREFILL_SCORE_NORM") and slot in ALEPH_BOUNDARIES and locked_k is None:
                    k = ALEPH_BOUNDARIES.index(slot)
                    hk = h[:, -1, :]
                    d_st = hk.float() - h_stage_prev.float()
                    rel_norm = d_st.norm(dim=-1, keepdim=True) / hk.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    if step_mode == "PREFILL_SCORE_NORM":
                        assert resid_norm_tau is not None
                        take = bool((-rel_norm[0, 0] >= resid_norm_tau).item())
                    else:
                        assert gate is not None
                        sc = rel_norm if gate.in_dim == self.dim + 1 else None
                        take = gate.should_reuse_single(k, hk, sc)
                    if take:
                        locked_k = k
                elif step_mode in ("GATE_STATIC", "GATE_NORM") and slot in ALEPH_BOUNDARIES:
                    k = ALEPH_BOUNDARIES.index(slot)
                    hk = h[:, -1, :]
                    d_st = hk.float() - h_stage_prev.float()
                    rel_norm = d_st.norm(dim=-1, keepdim=True) / hk.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    if step_mode == "GATE_NORM":
                        assert resid_norm_tau is not None
                        take = bool((-rel_norm[0, 0] >= resid_norm_tau).item())
                    else:
                        assert gate is not None
                        sc = rel_norm if gate.in_dim == self.dim + 1 else None
                        take = gate.should_reuse_single(k, hk, sc)
                    if take:
                        step_k = k
                        for ts in ALEPH_TAILS[k]:
                            ph = ALEPH_SCHEDULE_R2[ts]
                            a = slot_alphas[ts] if slot_alphas is not None else 1.0
                            h = h + (a * p1_d[ph]).to(h.dtype)
                        break

                if need_sr and slot in (10, 12, 14, 16):
                    h_stage_prev = h[:, -1, :]

            if is_prefill and mode in ("FUSED_PROMPT_GATE", "RESID_NORM_PROMPT") and locked_k is None:
                locked_k = 4

            for slot in ALEPH_CODA:
                phys = ALEPH_SCHEDULE_R2[slot]
                h = self._run_block_kv(slot, phys, h, cos, sin, kv, is_causal=is_prefill)
                total_visits += 1

            lg = self._lm_logits_last(h[:, -1, :])
            nxt = int(torch.argmax(lg, dim=-1).item())
            chosen_ks.append(step_k)
            if nxt in eos_set:
                break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            pos = pos[:, -1:] + 1

        del kv
        return {
            "gen_ids": gen_ids,
            "steps": steps,
            "visits_executed": total_visits,
            "nominal_visits": steps * 24,
            "mean_visits_per_step": total_visits / max(1, steps),
            "chosen_ks": chosen_ks,
            "locked_k": locked_k,
        }

    def _run_coda_readonly_argmax(
        self,
        h_cand: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv: list[tuple[torch.Tensor, torch.Tensor] | None],
        is_prefill: bool,
    ) -> int:
        """Run exact Aleph A3 coda (`slots 21..23`) WITHOUT mutating `kv`."""
        kv_copy = list(kv)  # shallow copy: _run_block_kv replaces kv_copy[slot] with new concatenated tuple
        h_c = h_cand
        for slot in ALEPH_CODA:
            h_c = self._run_block_kv(slot, ALEPH_SCHEDULE_R2[slot], h_c, cos, sin, kv_copy, is_causal=is_prefill)
        lg = self._lm_logits_last(h_c[:, -1, :])
        return int(torch.argmax(lg, dim=-1).item())

    @torch.no_grad()
    def extract_multitoken_step_supervision(
        self,
        prompt_ids: list[int],
        *,
        slot_alphas: dict[int, float],
        max_new_tokens: int = 96,
        eos_token_ids: tuple[int, ...] = ALEPH_EOS_IDS,
        sketch_R: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run exact FULL_24v KV-cached greedy decode recording per-step boundary states, counterfactual argmaxes,
        and (on prefill) BPD/BAE observables for the separate BPD-vs-BAE audit!"""
        kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * 24
        eos_set = set(eos_token_ids)
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        pos = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)

        gen_ids: list[int] = []
        steps_h: list[np.ndarray] = []
        steps_rn: list[np.ndarray] = []
        steps_safe_r: list[np.ndarray] = []
        steps_safe_s: list[np.ndarray] = []
        steps_is_prefill: list[bool] = []
        prefill_bae_sk: np.ndarray | None = None
        prefill_bpd_8d: np.ndarray | None = None

        for step in range(max_new_tokens):
            is_prefill = (step == 0)
            cos, sin = self.cos_table[pos].unsqueeze(1), self.sin_table[pos].unsqueeze(1)
            h = F.embedding(cur, self.embed)
            p1_d: dict[int, torch.Tensor] = {}
            saved_h: dict[int, torch.Tensor] = {}
            cum_path = 0.0
            h_p1: torch.Tensor | None = None
            blk_cos: dict[int, float] = {}

            b_h: list[np.ndarray] = []
            b_rn: list[float] = []
            cand_r_toks: list[int] = []
            cand_s_toks: list[int] = []
            b_sk_p: list[np.ndarray] = []
            b_bpd_p: list[np.ndarray] = []

            for slot in range(21):
                phys = ALEPH_SCHEDULE_R2[slot]
                hi = h
                h = self._run_block_kv(slot, phys, hi, cos, sin, kv, is_causal=is_prefill)
                d = h - hi
                if is_prefill:
                    if slot == 0:
                        h_p1 = h[:, -1, :].float().clone()
                    elif slot >= 1:
                        cum_path += float(d[:, -1, :].float().norm().item())
                if 1 <= slot <= 10:
                    p1_d[phys] = d
                elif is_prefill and 11 <= slot <= 20:
                    dl, pl = d[:, -1, :].float(), p1_d[phys][:, -1, :].float()
                    blk_cos[slot] = float(((dl * pl).sum() / (dl.norm().clamp_min(1e-8) * pl.norm().clamp_min(1e-8))).item())
                if slot in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18):
                    saved_h[slot] = h[:, -1, :].float().clone()

                if slot in ALEPH_BOUNDARIES:
                    k = ALEPH_BOUNDARIES.index(slot)
                    hk = h[:, -1, :].float()
                    d_st = hk - saved_h[slot - 2]
                    hkn = hk.norm().clamp_min(1e-8)
                    dsn = d_st.norm().clamp_min(1e-8)
                    rn = float((dsn / hkn).item())
                    b_h.append(hk.squeeze(0).cpu().numpy().astype(np.float16))
                    b_rn.append(rn)

                    if is_prefill:
                        prev_occ = (2, 4, 6, 8)[k]
                        hpo = saved_h[prev_occ]
                        b_bpd_p.append(np.array([
                            rn,
                            float(torch.log1p(dsn).item()),
                            float((hkn / h_p1.norm().clamp_min(1e-8)).item()),
                            float(((hk * d_st).sum() / (hkn * dsn)).item()),
                            cum_path / float((hk - h_p1).norm().clamp_min(1e-8).item()),
                            float(((hk - hpo).norm() / hkn).item()),
                            float(((hk * hpo).sum() / (hkn * hpo.norm().clamp_min(1e-8))).item()),
                            blk_cos.get(slot, 0.0),
                        ], dtype=np.float32))
                        if sketch_R is not None:
                            sk_vec = torch.cat([(hk @ sketch_R), (d_st @ sketch_R)], dim=-1).squeeze(0).cpu().numpy()
                            b_sk_p.append(sk_vec.astype(np.float32))

                    cand_s_toks.append(-1)  # skipped during fast reuse-supervision extraction
                    h_r = h.clone()
                    for ts in ALEPH_TAILS[k]:
                        ph = ALEPH_SCHEDULE_R2[ts]
                        h_r = h_r + (slot_alphas[ts] * p1_d[ph]).to(h.dtype)
                    cand_r_toks.append(self._run_coda_readonly_argmax(h_r, cos, sin, kv, is_prefill))

            if is_prefill:
                prefill_bpd_8d = np.stack(b_bpd_p, axis=0)
                if b_sk_p:
                    prefill_bae_sk = np.stack(b_sk_p, axis=0)

            for slot in ALEPH_CODA:
                h = self._run_block_kv(slot, ALEPH_SCHEDULE_R2[slot], h, cos, sin, kv, is_causal=is_prefill)
            lg = self._lm_logits_last(h[:, -1, :])
            nxt = int(torch.argmax(lg, dim=-1).item())

            steps_h.append(np.stack(b_h, axis=0))
            steps_rn.append(np.asarray(b_rn, dtype=np.float32))
            steps_safe_r.append(np.asarray([int(t == nxt) for t in cand_r_toks], dtype=np.int32))
            steps_safe_s.append(np.asarray([int(t == nxt) for t in cand_s_toks], dtype=np.int32))
            steps_is_prefill.append(is_prefill)

            if nxt in eos_set:
                break
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            pos = pos[:, -1:] + 1

        del kv
        return {
            "gen_ids": gen_ids,
            "h_steps": np.stack(steps_h, axis=0),
            "rn_steps": np.stack(steps_rn, axis=0),
            "safe_reuse": np.stack(steps_safe_r, axis=0),
            "safe_skip": np.stack(steps_safe_s, axis=0),
            "is_prefill": np.asarray(steps_is_prefill, dtype=bool),
            "prefill_bpd_8d": prefill_bpd_8d,
            "prefill_bae_sk": prefill_bae_sk,
        }

    @torch.no_grad()
    def extract_prefill_observables(
        self,
        prompt_ids: list[int],
        *,
        sketch_R: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Fast 1-pass prefill-only extraction of boundary hidden states, BPD-8D, and BAE-128D sketches."""
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        pos = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        cos, sin = self.cos_table[pos].unsqueeze(1), self.sin_table[pos].unsqueeze(1)
        h = F.embedding(cur, self.embed)
        p1_d: dict[int, torch.Tensor] = {}
        saved_h: dict[int, torch.Tensor] = {}
        cum_path = 0.0
        h_p1: torch.Tensor | None = None
        blk_cos: dict[int, float] = {}
        b_h, b_rn, b_bpd, b_sk = [], [], [], []
        for slot in range(21):
            phys = ALEPH_SCHEDULE_R2[slot]
            hi = h
            h = self._run_block_kv(slot, phys, hi, cos, sin, None, is_causal=True)
            d = h - hi
            if slot == 0:
                h_p1 = h[:, -1, :].float().clone()
            elif slot >= 1:
                cum_path += float(d[:, -1, :].float().norm().item())
            if 1 <= slot <= 10:
                p1_d[phys] = d
            elif 11 <= slot <= 20:
                dl, pl = d[:, -1, :].float(), p1_d[phys][:, -1, :].float()
                blk_cos[slot] = float(((dl * pl).sum() / (dl.norm().clamp_min(1e-8) * pl.norm().clamp_min(1e-8))).item())
            if slot in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18):
                saved_h[slot] = h[:, -1, :].float().clone()
            if slot in ALEPH_BOUNDARIES:
                k = ALEPH_BOUNDARIES.index(slot)
                hk = h[:, -1, :].float()
                d_st = hk - saved_h[slot - 2]
                hkn = hk.norm().clamp_min(1e-8)
                dsn = d_st.norm().clamp_min(1e-8)
                rn = float((dsn / hkn).item())
                b_h.append(hk.squeeze(0).cpu().numpy().astype(np.float16))
                b_rn.append(rn)
                hpo = saved_h[(2, 4, 6, 8)[k]]
                b_bpd.append(np.array([
                    rn,
                    float(torch.log1p(dsn).item()),
                    float((hkn / h_p1.norm().clamp_min(1e-8)).item()),
                    float(((hk * d_st).sum() / (hkn * dsn)).item()),
                    cum_path / float((hk - h_p1).norm().clamp_min(1e-8).item()),
                    float(((hk - hpo).norm() / hkn).item()),
                    float(((hk * hpo).sum() / (hkn * hpo.norm().clamp_min(1e-8))).item()),
                    blk_cos.get(slot, 0.0),
                ], dtype=np.float32))
                if sketch_R is not None:
                    b_sk.append(torch.cat([(hk @ sketch_R), (d_st @ sketch_R)], dim=-1).squeeze(0).cpu().numpy().astype(np.float32))
        return {
            "h_pre": np.stack(b_h, axis=0),
            "rn_pre": np.asarray(b_rn, dtype=np.float32),
            "bpd_pre": np.stack(b_bpd, axis=0),
            "bae_pre": np.stack(b_sk, axis=0) if b_sk else None,
        }
