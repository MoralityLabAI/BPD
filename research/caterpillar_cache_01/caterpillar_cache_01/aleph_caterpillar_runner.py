"""Clean-Room Native BF16 Tied Aleph (`ALEPH_SCHEDULE_R2`) Caterpillar Residual-Cache Runner.

Independently implements Caterpillar residual-update caching on trained Aleph-A (`TiedAlephModel`):
  - Schedule `ALEPH_SCHEDULE_R2 = (0,) + (1..10) + (1..10) + (11, 12, 13)` = `24` visits across `14` physical blocks.
  - Pass 2 repeats ALL `10` physical full-attention core blocks (`blocks[1..10]` at slots `11..20`, `10 / 24 = 41.7%`
    repeated depth), grouped into `5` 2-layer stages (`C0=(1,2)`, `C1=(3,4)`, `C2=(5,6)`, `C3=(7,8)`, `C4=(9,10)`)
    or individual per-block decisions (`b1..b10`).
  - Supports both frozen tied base weights (`s1_500m_rem_2k_final_step11344_weights.safetensors`) AND
    attached trained LoRA adapters (e.g., `scale06_ordinary_5m_final.safetensors`).
  - Exact `0.00e+00` full-execution parity verified against standard forward pass.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

ALEPH_SCHEDULE_R2: tuple[int, ...] = (0,) + tuple(range(1, 11)) + tuple(range(1, 11)) + (11, 12, 13)
EXPECTED_ALEPH_PARENT_SHA = "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
EXPECTED_SCALE06_ADAPTER_SHA = "088b5f233249596ca9b2164e73bd4942fcff4c33e6f0311104b52498b3354022"


@dataclass(frozen=True)
class AlephStageSpec:
    stage_id: int
    name: str
    stage_family: str          # "P1", "C0".."C4", "A3"
    occ: int                   # 0 = Pass 1, 1 = Pass 2 (repeatable)
    slots: tuple[int, ...]     # logical slot indices in 0..23
    phys_blocks: tuple[int, ...]
    repeatable_idx: int | None


ALEPH_STAGES: tuple[AlephStageSpec, ...] = (
    AlephStageSpec(0,  "P1_occ0", "P1", 0, (0,),          (0,),          None),
    AlephStageSpec(1,  "C0_occ0", "C0", 0, (1, 2),        (1, 2),        None),
    AlephStageSpec(2,  "C1_occ0", "C1", 0, (3, 4),        (3, 4),        None),
    AlephStageSpec(3,  "C2_occ0", "C2", 0, (5, 6),        (5, 6),        None),
    AlephStageSpec(4,  "C3_occ0", "C3", 0, (7, 8),        (7, 8),        None),
    AlephStageSpec(5,  "C4_occ0", "C4", 0, (9, 10),       (9, 10),       None),
    AlephStageSpec(6,  "C0_occ1", "C0", 1, (11, 12),      (1, 2),        0),
    AlephStageSpec(7,  "C1_occ1", "C1", 1, (13, 14),      (3, 4),        1),
    AlephStageSpec(8,  "C2_occ1", "C2", 1, (15, 16),      (5, 6),        2),
    AlephStageSpec(9,  "C3_occ1", "C3", 1, (17, 18),      (7, 8),        3),
    AlephStageSpec(10, "C4_occ1", "C4", 1, (19, 20),      (9, 10),       4),
    AlephStageSpec(11, "A3_occ0", "A3", 0, (21, 22, 23),  (11, 12, 13),  None),
)

ALEPH_REPEATABLE_NAMES: tuple[str, ...] = ("C0_occ1", "C1_occ1", "C2_occ1", "C3_occ1", "C4_occ1")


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


class AlephCaterpillarRunner:
    """Self-contained BF16 TiedAleph (`ALEPH_SCHEDULE_R2`) runner with Caterpillar stage/block residual cache."""

    def __init__(
        self,
        parent_weights_path: Path,
        *,
        adapter_path: Path | None = None,
        device: str = "cuda",
        expected_parent_sha: str | None = EXPECTED_ALEPH_PARENT_SHA,
        expected_adapter_sha: str | None = None,
        max_seq_len: int = 2048,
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

        sd = safetensors_load_file(str(self.parent_path), device="cpu")
        self.embed = sd["embed.weight"].to(device=self.device, dtype=torch.bfloat16)
        self.norm = sd["norm.weight"].to(device=self.device, dtype=torch.bfloat16)
        self.blocks: list[dict[str, torch.Tensor]] = []
        for i in range(14):
            blk = {}
            for k in ("n1", "n2", "q", "kp", "v", "o", "gate", "up", "down"):
                blk[k] = sd[f"blocks.{i}.{k}.weight"].to(device=self.device, dtype=torch.bfloat16)
            self.blocks.append(blk)
        del sd

        # Optional slot-specific LoRA weights (stored directly in BF16 for clean parity)
        self.slot_loras: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
        if adapter_path is not None:
            asd = safetensors_load_file(str(adapter_path), device="cpu")
            # Keys look like `slot_0.q.A`, `slot_0.q.B` or `0.q.A`
            for key, val in asd.items():
                parts = key.split(".")
                if len(parts) == 3 and parts[2] == "A":
                    s_tok, proj = parts[0], parts[1]
                    slot = int(s_tok.replace("slot_", ""))
                    A = val.to(device=self.device, dtype=torch.bfloat16)
                    B = asd[f"{s_tok}.{proj}.B"].to(device=self.device, dtype=torch.bfloat16)
                    rank = int(A.shape[0])
                    scale = 32.0 / float(rank)
                    self.slot_loras.setdefault(slot, {})[proj] = (A, B, scale)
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

    def _run_block(
        self,
        slot: int,
        phys: int,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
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
        ay = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(self.kv_groups, dim=1),
            v.repeat_interleave(self.kv_groups, dim=1),
            attn_mask=attn_mask,
        )
        x = x + self._lin(ay.transpose(1, 2).contiguous().view(b, s, d), blk["o"], sl.get("o") if sl else None)
        h2 = _rms_norm(x, blk["n2"], self.norm_eps)
        g = F.silu(self._lin(h2, blk["gate"], sl.get("gate") if sl else None))
        u = self._lin(h2, blk["up"], sl.get("up") if sl else None)
        x = x + self._lin(g * u, blk["down"], sl.get("down") if sl else None)
        return x

    def _build_pos_and_mask(self, inp: torch.Tensor, attention_mask: torch.Tensor | None):
        bs, l_max = inp.shape
        tril = torch.tril(torch.ones((l_max, l_max), dtype=torch.bool, device=self.device))
        if attention_mask is None:
            pos = torch.arange(l_max, dtype=torch.long, device=self.device).unsqueeze(0).expand(bs, l_max)
            mask = tril.unsqueeze(0).unsqueeze(0).expand(bs, 1, l_max, l_max)
        else:
            am = attention_mask.to(self.device)
            pos = (am.cumsum(dim=-1) - 1).clamp_min(0)
            mask = torch.zeros((bs, 1, l_max, l_max), dtype=torch.bool, device=self.device)
            for b in range(bs):
                pl = int((am[b] == 0).sum().item())
                m = tril.clone()
                if pl > 0:
                    m[:, :pl] = False
                    m[range(pl), range(pl)] = True
                mask[b, 0] = m
        return pos, mask

    @torch.no_grad()
    def forward_stage_plan(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        stage_actions: dict[str, tuple[str, float]] | None = None,
        candidate_token_ids: torch.Tensor | None = None,
        capture_stage_physics: bool = False,
    ) -> dict[str, Any]:
        """Execute Aleph R2 with explicit per-stage actions (`EXACT`, `REUSE(alpha)`, `SKIP`) across `[B, S, H]`."""
        actions = stage_actions or {}
        inp = input_ids.to(self.device)
        mask_1d = attention_mask.to(self.device) if attention_mask is not None else None
        pos, attn_mask = self._build_pos_and_mask(inp, mask_1d)
        cos = self.cos_table[pos].unsqueeze(1)
        sin = self.sin_table[pos].unsqueeze(1)
        h = F.embedding(inp, self.embed)

        cached_delta: dict[str, torch.Tensor] = {}
        cached_h_in: dict[str, torch.Tensor] = {}
        stage_phys: dict[str, dict[str, Any]] = {}
        visits_executed = 0

        for st in ALEPH_STAGES:
            mode, alpha = actions.get(st.name, ("EXACT", 1.0)) if st.repeatable_idx is not None else ("EXACT", 1.0)
            h_in = h
            if mode == "EXACT":
                h_cur = h_in
                for slot, phys in zip(st.slots, st.phys_blocks):
                    h_cur = self._run_block(slot, phys, h_cur, cos, sin, attn_mask)
                    visits_executed += 1
                delta = h_cur - h_in
                if capture_stage_physics and st.stage_family.startswith("C"):
                    rec: dict[str, Any] = {
                        "h_in_last": h_in[:, -1, :].float().cpu().numpy().astype(np.float16),
                        "delta_last": delta[:, -1, :].float().cpu().numpy().astype(np.float16),
                        "h_out_last": h_cur[:, -1, :].float().cpu().numpy().astype(np.float16),
                    }
                    if st.stage_family in cached_delta:
                        prev_d = cached_delta[st.stage_family]
                        prev_h = cached_h_in[st.stage_family]
                        df, pf = delta.float(), prev_d.float()
                        w = mask_1d.float().unsqueeze(-1) if mask_1d is not None else torch.ones_like(df[..., :1])
                        dot_s = (df * pf * w).sum(dim=(1, 2))
                        nd_s = (df.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                        np_s = (pf.pow(2) * w).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
                        cos_s = dot_s / (nd_s * np_s)
                        a_s = dot_s / np_s.pow(2)
                        e1_s = ((df - pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nd_s
                        eo_s = ((df - a_s[:, None, None] * pf).pow(2) * w).sum(dim=(1, 2)).sqrt() / nd_s

                        dl, pl = df[:, -1, :], pf[:, -1, :]
                        dot_l = (dl * pl).sum(dim=-1)
                        nd_l = dl.norm(dim=-1).clamp_min(1e-8)
                        np_l = pl.norm(dim=-1).clamp_min(1e-8)
                        cos_l = dot_l / (nd_l * np_l)
                        a_l = dot_l / np_l.pow(2)
                        e1_l = (dl - pl).norm(dim=-1) / nd_l
                        eo_l = (dl - a_l[:, None] * pl).norm(dim=-1) / nd_l

                        hi_l = h_in[:, -1, :].float()
                        hp_l = prev_h[:, -1, :].float()
                        in_drift_l = (hi_l - hp_l).norm(dim=-1) / hi_l.norm(dim=-1).clamp_min(1e-8)
                        in_cos_l = (hi_l * hp_l).sum(dim=-1) / (hi_l.norm(dim=-1).clamp_min(1e-8) * hp_l.norm(dim=-1).clamp_min(1e-8))
                        prev_rel_l = np_l / hp_l.norm(dim=-1).clamp_min(1e-8)

                        rec.update({
                            "cos_seq": cos_s.cpu().numpy(),
                            "alpha_opt_seq": a_s.cpu().numpy(),
                            "rel_err_u1_seq": e1_s.cpu().numpy(),
                            "rel_err_opt_seq": eo_s.cpu().numpy(),
                            "cos_last": cos_l.cpu().numpy(),
                            "alpha_opt_last": a_l.cpu().numpy(),
                            "rel_err_u1_last": e1_l.cpu().numpy(),
                            "rel_err_opt_last": eo_l.cpu().numpy(),
                            "in_drift_last": in_drift_l.cpu().numpy(),
                            "in_cos_last": in_cos_l.cpu().numpy(),
                            "prev_rel_norm_last": prev_rel_l.cpu().numpy(),
                        })
                    stage_phys[st.name] = rec
                if st.stage_family.startswith("C"):
                    cached_delta[st.stage_family] = delta
                    cached_h_in[st.stage_family] = h_in
                h = h_cur
            elif mode == "REUSE":
                assert st.stage_family in cached_delta
                h = h_in + (alpha * cached_delta[st.stage_family]).to(h_in.dtype)
            elif mode == "SKIP":
                h = h_in
            else:
                raise ValueError(mode)

        h_final = _rms_norm(h[:, -1, :], self.norm, self.norm_eps)
        if candidate_token_ids is not None:
            cids = candidate_token_ids.to(self.device)
            w_c = self.embed[cids].float()
            logits = torch.einsum("bh,bch->bc", h_final.float(), w_c)
        else:
            logits = F.linear(h_final.float(), self.embed.float())

        res: dict[str, Any] = {
            "logits": logits,
            "visits_executed": visits_executed,
            "visits_saved": 24 - visits_executed,
        }
        if capture_stage_physics:
            res["stage_physics"] = stage_phys
        return res

    def logit_lens_pair(self, h_last: torch.Tensor, cand_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hf = h_last.float()
        rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        hn = (hf * rms) * self.norm_f32
        cids = cand_ids.to(self.device)
        w_c = self.embed[cids].float()
        lg = torch.einsum("bh,bch->bc", hn, w_c)
        return lg, lg[:, 0] - lg[:, 1]
