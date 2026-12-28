"""CPU Unit Tests for NB-EBR-GRAFT-01 (Coupled Inter-Pass EBR Re-Architecture on Nanbeige 4.3).

All core tests run 100% offline on CPU using a faithful `MicroNanbeigeForCausalLM` matching
Nanbeige 4.3's exact 2-loop shared-stack contract (`num_loops=2`, `skip_loop_final_norm=False`,
per-loop KV cache `0..L-1` vs `L..2L-1`, `logits_to_keep`), plus an automatic parity test against
real HF `NanbeigeForCausalLM` when local model config is present.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.nb_ebr_graft_01.src.graft_dataset import (
    EXPECTED_SEALED_CONFIRM_SHA256,
    RETENTION_CANARY_40,
    load_stagecraft_graft_splits,
)
from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (
    CausalScalarEnergyNet,
    CoupledNanbeige43Graft,
    InterPassEBRModule,
    OrdinaryInterPassMLP,
    build_graft_module,
    compute_ebr_graft_loss,
)


class _SimpleLoopKVCache:
    """Minimal per-loop KV cache mirroring HF DynamicCache indexed by `cache_layer_idx`."""

    def __init__(self, total_slots: int) -> None:
        self._k: list[torch.Tensor | None] = [None] * total_slots
        self._v: list[torch.Tensor | None] = [None] * total_slots

    def get_seq_length(self) -> int:
        return 0 if self._k[0] is None else int(self._k[0].shape[2])

    def update(
        self, k: torch.Tensor, v: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._k[layer_idx] is None:
            self._k[layer_idx] = k
            self._v[layer_idx] = v
        else:
            self._k[layer_idx] = torch.cat([self._k[layer_idx], k], dim=2)
            self._v[layer_idx] = torch.cat([self._v[layer_idx], v], dim=2)
        return self._k[layer_idx], self._v[layer_idx]


class _MicroRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(var + self.eps)
        return (self.weight * out).to(x.dtype)


class _MicroDecoderLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, layer_idx: int) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.layer_idx = layer_idx
        self.in_norm = _MicroRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.post_norm = _MicroRMSNorm(d)
        self.mlp_up = nn.Linear(d, 2 * d, bias=False)
        self.mlp_down = nn.Linear(2 * d, d, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: _SimpleLoopKVCache | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ):
        del position_ids, output_attentions, cache_position
        b, q_len, d = hidden_states.shape
        res = hidden_states
        h = self.in_norm(hidden_states)
        q = self.q_proj(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        if use_cache and past_key_value is not None:
            c_idx = int(kwargs.get("cache_layer_idx", self.layer_idx))
            k, v = past_key_value.update(k, v, c_idx)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=(attention_mask is None and q_len == k.shape[2]))
        attn = attn.transpose(1, 2).contiguous().view(b, q_len, d)
        hidden_states = res + self.o_proj(attn)
        hidden_states = hidden_states + self.mlp_down(F.silu(self.mlp_up(self.post_norm(hidden_states))))
        return (hidden_states, past_key_value) if use_cache else (hidden_states,)


class _MicroNanbeigeCore(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=n_layers,
            num_loops=2,
            skip_loop_final_norm=False,
        )
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_MicroDecoderLayer(d, n_heads, i) for i in range(n_layers)])
        self.norm = _MicroRMSNorm(d)

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor | None,
        inputs_embeds: torch.Tensor,
        cache_position: torch.Tensor,
        past_seen_tokens: int,
    ) -> torch.Tensor | None:
        del attention_mask
        q_len = inputs_embeds.shape[1]
        k_len = past_seen_tokens + q_len
        if q_len == 1:
            return None
        q_pos = cache_position.view(q_len, 1)
        k_pos = torch.arange(k_len, device=inputs_embeds.device).view(1, k_len)
        mask = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(inputs_embeds.dtype)
        return mask[None, None, :, :]

    def forward_native(self, input_ids: torch.Tensor, logits_to_keep: int = 1) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        pos = torch.arange(x.shape[1], device=x.device)
        mask = self._update_causal_mask(None, x, pos, 0)
        h = x
        for _loop in range(2):
            for layer in self.layers:
                h = layer(h, attention_mask=mask, position_ids=pos.unsqueeze(0))[0]
            h = self.norm(h)
        return h[:, -logits_to_keep:, :]


class MicroNanbeigeForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.model = _MicroNanbeigeCore(vocab=vocab, d=d, n_layers=n_layers, n_heads=n_heads)
        self.config = self.model.config
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 1) -> torch.Tensor:
        h = self.model.forward_native(input_ids, logits_to_keep=logits_to_keep)
        return self.lm_head(h).float()


def test_analytic_vs_autograd_energy_gradient_parity() -> None:
    torch.manual_seed(42)
    net = CausalScalarEnergyNet(d_model=64, d_energy=32).double()
    z = torch.randn(3, 5, 64, dtype=torch.float64)
    u = torch.randn(3, 5, 64, dtype=torch.float64)
    e_an, g_an = net.energy_and_grad_analytic(z, u)
    e_ag, g_ag = net.energy_and_grad_autograd(z, u, create_graph=True)
    assert (e_an - e_ag).abs().max().item() < 1e-12
    assert (g_an - g_ag).abs().max().item() < 1e-12

    # Verify second-order parameter gradients through analytic descent match autograd!
    net_a = CausalScalarEnergyNet(d_model=64, d_energy=32).double()
    net_b = CausalScalarEnergyNet(d_model=64, d_energy=32).double()
    net_b.load_state_dict(net_a.state_dict())

    _, ga = net_a.energy_and_grad_analytic(z, u)
    _, gb = net_b.energy_and_grad_autograd(z, u, create_graph=True)
    (ga.pow(2).mean()).backward()
    (gb.pow(2).mean()).backward()
    for (na, pa), (nb, pb) in zip(net_a.named_parameters(), net_b.named_parameters(), strict=True):
        assert na == nb
        assert pa.grad is not None and pb.grad is not None
        assert (pa.grad - pb.grad).abs().max().item() < 1e-10, f"Grad mismatch on {na}"


def test_exact_zero_init_logit_parity_all_arms() -> None:
    torch.manual_seed(7)
    base = MicroNanbeigeForCausalLM(vocab=128, d=64, n_layers=2, n_heads=4).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        ref_logits = base(x, logits_to_keep=3)

    for arm in ("arm0_frozen_base", "arm1_ordinary_interpass_mlp", "arm2_interpass_ebr", "arm2b_ebr_lm_only"):
        graft_mod = build_graft_module(arm, d_model=64, d_energy=32, num_steps=3)
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=False).eval()
        with torch.no_grad():
            out = wrapped(x, logits_to_keep=3, return_pass1_logits=True)
        diff = (out.logits - ref_logits).abs().max().item()
        assert diff == 0.0, f"Expected exact 0.0 step-0 parity for {arm}, got {diff}"
        assert out.logits_pass1 is not None and out.logits_pass1.shape == (2, 3, 128)


def test_use_cache_prefill_decode_parity_with_active_nonzero_graft() -> None:
    torch.manual_seed(11)
    base = MicroNanbeigeForCausalLM(vocab=128, d=64, n_layers=2, n_heads=4).eval()
    ebr = InterPassEBRModule(d_model=64, d_energy=32, num_steps=3)
    with torch.no_grad():
        ebr.gamma_gate.fill_(0.45)  # Active non-zero graft injection!
    wrapped = CoupledNanbeige43Graft(base, ebr, freeze_backbone=True, checkpoint_loop1=False).eval()

    x = torch.randint(0, 128, (1, 9))
    with torch.no_grad():
        full_out = wrapped(x, use_cache=False, logits_to_keep=1)
        kv = _SimpleLoopKVCache(total_slots=4)
        pre_out = wrapped(x[:, :-1], past_key_values=kv, use_cache=True, logits_to_keep=1)
        dec_out = wrapped(x[:, -1:], past_key_values=pre_out.past_key_values, use_cache=True, logits_to_keep=1)
    diff = (full_out.logits - dec_out.logits).abs().max().item()
    assert diff < 1e-5, f"Prefill+decode cache parity drift with active EBR graft: {diff}"

    # Verify disabling gate recovers exact unmodified baseline
    with torch.no_grad():
        ref_logits = base(x, logits_to_keep=1)
        ab_out = wrapped(x, use_cache=False, logits_to_keep=1, disable_gate=True)
    assert (ab_out.logits - ref_logits).abs().max().item() == 0.0

    # Verify tensor logits_to_keep + shuffle_context path (batch=2)
    x2 = torch.randint(0, 128, (2, 9))
    pos_keep = torch.tensor([6, 8], dtype=torch.long)
    with torch.no_grad():
        sh_out = wrapped(x2, use_cache=False, logits_to_keep=pos_keep, return_pass1_logits=True, shuffle_context=True)
    assert sh_out.logits.shape == (2, 2, 128)
    assert sh_out.logits_pass1 is not None and sh_out.logits_pass1.shape == (2, 2, 128)


def test_gradient_flow_under_loop0_no_grad_and_loop1_checkpoint() -> None:
    torch.manual_seed(19)
    base = MicroNanbeigeForCausalLM(vocab=128, d=64, n_layers=2, n_heads=4)
    ebr = InterPassEBRModule(d_model=64, d_energy=32, num_steps=3)
    wrapped = CoupledNanbeige43Graft(base, ebr, freeze_backbone=True, checkpoint_loop1=True)
    wrapped.train()
    # Keep frozen backbone in eval while graft trains
    wrapped.base_model.eval()

    opt = torch.optim.AdamW(wrapped.trainable_parameters(), lr=1e-2)
    x = torch.randint(0, 128, (2, 8))
    targets = torch.tensor([3, 7], dtype=torch.long)

    # Step 1: gamma_gate starts at 0.0 -> gamma_gate + E_phi (via EBR aux) must get non-zero grads
    opt.zero_grad()
    out1 = wrapped(x, use_cache=False, logits_to_keep=1)
    loss1, m1 = compute_ebr_graft_loss(logits_p2=out1.logits, target_ids=targets, graft_stats=out1.graft_stats)
    loss1.backward()
    assert ebr.gamma_gate.grad is not None and ebr.gamma_gate.grad.abs().max().item() > 0.0
    assert ebr.energy_net.proj_z.weight.grad is not None and ebr.energy_net.proj_z.weight.grad.abs().max().item() > 0.0
    # Frozen base model must have zero gradients!
    for p in wrapped.base_model.parameters():
        assert p.grad is None
    opt.step()

    # Step 2: now gamma_gate != 0 -> LM-only loss MUST backprop through checkpointed Loop 1 into E_phi!
    opt.zero_grad()
    out2 = wrapped(x, use_cache=False, logits_to_keep=1)
    loss2, _ = compute_ebr_graft_loss(
        logits_p2=out2.logits,
        target_ids=targets,
        graft_stats=out2.graft_stats,
        lambda_conv=0.0,
        lambda_energy=0.0,
        lambda_verif=0.0,
    )
    loss2.backward()
    assert ebr.energy_net.proj_z.weight.grad is not None and ebr.energy_net.proj_z.weight.grad.abs().max().item() > 0.0
    assert ebr.energy_net.proj_u.weight.grad is not None and ebr.energy_net.proj_u.weight.grad.abs().max().item() > 0.0
    assert ebr.raw_step_sizes.grad is not None and ebr.raw_step_sizes.grad.abs().max().item() > 0.0
    assert m1["loss_lm"] > 0.0


def test_parameter_matching_at_micro_and_full_nanbeige43_scale() -> None:
    for d_model, d_energy in [(64, 32), (3072, 384)]:
        mlp = build_graft_module("arm1_ordinary_interpass_mlp", d_model=d_model, d_energy=d_energy)
        ebr = build_graft_module("arm2_interpass_ebr", d_model=d_model, d_energy=d_energy)
        p_mlp = mlp.exact_param_count()
        p_ebr = ebr.exact_param_count()
        rel_diff = abs(p_mlp - p_ebr) / max(p_mlp, p_ebr)
        assert rel_diff < 0.02, f"Param mismatch at d={d_model}: mlp={p_mlp}, ebr={p_ebr} ({rel_diff:.4%})"


def test_riemannian_gradient_scale_invariance_d64_vs_d3072() -> None:
    """Verify exact Riemannian RMS-metric scaling keeps theta_graft O(0.1-1.0 rad) at BOTH d=64 and d=3072."""
    torch.manual_seed(99)
    thetas = {}
    for d_model, d_energy in [(64, 32), (3072, 384)]:
        ebr = InterPassEBRModule(d_model=d_model, d_energy=d_energy, num_steps=3)
        h1 = torch.randn(2, 4, d_model)
        hm = torch.randn(2, 4, d_model)
        with torch.no_grad():
            _, stats = ebr(h1, hm)
        mean_theta = float(stats["theta_graft"].mean().item())
        mean_de = float(stats["delta_e"].mean().item())
        thetas[d_model] = mean_theta
        assert 0.10 < mean_theta < 1.20, f"Dimension scale drift at d={d_model}: theta={mean_theta}"
        assert mean_de < 0.0, f"Riemannian descent must strictly decrease energy at d={d_model}, got {mean_de}"
    # d=3072 vs d=64 geodesic step size must stay within 2.5x (not 1000x!)
    ratio = max(thetas[3072], thetas[64]) / min(thetas[3072], thetas[64])
    assert ratio < 2.5, f"Non-invariant geodesic scale ratio={ratio:.2f}: {thetas}"


def test_stagecraft_splits_custody_and_retention_canary() -> None:
    splits = load_stagecraft_graft_splits()
    assert splits["disjointness_audit"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert splits["disjointness_audit"]["blc17_sealed_72_overlap"] == 0
    assert splits["sealed_confirm_64_accessed"] is False
    assert splits["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_SHA256
    assert len(splits["train"]) == 480
    assert len(splits["cal"]) == 96
    assert len(splits["dev_unseen"]) == 192
    assert len(RETENTION_CANARY_40) == 40
    assert len({c.canary_id for c in RETENTION_CANARY_40}) == 40


@pytest.mark.skipif(
    not os.environ.get("NB43_MODEL_DIR") or not Path(os.environ["NB43_MODEL_DIR"]).exists(),
    reason="Local NB43_MODEL_DIR not set or not present in CI",
)
def test_real_hf_nanbeige43_micro_config_parity_and_cache() -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    model_dir = os.environ["NB43_MODEL_DIR"]
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    cfg.vocab_size = 256
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_hidden_layers = 2
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.kv_channels = 16
    cfg.num_loops = 2
    cfg.skip_loop_final_norm = False
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "sdpa"

    torch.manual_seed(123)
    base = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).eval()
    ebr = InterPassEBRModule(d_model=64, d_energy=32, num_steps=3)
    wrapped = CoupledNanbeige43Graft(base, ebr, freeze_backbone=True, checkpoint_loop1=False).eval()

    x = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        ref = base(x, use_cache=False, logits_to_keep=2).logits
        out0 = wrapped(x, use_cache=False, logits_to_keep=2).logits
    assert (out0 - ref).abs().max().item() == 0.0

    # Active non-zero graft + HF DynamicCache prefill/decode parity
    with torch.no_grad():
        ebr.gamma_gate.fill_(0.35)
        full_act = wrapped(x, use_cache=False, logits_to_keep=1).logits
        pre = wrapped(x[:, :-1], use_cache=True, logits_to_keep=1)
        dec = wrapped(x[:, -1:], past_key_values=pre.past_key_values, use_cache=True, logits_to_keep=1)
    assert (full_act - dec.logits).abs().max().item() < 1e-5


def test_receipts_custody_and_sha256_manifest() -> None:
    import hashlib
    import json

    study_dir = Path(__file__).resolve().parent.parent
    receipts_dir = study_dir / "receipts"
    sums_path = receipts_dir / "SHA256SUMS.txt"
    assert sums_path.exists(), "Missing receipts/SHA256SUMS.txt"

    # Verify SHA256SUMS entries
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split("  ", 1)
        fpath = study_dir / rel_path
        assert fpath.exists(), f"Missing file in SHA256SUMS: {rel_path}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}"
        checked += 1
    assert checked >= 10

    # Verify strict custody and zero paid compute in all JSON receipts
    for rpath in sorted(receipts_dir.glob("*.json")):
        data = json.loads(rpath.read_text(encoding="utf-8"))
        assert data.get("paid_cloud_usd") == 0.0, f"Non-zero paid cloud in {rpath.name}"
        if "splits" in data:
            assert data["splits"]["sealed_confirm_64_accessed"] is False
            assert data["splits"]["blc17_sealed_72_overlap"] == 0
            assert data["splits"]["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_SHA256
        else:
            assert data.get("sealed_confirm_64_accessed") is False
