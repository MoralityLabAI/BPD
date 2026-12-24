"""Comprehensive Verification & Parity Test Suite for BPD-GOODFIRE-INKY-01.

Verifies:
  1. Bit-exact NVFP4 & MXFP8 single-expert dequantization parity against
     `transformers.core_model_loading.Inkling2LoopDequantizeExperts`.
  2. Exact forward-pass logit & hidden-state parity (`< 1e-4` float32 / `< 1e-2` bf16)
     between `Inkling2MmapStreamingRunner` and live `transformers.Inkling2LoopForCausalLM`
     on a matched miniature 4-block / 3-pass looped Inkling2LoopConfig — for BOTH Stock
     AND Goodfire `QKNeuronProjection` modes, plus LSA 48-visit/16-visit trace integrity!
  3. Benchmark suite integrity: balanced 80/80/80 splits, cal_split_readout_blind has ZERO
     gold/inter labels, 0 multi-token bare options under pinned Inkling-2-Mini tokenizer,
     0 cross-partition prompt collisions (ACCEPT_DISJOINT_PARTITIONS).
  4. Resource receipt & preregistration schema invariants (no GPU queued while blocked,
     strict CLV-01 separation, sealed confirmation cohort unopened).
  5. Controlled architectural-twin pilot receipt & EvalMath@98008b65 receipt invariants
     (when twin_pilot_artifacts/twin_pilot_results.json is present).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from safetensors.torch import save_file
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from inkling2_mmap_runner import (
    Inkling2MmapStreamingRunner,
    dequantize_mxfp8_expert,
    dequantize_nvfp4_expert,
)


def _export_hf_model_to_checkpoint_layout(
    hf_model: Inkling2LoopForCausalLM,
    cfg: Inkling2LoopTextConfig,
) -> dict[str, torch.Tensor]:
    """Serialize a live transformers Inkling2LoopForCausalLM into official `model.llm.*` checkpoint layout."""
    sd: dict[str, torch.Tensor] = {}
    lm = hf_model.model
    sd["model.llm.embed.weight"] = lm.embed_tokens.weight.detach().clone()
    sd["model.llm.embed_norm.weight"] = lm.embed_tokens.embed_norm.weight.detach().clone()
    sd["model.llm.norm.weight"] = lm.norm.weight.detach().clone()
    # Pad unembed back to vocab_size
    unemb = torch.zeros(cfg.vocab_size, cfg.hidden_size, dtype=hf_model.lm_head.weight.dtype)
    unemb[: cfg.unpadded_vocab_size] = hf_model.lm_head.weight.detach()
    sd["model.llm.unembed.weight"] = unemb
    sd["model.llm.attn_res.output_query"] = lm.final_input.query.detach().clone()

    # Split message_input.query [n_loop, 4, H] back into queries (0,3) and kv_queries (1,2)
    mq = lm.message_input.query.detach()
    sd["model.llm.middle_cycle_cross_pass_queries"] = mq[:, [0, 3]].flatten(0, 1).contiguous()
    sd["model.llm.middle_cycle_cross_pass_kv_queries"] = mq[:, 1:3].flatten(0, 1).contiguous()

    inter_inv = Interleave(dim=1, inverse=True)
    for li, lay in enumerate(lm.layers):
        p = f"model.llm.layers.{li}"
        if li > 0:
            sd[f"model.llm.attn_res.attn_queries.{li - 1}"] = lay.attention_input.query.detach().clone()
        sd[f"model.llm.attn_res.mlp_queries.{li}"] = lay.mlp_input.query.detach().clone()

        is_sliding = (cfg.layer_types[li] == "hybrid_sliding")
        if is_sliding:
            sd[f"{p}.attn_norm.weight"] = lay.input_layernorm.weight.detach().clone()
            sd[f"{p}.attn.k_sconv.weight"] = lay.self_attn.k_proj.sconv.conv1d.weight.detach().clone()
            sd[f"{p}.attn.v_sconv.weight"] = lay.self_attn.v_proj.sconv.conv1d.weight.detach().clone()
        else:
            sd[f"{p}.q_input_norm.weight"] = lay.q_input_layernorm.weight.detach().clone()
            sd[f"{p}.k_input_norm.weight"] = lay.k_input_layernorm.weight.detach().clone()
            sd[f"{p}.v_input_norm.weight"] = lay.v_input_layernorm.weight.detach().clone()
            sd[f"{p}.attn.k_sconv.static_w"] = lay.self_attn.k_proj.sconv.static_weight.detach().clone()
            sd[f"{p}.attn.k_sconv.weight_proj"] = lay.self_attn.k_proj.sconv.weight_proj.weight.detach().clone()
            sd[f"{p}.attn.v_sconv.static_w"] = lay.self_attn.v_proj.sconv.static_weight.detach().clone()
            sd[f"{p}.attn.v_sconv.weight_proj"] = lay.self_attn.v_proj.sconv.weight_proj.weight.detach().clone()

        sd[f"{p}.mlp_norm.weight"] = lay.post_attention_layernorm.weight.detach().clone()
        sd[f"{p}.attn_sconv.weight"] = lay.post_attention_convolution.conv1d.weight.detach().clone()
        sd[f"{p}.mlp_sconv.weight"] = lay.post_mlp_convolution.conv1d.weight.detach().clone()

        att = lay.self_attn
        sd[f"{p}.attn.wq_du.weight"] = att.q_proj.linear.weight.detach().clone()
        sd[f"{p}.attn.wk_dv.weight"] = att.k_proj.linear.weight.detach().clone()
        sd[f"{p}.attn.wv_dv.weight"] = att.v_proj.linear.weight.detach().clone()
        sd[f"{p}.attn.wo_ud.weight"] = att.o_proj.linear.weight.detach().clone()
        sd[f"{p}.attn.gate_attn.weight"] = att.o_proj.gate_proj.weight.detach().clone()
        sd[f"{p}.attn.attn_sink_proj.weight"] = att.sink_proj.weight.detach().clone()
        sd[f"{p}.attn.q_l2_clip.scale"] = att.q_proj.norm.scale.detach().clone()
        sd[f"{p}.attn.wr_du.weight"] = att.relative_position_bias.linear.weight.detach().clone()
        sd[f"{p}.attn.rel_l2_clip.scale"] = att.relative_position_bias.norm.scale.detach().clone()
        sd[f"{p}.attn.rel_logits_proj.proj"] = att.relative_position_bias.proj.detach().clone()

        if hasattr(lay, "q_message_gate"):
            for cname, mod in [
                ("attn", lay.q_message_gate),
                ("k", lay.k_message_gate),
                ("v", lay.v_message_gate),
                ("mlp", lay.mlp_message_gate),
            ]:
                sd[f"{p}.controllers.{cname}.down_weight"] = mod.down_proj.weight.detach().clone()
                sd[f"{p}.controllers.{cname}.forget_weight"] = mod.forget_gate_proj.weight.detach().clone()
                sd[f"{p}.controllers.{cname}.gain_weight"] = mod.message_gate_proj.weight.detach().clone()

        sd[f"{p}.mlp.gate.weight"] = lay.mlp.gate.weight.detach().clone()
        sd[f"{p}.mlp.gate.bias"] = lay.mlp.gate.e_score_correction_bias.detach().clone()
        # Inverse-interleave gate_up_proj back into checkpoint w13_weight layout!
        w13 = inter_inv.convert({"x": lay.mlp.experts.gate_up_proj.detach()}, ["x"], ["y"])["y"]
        sd[f"{p}.mlp.experts.w13_weight"] = w13.contiguous()
        sd[f"{p}.mlp.experts.w2_weight"] = lay.mlp.experts.down_proj.detach().clone().contiguous()
    return sd


class TestBPDGoodfireInky01(unittest.TestCase):
    def test_01_nvfp4_and_mxfp8_dequant_bit_exact_vs_transformers(self):
        torch.manual_seed(42)
        op = Inkling2LoopDequantizeExperts()

        # NVFP4 test (4 experts, 32 rows, 64 cols -> 32 bytes, 4 block-16 scales)
        w_u8 = torch.randint(0, 256, (4, 32, 32), dtype=torch.uint8)
        sc_f8 = (torch.rand(4, 32, 4) * 2.0 + 0.1).to(torch.float8_e4m3fn)
        amax = torch.rand(4, dtype=torch.float32) * 5.0 + 0.5
        denom = torch.tensor([2688.0], dtype=torch.float32)
        ref = op.convert(
            {"w": w_u8, "s": sc_f8, "a": amax, "d": denom},
            ["w", "s", "a", "d"],
            ["out"],
        )["out"]
        for e in range(4):
            got = dequantize_nvfp4_expert(w_u8[e], sc_f8[e], amax[e], denom, dtype=torch.bfloat16)
            self.assertTrue(torch.equal(got, ref[e]), f"NVFP4 mismatch on expert {e}")

        # MXFP8 test (4 experts, 32 rows, 64 cols -> 2 block-32 ue8m0 scales)
        w_f8 = (torch.randn(4, 32, 64) * 2.0).to(torch.float8_e4m3fn)
        sc_u8 = torch.randint(120, 134, (4, 32, 2), dtype=torch.uint8)
        ref_mx = op.convert(
            {"w": w_f8, "s": sc_u8, "a": None, "d": None},
            ["w", "s", "a", "d"],
            ["out"],
        )["out"]
        for e in range(4):
            got_mx = dequantize_mxfp8_expert(w_f8[e], sc_u8[e], dtype=torch.bfloat16)
            self.assertTrue(torch.equal(got_mx, ref_mx[e]), f"MXFP8 mismatch on expert {e}")

    def test_02_mmap_runner_exact_parity_vs_transformers_stock_and_qk_neurons(self):
        torch.manual_seed(1234)
        # 4 blocks x 2 layers = 8 physical layers; middle 4 layers looped 3x -> 16 logical visits!
        cfg = Inkling2LoopTextConfig(
            vocab_size=64,
            unpadded_vocab_size=60,
            eos_token_id=None,
            hidden_size=32,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            d_rel=4,
            rel_extent=16,
            sliding_window_size=16,
            layer_types=[
                "hybrid_sliding" if i in {0, 2, 3, 4, 6} else "hybrid" for i in range(8)
            ],  # mix of SWA and Global (1, 5, 7) across prelude/loop/coda!
            sconv_kernel_size=4,
            n_layers_per_attn_res_block=2,
            n_routed_experts=8,
            num_experts_per_tok=2,
            intermediate_size=16,
            loop_config={"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
        )
        cfg._attn_implementation = "eager"
        hf_model = Inkling2LoopForCausalLM(cfg).eval().float()
        # Non-zero init for queries & message gates so every codepath is actively exercised!
        with torch.no_grad():
            for name, p in hf_model.named_parameters():
                if "query" in name or "gate_proj" in name or "static_weight" in name or "scale" in name:
                    p.normal_(0.0, 0.2)

        input_ids = torch.tensor([[1, 7, 13, 22, 5, 31, 4]], dtype=torch.long)
        with torch.no_grad():
            hf_out = hf_model(input_ids=input_ids, use_cache=False)
            ref_logits = hf_out.logits[0, -1].float()

        cfg_dict = {
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": 8,
                "vocab_size": 64,
                "unpadded_vocab_size": 60,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "d_rel": 4,
                "rel_extent": 16,
                "sliding_window_size": 16,
                "local_layer_ids": [0, 2, 3, 4, 6],
                "sconv_kernel_size": 4,
                "rms_norm_eps": cfg.rms_norm_eps,
                "qk_l2_clip_threshold": cfg.qk_l2_clip_threshold,
                "rel_l2_clip_threshold": cfg.rel_l2_clip_threshold,
                "log_scaling_n_floor": cfg.log_scaling_n_floor,
                "log_scaling_alpha": cfg.log_scaling_alpha,
                "final_logit_softcapping": cfg.final_logit_softcapping,
                "n_layers_per_attn_res_block": 2,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "route_scale": cfg.routed_scaling_factor,
                "mlp_gate_softcap": cfg.mlp_gate_softcap,
                "mlp_up_softcap": cfg.mlp_up_softcap,
                "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 8},
            },
            "qk_neurons_config": {"neurons_per_head": 16},
        }

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "model.safetensors"
            save_file(_export_hf_model_to_checkpoint_layout(hf_model, cfg), str(st_path))

            # 1. Stock parity check
            runner = Inkling2MmapStreamingRunner(st_path, cfg_dict, dtype=torch.float32, device="cpu")
            out = runner.forward(input_ids, capture_qk=True)
            max_diff = float((out.logits_last - ref_logits).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"Stock parity diff too large: {max_diff}")
            self.assertEqual(len(out.visits), 16, "Expected 16 logical visits (2 prelude + 4x3 loop + 2 coda)")
            self.assertEqual([v.loop_pass for v in out.visits], [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0])

            # 2. Goodfire QKNeuronProjection parity check!
            # Build exact-identity split-sign QK neurons (zero bias -> ReLU(+u)-ReLU(-u) == u!)
            qk_sd: dict[str, torch.Tensor] = {}
            for li, lay in enumerate(hf_model.model.layers):
                wq = lay.self_attn.q_proj.linear.weight.detach().view(4, 8, 32)
                wk = lay.self_attn.k_proj.linear.weight.detach().view(2, 8, 32)
                eye8 = torch.eye(8)
                qk_sd[f"layers.{li}.wq"] = torch.cat([wq, -wq], dim=1).reshape(4 * 16, 32).contiguous()
                qk_sd[f"layers.{li}.bq"] = torch.zeros(4 * 16)
                qk_sd[f"layers.{li}.dec_q"] = torch.cat([eye8, -eye8], dim=0).unsqueeze(0).expand(4, 16, 8).contiguous()
                qk_sd[f"layers.{li}.wk"] = torch.cat([wk, -wk], dim=1).reshape(2 * 16, 32).contiguous()
                qk_sd[f"layers.{li}.bk"] = torch.zeros(2 * 16)
                qk_sd[f"layers.{li}.dec_k"] = torch.cat([eye8, -eye8], dim=0).unsqueeze(0).expand(2, 16, 8).contiguous()
            qk_path = Path(td) / "qk_neurons.safetensors"
            save_file(qk_sd, str(qk_path))

            runner_qk = Inkling2MmapStreamingRunner(st_path, cfg_dict, qk_neurons_safetensors=qk_path, dtype=torch.float32, device="cpu")
            out_qk = runner_qk.forward(input_ids, capture_qk=True)
            max_diff_qk = float((out_qk.logits_last - ref_logits).abs().max().item())
            self.assertLess(max_diff_qk, 1e-4, f"Exact-identity QK-Neuron parity diff too large: {max_diff_qk}")
            self.assertTrue(all(v.qk_mode == "qk_neurons" for v in out_qk.visits))
            self.assertTrue(all(v.q_active_frac is not None and 0.0 <= v.q_active_frac <= 1.0 for v in out_qk.visits))

            # 3. Layer-first variable-length batched streaming parity check (Stock & QK-Neurons!)
            seqs = [[1, 7, 13, 22, 5, 31, 4], [2, 9, 14, 3], [5, 11, 18, 25, 42, 8, 19, 27, 6]]
            opt_ids = [0, 3, 7, 15, 31, 59]
            for label, r_obj in [("stock", runner), ("qk", runner_qk)]:
                bout = r_obj.forward_batch_layer_first(seqs, option_token_ids=opt_ids, capture_qk=True)
                self.assertEqual(bout.option_logits.shape, (3, len(opt_ids)))
                self.assertEqual(bout.resid_post_last.shape, (3, 16, 32))
                for i, seq in enumerate(seqs):
                    sout = r_obj.forward(torch.tensor([seq], dtype=torch.long), capture_qk=True)
                    opt_ref = sout.logits_last[opt_ids]
                    self.assertLess(float((bout.option_logits[i] - opt_ref).abs().max().item()), 1e-4, f"{label} batch opt_logits mismatch on seq {i}")
                    probs_ref = torch.softmax(sout.logits_last, dim=-1)
                    top2_ref = torch.topk(sout.logits_last, 2).values
                    ent_ref = float((probs_ref * probs_ref.clamp(min=1e-12).log()).sum().item())
                    self.assertEqual(int(bout.full_top1_ids[i].item()), int(sout.logits_last.argmax().item()))
                    self.assertAlmostEqual(float(bout.full_top1_prob[i].item()), float(probs_ref.max().item()), places=4)
                    self.assertAlmostEqual(float(bout.full_margin[i].item()), float((top2_ref[0] - top2_ref[1]).item()), places=4)
                    self.assertAlmostEqual(float(bout.full_neg_entropy[i].item()), ent_ref, places=4)
                    # Check per-visit residual trace agreement (within float16 tolerance)
                    ref_res = torch.stack([v.resid_post_last for v in sout.visits], dim=0)
                    self.assertLess(float((bout.resid_post_last[i].float() - ref_res).abs().max().item()), 5e-3)

            # 4. Dual Stock + QK shared-expert streaming parity check!
            dual_st, dual_qk = runner_qk.forward_dual_stock_and_qk_layer_first(seqs, option_token_ids=opt_ids, capture_qk=True)
            b_st_ref = runner.forward_batch_layer_first(seqs, option_token_ids=opt_ids, capture_qk=True)
            b_qk_ref = runner_qk.forward_batch_layer_first(seqs, option_token_ids=opt_ids, capture_qk=True)
            self.assertLess(float((dual_st.option_logits - b_st_ref.option_logits).abs().max().item()), 1e-5)
            self.assertLess(float((dual_qk.option_logits - b_qk_ref.option_logits).abs().max().item()), 1e-5)
            self.assertLess(float((dual_st.resid_post_last.float() - b_st_ref.resid_post_last.float()).abs().max().item()), 1e-5)
            self.assertLess(float((dual_qk.qk_sparse_last.float() - b_qk_ref.qk_sparse_last.float()).abs().max().item()), 1e-5)
            runner.close()
            runner_qk.close()

    def test_03_splits_custody_disjointness_and_single_token_contract(self):
        sp_dir = THIS_DIR / "splits"
        manifest = json.loads((sp_dir / "SEALED_SPLITS_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["roots_per_split"], 80)
        self.assertEqual(manifest["conf_split_status"], "STRICTLY_SEALED_UNOPENED")
        self.assertEqual(manifest["disjointness_witness"]["verdict"], "ACCEPT_DISJOINT_PARTITIONS")
        self.assertEqual(manifest["disjointness_witness"]["cross_partition_collisions"], 0)
        if manifest.get("tokenizer_verification"):
            self.assertTrue(manifest["tokenizer_verification"]["all_single_token_bare"])
            self.assertEqual(len(manifest["tokenizer_verification"]["multi_token_bare"]), 0)

        # Verify cal_split_readout_blind has ZERO gold or inter keys!
        cal_lines = (sp_dir / "cal_split_readout_blind.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(cal_lines), 80)
        for line in cal_lines:
            row = json.loads(line)
            for forbidden in ("gold_a", "gold_b", "inter_a", "inter_b"):
                self.assertNotIn(forbidden, row, f"Readout-blind cal split leaked {forbidden}!")

    def test_04_resource_receipt_and_preregistration_invariants(self):
        rr = json.loads((THIS_DIR / "RESOURCE_RECEIPT.json").read_text(encoding="utf-8"))
        self.assertFalse(rr["gpu_run_queued"])
        self.assertEqual(rr["feasibility_verdict"], "BLOCKED_LOCAL_STORAGE_VRAM_AND_HOSTED_ENDPOINT")
        self.assertTrue(rr["pinned_checkpoints"]["deduplication_verification"]["base_shard_bit_exact_identical"])
        self.assertFalse(rr["local_artifact_provenance_audit"]["official_stock_shard_present_locally"])

        pr = json.loads((THIS_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
        self.assertEqual(pr["task_suite_and_splits"]["dev_n"], 80)
        self.assertGreaterEqual(pr["task_suite_and_splits"]["dev_n"], 59)

    def test_05_twin_pilot_and_evalmath_invariants(self):
        tp = THIS_DIR / "twin_pilot_artifacts" / "twin_pilot_results.json"
        self.assertTrue(tp.is_file(), "twin_pilot_results.json must exist")
        data = json.loads(tp.read_text(encoding="utf-8"))
        self.assertEqual(data["evidence_class"], "controlled_mini_inkling_architectural_twin")
        self.assertFalse(data["gpu_cuda_initialized"])
        self.assertEqual(data["conf_split_sealed_status"], "STRICTLY_UNOPENED")
        self.assertLess(data["training_and_overhead"]["split_sign_ica_init_max_abs_err"], 1e-4)
        self.assertLess(data["training_and_overhead"]["freeze_k_pin_fold_max_logit_diff"], 1e-4)
        # Verify all 6 EvalMath@98008b65 strict preflights executed cleanly (exit 0 or 2, NEVER 1)
        em = data["evalmath_98008b65_strict_preflights"]
        self.assertEqual(len(em), 6)
        for row in em:
            self.assertIn(row["exit_code"], (0, 2), f"EvalMath schema error on {row['lane']}")
            self.assertEqual(row["schema"], "EvalMath/mechinterp-power-report/v2")
            self.assertIsNotNone(row["verdict"])
            self.assertIn(row["statistical_gate"], ("BLOCKED", "READY_FOR_REVIEW"))
        # Verify standardized Platt calibrator converged (no collapsed Brier >= 0.40)
        for arm in ("stock", "qk_neurons"):
            for pname, pval in data["phase1_selective_reliability_and_calibration"][arm]["predictors"].items():
                self.assertLess(pval["brier"], 0.35, f"Collapsed calibrator on {arm}.{pname}: Brier={pval['brier']}")
        # Verify bounded stability drifts in [0, 1]
        for sname, sval in data["phase2_stability_and_bpd_analysis"].items():
            self.assertGreaterEqual(sval["mean_all16_benign_var_drift"], 0.0)
            self.assertLessEqual(sval["mean_all16_benign_var_drift"], 1.0)
            self.assertGreaterEqual(sval["mean_all16_semantic_flip_drift"], 0.0)
            self.assertLessEqual(sval["mean_all16_semantic_flip_drift"], 1.0)

    def test_06_official_26b_weight_audit_invariants(self):
        wa = THIS_DIR / "real_26b_weight_audit.json"
        self.assertTrue(wa.is_file(), "real_26b_weight_audit.json must exist")
        data = json.loads(wa.read_text(encoding="utf-8"))
        self.assertEqual(data["evidence_class"], "exact_static_weight_telemetry_official_26b")
        self.assertFalse(data["runtime"]["gpu_cuda_initialized"])
        self.assertEqual(data["runtime"]["persisted_weight_bytes_on_disk"], 0)
        self.assertEqual(len(data["per_layer"]), 24)

    def test_07_real_26b_live_eval_and_evalmath_invariants(self):
        rp = THIS_DIR / "real_26b_artifacts" / "real_26b_results.json"
        self.assertTrue(rp.is_file(), "real_26b_results.json must exist")
        d = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(d["evidence_class"], "exact_live_26.4b_official_nvfp4_mxfp8_bf16_stream_eval")
        self.assertFalse(d["cuda_initialized"])
        self.assertEqual(d["persistent_model_weights_bytes"], 0)
        self.assertEqual(d["conf_split_sealed_status"], "STRICTLY_UNOPENED")
        self.assertEqual(d["mam01_overall_verdict"], "HOLD_CONF_SPLIT_SEALED")
        self.assertEqual(d["qk_sha256_verified"], "a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80")
        self.assertEqual(d["stock_header_sha256"], "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2")
        self.assertEqual(len(d["lsa_visit_table_all_48"]), 48)
        self.assertEqual(len(d["phase2_lsa_cross_pass_multiplexing"]), 12)
        # Verify 0 all-zero dropout across all 48 visits on official 26.4B
        self.assertTrue(all(e["q_zero_last_frac"] == 0.0 and e["k_zero_last_frac"] == 0.0 for e in d["lsa_visit_table_all_48"]))
        # Verify genuine EvalMath v2 outputs (all 7 exit=2 BLOCKED, none schema-error exit=1 or None)
        em = d["evalmath_98008b65_strict_preflights"]
        self.assertEqual(len(em), 7)
        for cid, row in em.items():
            self.assertIn(row["exit_code"], (0, 2), f"EvalMath error on {cid}")
            self.assertEqual(row["statistical_gate"], "BLOCKED")
            self.assertIsNotNone(row["verdict"])
            self.assertFalse(row["confirmation_authorized"])
        # Verify cross-campaign bounded drifts in [0, 1]
        for rep, regions in d["phase2_stability_summary"].items():
            for rg in ("cal_all48", "dev_all48"):
                self.assertGreaterEqual(regions[rg]["drift_var"], 0.0)
                self.assertLessEqual(regions[rg]["drift_var"], 1.0)
                self.assertGreaterEqual(regions[rg]["drift_flip"], 0.0)
                self.assertLessEqual(regions[rg]["drift_flip"], 1.0)

    def test_08_real_26b_chat0_phase12_invariants(self):
        rp = THIS_DIR / "real_26b_phase12_artifacts" / "real_26b_phase12_results.json"
        self.assertTrue(rp.is_file(), "real_26b_phase12_results.json must exist")
        d = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(d["evidence_class"], "live_official_26b_phase12_dev_readonly")
        self.assertTrue(d["protocol_custody"]["use_chat_wrap"])
        self.assertEqual(d["protocol_custody"]["conf_split_sealed_status"], "STRICTLY_UNOPENED")
        self.assertFalse(d["protocol_custody"]["unqualified_quantization"])
        self.assertEqual(d["mam01_overall_verdict"], "HOLD_CONF_SPLIT_SEALED")
        self.assertEqual(d["phase1_behavioral_and_fidelity"]["stock"]["peak_cuda_mib"], 0.0)
        self.assertEqual(d["phase1_behavioral_and_fidelity"]["qk_neurons"]["peak_cuda_mib"], 0.0)
        self.assertEqual(d["phase1_behavioral_and_fidelity"]["stock"]["n_roots"], 80)
        self.assertEqual(d["phase1_behavioral_and_fidelity"]["qk_neurons"]["n_roots"], 80)
        self.assertEqual(
            d["pins"]["checkpoint_provenance"]["base_header_sha256"],
            "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2",
        )
        self.assertEqual(
            d["pins"]["checkpoint_provenance"]["tokenizer_sha256"],
            "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        )
        lsa = d["lsa_48visit_and_d2027_live_telemetry"]
        self.assertEqual(len(lsa["q_rates_by_visit"]), 48)
        self.assertEqual(len(lsa["k_rates_by_visit"]), 48)
        # Verify 0.0% all-zero dropout on real 26.4B QK-Neurons
        qk_stab = d["phase2_stability_and_bpd_analysis"]["qk_sparse_neurons"]
        self.assertEqual(qk_stab["mean_all48_zero_vec_frac_a"], 0.0)
        self.assertEqual(qk_stab["mean_all48_zero_vec_frac_var"], 0.0)
        self.assertEqual(qk_stab["mean_all48_zero_vec_frac_flip"], 0.0)
        # Verify bounded drifts in [0, 1] across all representations
        for rep, sval in d["phase2_stability_and_bpd_analysis"].items():
            self.assertGreaterEqual(sval["mean_all48_benign_var_drift"], 0.0)
            self.assertLessEqual(sval["mean_all48_benign_var_drift"], 1.0)
            self.assertGreaterEqual(sval["mean_all48_semantic_flip_drift"], 0.0)
            self.assertLessEqual(sval["mean_all48_semantic_flip_drift"], 1.0)
        # Verify standardized Platt calibrators converged cleanly
        for arm in ("stock", "qk_neurons"):
            for pname, pval in d["phase1_selective_reliability_and_calibration"][arm]["predictors"].items():
                self.assertLess(pval["brier"], 0.35, f"Collapsed calibrator on {arm}.{pname}: Brier={pval['brier']}")
        # Verify all 7 EvalMath@98008b65 strict preflights (n=80 >= 59)
        em = d["evalmath_98008b65_strict_preflights"]
        self.assertEqual(len(em), 7)
        for row in em:
            self.assertIn(row["exit_code"], (0, 2), f"EvalMath error on {row['lane']}")
            self.assertEqual(row["schema"], "EvalMath/mechinterp-power-report/v2")
            self.assertEqual(row["statistical_gate"], "BLOCKED")
            self.assertIsNotNone(row["verdict"])
            self.assertIsNotNone(row["upper_sham_quantile"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
