"""Independent verification unit tests for BPD-GAUGE-05."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from reliability_eval_engine import cp95_stats, evaluate_mam01_assurance_gate
from split_generator_g05 import verify_disjointness_witness
from whir_narrow_vectors import run_all_narrow_vectors

HERE = Path(__file__).resolve().parent


class Gauge05Tests(unittest.TestCase):
    def test_3way_splits_and_canonical_disjointness_witness(self) -> None:
        cal = json.loads((HERE / "cal_split_readout_blind.json").read_text(encoding="utf-8"))["items"]
        dev = json.loads((HERE / "dev_split_labeled.json").read_text(encoding="utf-8"))["items"]
        conf = json.loads((HERE / "conf_split_sealed.json").read_text(encoding="utf-8"))["items"]
        wit = json.loads((HERE / "split_disjointness_witness.json").read_text(encoding="utf-8"))
        manifest = json.loads((HERE / "SEALED_SPLITS_MANIFEST.json").read_text(encoding="utf-8"))

        self.assertEqual((len(cal), len(dev), len(conf)), (72, 72, 72))
        for x in cal:
            self.assertEqual(set(x.keys()), {"root_id", "family", "prompt"})
        ok, code = verify_disjointness_witness(wit)
        self.assertTrue(ok)
        self.assertEqual(code, "ACCEPT_DISJOINT_PARTITIONS")
        self.assertEqual(wit["total_unique_items"], 408)
        self.assertEqual(manifest["disjointness_verified"]["all_g05_vs_g04_overlap"], 0)

    def test_all_16_narrow_whir_vectors(self) -> None:
        res = run_all_narrow_vectors()
        self.assertTrue(res["all_matched"])
        self.assertTrue(res["all_16_mandatory_covered"])
        self.assertEqual(res["total_vectors"], 16)

    def test_unconditional_vs_conditional_risk_cp95(self) -> None:
        c1_cond = cp95_stats(2, 19)
        c1_uncond = cp95_stats(2, 96)
        self.assertGreater(c1_cond["rate"], c1_uncond["rate"])
        self.assertAlmostEqual(c1_cond["rate"], 2 / 19, places=5)
        self.assertGreater(c1_cond["cp95_1sided_upper"], 0.25)
        self.assertLess(c1_uncond["cp95_1sided_upper"], 0.07)

    def test_mam01_noncompensatory_gate_rejects_geom_only_override(self) -> None:
        fake_dev = {
            "calibration_parity_audit": {"all_parity_gates_passed": True},
            "latency": {"within_matched_budget_floor": True},
            "layer1_proven_gl3072_invariance": {
                "gl3072_max_rel_err": {
                    "intr_late_agree": 1e-13,
                    "combo_conf_plus_late_agree": 1e-13,
                    "combo_conf_plus_intr_full": 1e-13,
                }
            },
            "layer3_predictors": {
                "intr_late_agree": {
                    "auroc": 0.65,
                    "aurc": 0.20,
                    "paired_vs_conf_margin_tf": {
                        "delta_auroc_boot_mean": -0.01,
                        "delta_aurc_red_ci95": [-0.04, 0.01],
                        "by_matched_coverage": {
                            k: {"cond_risk_reduction_pos_better": 0.01, "mam01_simultaneous_lcb_9875": -0.08}
                            for k in ("50pct", "60pct", "70pct", "80pct")
                        },
                    },
                }
            },
            "layer3_permuted_sham_specificity": {
                "intr_late_agree_vs_permuted_late_agree": {
                    "delta_aurc_red_boot_mean": 0.02,
                    "delta_auroc_boot_mean": 0.05,
                }
            },
        }
        fake_pfs = {
            "invariance": {"verdict": "READY_FOR_CONFIRMATION"},
            "selrank_intr_late_agree": {"verdict": "NO_POSITIVE_PILOT_SIGNAL"},
            "selrisk60_intr_late_agree": {"verdict": "PILOT_EFFECT_BELOW_FLOOR"},
            "brier_vs_conf_permsham": {"verdict": "TARGET_BELOW_EFFECT_FLOOR"},
        }
        gate = evaluate_mam01_assurance_gate(fake_dev, fake_pfs, candidate_names=("intr_late_agree",))
        self.assertEqual(gate["claim_local_gates"]["layer1_geometric_invariance"], "PASS")
        self.assertEqual(gate["confirmation_gate_decision"], "HOLD")
        self.assertEqual(gate["qualifying_selective_candidates"], [])

    def test_live_checkpoints_parity_invariance_and_strict_conf_custody(self) -> None:
        for pfx, ckpt in [("npu42", "nanbeige-4.2-3b-npu"), ("bf16", "nanbeige43-3b-bf16")]:
            par = json.loads((HERE / f"{pfx}_cal_parity_receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(par["checkpoint_id"], ckpt)
            self.assertTrue(par["all_parity_gates_passed"])
            self.assertEqual(par["batched_vs_unpadded_top1_match_rate"], 1.0)

            dev = json.loads((HERE / f"{pfx}_dev_results.json").read_text(encoding="utf-8"))
            self.assertEqual(dev["checkpoint"]["checkpoint_id"], ckpt)
            self.assertEqual(dev["baseline_competence"]["n_roots"], 72)
            self.assertTrue(dev["checkpoint"]["native_schedule_preserved"])
            self.assertFalse(dev["checkpoint"]["steering_or_weight_edits"])
            inv = dev["layer1_proven_gl3072_invariance"]["gl3072_max_rel_err"]
            self.assertLess(inv["combo_conf_plus_intr_full"], 1e-9)
            self.assertLess(inv["schur_dark_var"], 1e-9)

            pf_inv = json.loads((HERE / f"evalmath_{pfx}_dev_invariance_output.json").read_text(encoding="utf-8"))
            self.assertEqual(pf_inv["pilot_worlds"], 72)
            self.assertEqual(pf_inv["verdict"], "READY_FOR_CONFIRMATION")

            gate = json.loads((HERE / f"{pfx}_mam01_gate.json").read_text(encoding="utf-8"))
            conf_exists = (HERE / f"{pfx}_conf_results.json").is_file()
            if gate["confirmation_gate_decision"] == "ADVANCE_TO_CONFIRMATION":
                self.assertTrue(conf_exists, f"{pfx} cleared dev gate so conf results must exist")
                conf = json.loads((HERE / f"{pfx}_conf_results.json").read_text(encoding="utf-8"))
                self.assertEqual(conf["baseline_competence"]["n_roots"], 72)
            else:
                self.assertEqual(gate["confirmation_gate_decision"], "HOLD")
                self.assertFalse(conf_exists, f"{pfx} returned HOLD so sealed conf split MUST remain unopened!")


if __name__ == "__main__":
    unittest.main()
