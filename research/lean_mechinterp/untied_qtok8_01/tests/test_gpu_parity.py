"""GPU bit-for-bit parity gate on ONE saved #427 exact-integer reference fixture (untied seed 101).

Must pass with 0 bit mismatches before batching fresh untied roots on GPU.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
LVMI_DIR = HERE.parent / "lvmi02"
COMP_DIR = HERE.parent / "comp_robust01"
for p in (str(HERE), str(LVMI_DIR), str(COMP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core as comp_core  # noqa: E402
import gpu_engine  # noqa: E402
from model import persistent_state_radius_sq, resume_from_v1_to_v2, resume_from_v2_to_logits, visit1_state, visit2_state  # noqa: E402
from task import DEV_OPS, DEV_RESET_OPS, V1_CANONICAL_4, V2_RECIPIENTS, apply_op, v1_state_of, v2_donor_index_for_state, v2_state_of  # noqa: E402
from transport import add_persistent_delta, apply_upstream_bundle, l2_sq  # noqa: E402


class GPUBitExactParityGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for GPU-first bit-exact parity gate")
        cls.device = torch.device("cuda")
        cls.model_path = LVMI_DIR / "results" / "development" / "untied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        cls.mdl = json.loads(cls.model_path.read_text(encoding="utf-8"))
        pr_427 = json.loads((COMP_DIR / "results" / "per_root_results.json").read_text(encoding="utf-8"))
        cls.ref_427 = [r for r in pr_427["architectures"]["untied"] if r["seed"] == 101][0]

    def test_01_bit_exact_logits_v1_v2_v3_vs_lvmi02_python(self):
        gmdl = gpu_engine.BatchedGPUExactModel([self.mdl], device=self.device)
        rng = random.Random(101)
        v1_list = [visit1_state(self.mdl, (p[0], p[1], p[2])) for p in V2_RECIPIENTS]
        c1 = [[rng.randrange(-40, 41) for _ in range(24)] for _ in V2_RECIPIENTS]
        c2 = [[rng.randrange(-40, 41) for _ in range(24)] for _ in V2_RECIPIENTS]

        v1_t = torch.tensor([v1_list], dtype=torch.float64, device=self.device)
        c1_t = torch.tensor([c1], dtype=torch.float64, device=self.device)
        c2_t = torch.tensor([c2], dtype=torch.float64, device=self.device)
        op2_t = torch.stack([gmdl.op_embs[p[3]] for p in V2_RECIPIENTS], dim=0).unsqueeze(0)

        h1_p = gpu_engine.add_persistent_delta_gpu(v1_t, c1_t)
        h2_p = gmdl.step_visit_full(h1_p, op2_t, 1)
        h2_tot = gpu_engine.add_persistent_delta_gpu(h2_p, c2_t)
        lg_gpu = gmdl.v2_to_dev_logits(h2_tot)[0].cpu().tolist()

        for r_idx, p2 in enumerate(V2_RECIPIENTS):
            py_h1 = add_persistent_delta(v1_list[r_idx], c1[r_idx])
            py_h2 = add_persistent_delta(resume_from_v1_to_v2(self.mdl, py_h1, p2[3]), c2[r_idx])
            for oi, op in enumerate(DEV_OPS):
                py_lg = resume_from_v2_to_logits(self.mdl, py_h2, op)
                self.assertEqual(lg_gpu[r_idx][oi], py_lg, f"logit mismatch r={r_idx} op={op}")

    def test_02_bit_exact_match_against_pr427_saved_fixture_module_a_and_b(self):
        gmdl = gpu_engine.BatchedGPUExactModel([self.mdl], device=self.device)
        v1_canon = [visit1_state(self.mdl, p) for p in V1_CANONICAL_4]
        v1_r = [visit1_state(self.mdl, (p[0], p[1], p[2])) for p in V2_RECIPIENTS]
        v2_all = [visit2_state(self.mdl, p) for p in V2_RECIPIENTS]
        opp_pairs = [(r, s) for r, p2 in enumerate(V2_RECIPIENTS) for s in range(4) if s != v2_state_of(p2)]

        d_nar, d_qtok_n, d_brd_n, d_brd_f = [], [], [], []
        for r_idx, s_star in opp_pairs:
            d_idx = v2_donor_index_for_state(s_star, r_idx)
            _, dn = apply_upstream_bundle(v2_all[r_idx], v2_all[d_idx], ("query_subspace",))
            _, dq = apply_upstream_bundle(v2_all[r_idx], v2_all[d_idx], ("query_subspace", "query_complement"))
            _, db = apply_upstream_bundle(v2_all[r_idx], v2_all[d_idx], ("query_subspace", "query_complement", "token_0", "token_1"))
            t_n = l2_sq(dn)
            dq_m, _ = comp_core.match_integer_dose(dq, comp_core.SUPPORTS_V2["qtok_8d"], t_n)
            db_m, _ = comp_core.match_integer_dose(db, comp_core.SUPPORTS_V2["broad_24d"], t_n)
            d_nar.append(dn)
            d_qtok_n.append(dq_m)
            d_brd_n.append(db_m)
            d_brd_f.append(db)

        v1_base = torch.tensor([[v1_r[r] for r, _ in opp_pairs]], dtype=torch.float64, device=self.device)
        v1_alt = torch.tensor([[v1_canon[(v1_state_of((V2_RECIPIENTS[r][0], V2_RECIPIENTS[r][1], V2_RECIPIENTS[r][2])) + 2) % 4] for r, _ in opp_pairs]], dtype=torch.float64, device=self.device)
        v2_base = torch.tensor([[v2_all[r] for r, _ in opp_pairs]], dtype=torch.float64, device=self.device)
        v2_alt = torch.tensor([[v2_all[v2_donor_index_for_state((v2_state_of(V2_RECIPIENTS[r]) + 2) % 4, r)] for r, _ in opp_pairs]], dtype=torch.float64, device=self.device)
        op2_embs = torch.stack([gmdl.op_embs[V2_RECIPIENTS[r][3]] for r, _ in opp_pairs], dim=0).unsqueeze(0)
        rev_t = torch.tensor(comp_core.build_target_tuples("real_target", [s for _, s in opp_pairs]), dtype=torch.int64, device=self.device).unsqueeze(0)
        rst_t = torch.tensor([[apply_op(s, op) for op in DEV_RESET_OPS] for _, s in opp_pairs], dtype=torch.int64, device=self.device).unsqueeze(0)
        v2_rads = torch.tensor([[math.sqrt(persistent_state_radius_sq(v2_all[r])) for r, _ in opp_pairs]], dtype=torch.float64, device=self.device)

        # Module A exact counts match #427 bit-for-bit
        for arm_name, d_list in (
            ("v2_narrow_2d", d_nar),
            ("v2_qtok_8d_at_narrow_dose", d_qtok_n),
            ("v2_broad_24d_at_narrow_dose", d_brd_n),
            ("v2_broad_24d_full_diagnostic", d_brd_f),
        ):
            d_t = torch.tensor([d_list], dtype=torch.float64, device=self.device)
            h2_ed = gpu_engine.add_persistent_delta_gpu(v2_base, d_t)
            rev_ok = int((gmdl.v2_to_rev_logits(h2_ed).argmax(dim=-1) == rev_t).all(dim=-1).sum().item())
            rst_ok = int((gmdl.v2_to_rst_logits(h2_ed).argmax(dim=-1) == rst_t).all(dim=-1).sum().item())
            ref_a = self.ref_427["module_a_width_vs_dose"][arm_name]
            self.assertEqual(rev_ok, ref_a["rev_sim_correct"], f"Module A rev_sim mismatch on {arm_name}")
            self.assertEqual(rst_ok, ref_a["rst_sim_correct"], f"Module A rst_sim mismatch on {arm_name}")

        # Module B exhaustive complement (eps=0.15) exact counts match #427 bit-for-bit on v2_only & joint_v1_v2!
        b_sq = (torch.round(0.15 * v2_rads) ** 2)
        for arm_name, d_list, sup in (
            ("v2_narrow_2d", d_nar, comp_core.SUPPORTS_V2["narrow_2d"]),
            ("v2_qtok_8d_at_narrow_dose", d_qtok_n, comp_core.SUPPORTS_V2["qtok_8d"]),
        ):
            d_t = torch.tensor([d_list], dtype=torch.float64, device=self.device)
            for scope in ("v2_only", "joint_v1_v2"):
                v1_b, v2_b = comp_core.active_anatomical_blocks(sup, scope)
                ex = gpu_engine.evaluate_exhaustive_complement_gpu(
                    gmdl, v1_base, v1_alt, v2_base, v2_alt, op2_embs,
                    d_t, v1_b, v2_b, sup, rev_t, rst_t, b_sq,
                )
                ref_b = self.ref_427["module_b_complement_challenge"][arm_name]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]
                self.assertEqual(int(ex["rev_sim_mask"].sum().item()), ref_b["rev_sim_correct"], f"Module B exhaustive mismatch {arm_name} {scope}")
                self.assertEqual(ex["n_configs_enumerated"], ref_b["n_configs_enumerated"])

    def test_03_fresh_saved_models_bit_exact_gpu_replay(self):
        pr_path = HERE / "results" / "per_root_results.json"
        if not pr_path.exists():
            self.skipTest("fresh results not yet generated")
        pr = json.loads(pr_path.read_text(encoding="utf-8"))
        # Spot-verify bit-exact replay on fresh seeds 201 and 202 against both lvmi02/model.py and per_root_results.json
        fresh_mdls = [
            json.loads((HERE / "results" / "fresh_models" / f"seed_{s}" / "model.json").read_text(encoding="utf-8"))
            for s in (201, 202)
        ]
        gmdl = gpu_engine.BatchedGPUExactModel(fresh_mdls, device=self.device)
        v2_all = [[visit2_state(m, p) for p in V2_RECIPIENTS] for m in fresh_mdls]
        opp_pairs = [(r, s) for r, p2 in enumerate(V2_RECIPIENTS) for s in range(4) if s != v2_state_of(p2)]
        v2_base = torch.tensor([[v2_all[ri][r] for r, _ in opp_pairs] for ri in range(2)], dtype=torch.float64, device=self.device)
        rev_t = torch.tensor(comp_core.build_target_tuples("real_target", [s for _, s in opp_pairs]), dtype=torch.int64, device=self.device).unsqueeze(0).expand(2, len(opp_pairs), 4)
        lg_gpu_all = gmdl.v2_to_dev_logits(torch.tensor(v2_all, dtype=torch.float64, device=self.device)).cpu().tolist()
        d_q_all = []
        for ri, seed in enumerate((201, 202)):
            for r_idx, p2 in enumerate(V2_RECIPIENTS):
                for oi, op in enumerate(DEV_OPS):
                    self.assertEqual(lg_gpu_all[ri][r_idx][oi], resume_from_v2_to_logits(fresh_mdls[ri], v2_all[ri][r_idx], op))
            d_q = []
            for r_idx, s_star in opp_pairs:
                d_idx = v2_donor_index_for_state(s_star, r_idx)
                _, dn = apply_upstream_bundle(v2_all[ri][r_idx], v2_all[ri][d_idx], ("query_subspace",))
                _, dq = apply_upstream_bundle(v2_all[ri][r_idx], v2_all[ri][d_idx], ("query_subspace", "query_complement"))
                dq_m, _ = comp_core.match_integer_dose(dq, comp_core.SUPPORTS_V2["qtok_8d"], l2_sq(dn))
                d_q.append(dq_m)
            d_q_all.append(d_q)
        h2_ed = gpu_engine.add_persistent_delta_gpu(v2_base, torch.tensor(d_q_all, dtype=torch.float64, device=self.device))
        got_ok = (gmdl.v2_to_rev_logits(h2_ed).argmax(dim=-1) == rev_t).all(dim=-1).sum(dim=-1).cpu().tolist()
        for ri, seed in enumerate((201, 202)):
            ref_r = [r for r in pr["roots"] if r["seed"] == seed][0]
            self.assertEqual(got_ok[ri], ref_r["module_1_location_and_dose"]["v2_qtok_8d_at_narrow_dose"]["rev_sim_correct"])


if __name__ == "__main__":
    unittest.main()
