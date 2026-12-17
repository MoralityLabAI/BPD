"""CPU unit tests for the CAPSPIKE-04 pipeline (fresh codec, structured codas, Prelude-Core-Coda, BPD dose match, fresh stream)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
CAPSPIKE03_DIR = THIS_DIR.parents[0] / "capspike03"
for p in (str(THIS_DIR), str(CAPSPIKE03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gym_v2
import coda
from capspike04_dataset import (
    CAPSPIKE04_EVAL_SALT,
    CAPSPIKE04_TRAIN_SALT,
    fit_table_restricted_analytical,
    parse_strict_id_selection,
    scan_candidate_table,
)
from phase2_structured_coda import (
    IndependentMLPCoda,
    PermEquivDeepSetsCoda,
    RecurrentTiedCoda,
    SelfAttnCoda,
    UntiedDepthControlCoda,
    build_world_coda_tensors,
    count_params,
    decode_and_compile_coda,
)
from phase3_datagoblin_integration import IntegratedBackboneCoda
from phase6_fresh_stream_pocketgoblin import PocketGoblinSkillRegistry


class TestCapspike04(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.world = gym_v2.make_world_v2("dev", 0, salt="capspike04-unittest-salt-v1")
        cls.public = gym_v2.packet_v2(cls.world)
        _, cls.packet, cls.scan_meta = scan_candidate_table(cls.public, top_k=4)
        cls.ana = fit_table_restricted_analytical(cls.public, cls.packet)
        cls.row = {
            "episode_id": cls.world["episode_id"],
            "split": cls.world["split"],
            "family": cls.world["family"],
            "p": int(cls.packet["p"]),
            "k_support": int(cls.public["support"][0]["task"]["k"]),
            "packet": cls.packet,
            "arm_D1_compact_ids": cls.ana["compact_ids"],
            "world": cls.world,
        }
        cls.tens = build_world_coda_tensors(cls.row)

    def test_fresh_salts_disjoint_and_strict_id_parser(self) -> None:
        self.assertNotEqual(CAPSPIKE04_TRAIN_SALT, CAPSPIKE04_EVAL_SALT)
        self.assertGreater(len(self.packet["candidates"]), 0)
        self.assertLessEqual(len(self.packet["candidates"]), 64)

        # Valid D1 selection round-trips strictly through compile_ids
        raw_ok = json.dumps(self.ana["compact_ids"], separators=(",", ":"))
        p_ok = parse_strict_id_selection(raw_ok, self.packet, completed=True)
        self.assertTrue(p_ok["valid"])

        # Reject duplicate IDs, zero weight, out-of-range ID, and truncation
        self.assertFalse(parse_strict_id_selection("[[0,1],[0,2]]", self.packet, completed=True)["valid"])
        self.assertFalse(parse_strict_id_selection("[[0,0]]", self.packet, completed=True)["valid"])
        self.assertFalse(parse_strict_id_selection("[[999,1]]", self.packet, completed=True)["valid"])
        self.assertFalse(parse_strict_id_selection("[[0,1]]", self.packet, completed=False)["valid"])
        # Empty [] is valid intentional abstention
        p_ab = parse_strict_id_selection("[]", self.packet, completed=True)
        self.assertTrue(p_ab["valid"])
        self.assertTrue(p_ab["intentional_abstain"])

    def test_five_coda_architectures_param_budgets_and_compiler(self) -> None:
        in_dim = int(self.tens["feats"].shape[-1])
        models = [
            IndependentMLPCoda(in_dim=in_dim, d=32),
            PermEquivDeepSetsCoda(in_dim=in_dim, d=32),
            SelfAttnCoda(in_dim=in_dim, d=32),
            RecurrentTiedCoda(in_dim=in_dim, d=40, depth=4),
            UntiedDepthControlCoda(in_dim=in_dim, d=24, depth=4),
        ]
        for mdl in models:
            self.assertLess(count_params(mdl), 64000)
            mdl.eval()
            with torch.no_grad():
                out = mdl(self.tens["feats"], self.tens["edges"])
            dec = decode_and_compile_coda(out, self.packet)
            self.assertTrue(dec["valid"])
            gym_v2.parse_program_v2(dec["program"], int(self.packet["p"]))

        # RecurrentTiedCoda trace & variable depth rollout L in {1, 2, 4, 8}
        rec = RecurrentTiedCoda(in_dim=in_dim, d=40, depth=4).eval()
        for L in (1, 2, 4, 8):
            with torch.no_grad():
                out = rec(self.tens["feats"], self.tens["edges"], depth=L, return_trace=True)
            self.assertEqual(len(out["states"]), L + 1)
            self.assertEqual(len(out["writes"]), L)
            self.assertEqual(len(out["loop_outputs"]), L)

    def test_permutation_equivariance_set_and_recurrent_codas(self) -> None:
        in_dim = int(self.tens["feats"].shape[-1])
        m = self.tens["feats"].shape[0]
        perm = torch.randperm(m, generator=torch.Generator().manual_seed(7))
        f_p = self.tens["feats"][perm]
        e_p = self.tens["edges"][perm][:, perm]

        for mdl in (
            PermEquivDeepSetsCoda(in_dim=in_dim, d=24).eval(),
            SelfAttnCoda(in_dim=in_dim, d=24).eval(),
            RecurrentTiedCoda(in_dim=in_dim, d=24, depth=4).eval(),
        ):
            with torch.no_grad():
                o1 = mdl(self.tens["feats"], self.tens["edges"])
                o2 = mdl(f_p, e_p)
            sel_diff = float((o1["select_logits"][perm] - o2["select_logits"]).abs().max().item())
            ab_diff = float((o1["abstain_logit"] - o2["abstain_logit"]).abs().item())
            self.assertLess(sel_diff, 1e-4)
            self.assertLess(ab_diff, 1e-4)

    def test_integrated_backbone_coda_zero_output_tokens(self) -> None:
        in_dim = int(self.tens["feats"].shape[-1])
        m = self.tens["feats"].shape[0]
        fake_z = torch.randn(m, 64)
        for mode in ("lm_only", "hybrid"):
            mdl = IntegratedBackboneCoda(lm_dim=64, num_dim=in_dim, d=24, coda_depth=2, mode=mode)
            out = mdl(fake_z, self.tens["feats"], self.tens["edges"])
            dec = decode_and_compile_coda(out, self.packet)
            self.assertTrue(dec["valid"])

    def test_bpd_physical_dose_matching_and_orthogonality(self) -> None:
        in_dim = int(self.tens["feats"].shape[-1])
        rec = RecurrentTiedCoda(in_dim=in_dim, d=32, depth=4).eval()
        with torch.no_grad():
            tr = rec(self.tens["feats"], self.tens["edges"], return_trace=True)
        W = tr["writes"][0]["total_write"]  # [M, 32]
        _, _, Vh = torch.linalg.svd(W - W.mean(dim=0, keepdim=True), full_matrices=False)
        U = Vh[:4].T.contiguous()
        delta_bpd = -((W @ U) @ U.T)
        norm_bpd = float(delta_bpd.norm().item())

        noise = torch.randn_like(W)
        noise = noise - (noise @ U) @ U.T
        delta_sham = noise * (norm_bpd / (float(noise.norm().item()) + 1e-12))

        self.assertLess(abs(float(delta_sham.norm().item()) - norm_bpd), 1e-5)
        self.assertLess(float((delta_sham @ U).abs().max().item()), 1e-5)

    def test_fresh_stream_zero_overlap_and_registry_lifecycle(self) -> None:
        eps = coda.fresh_stream(gym_v2.make_world_v2, "dev", 0, "capspike04-ut-stream", repeats=5)
        hashes = [coda.digest(q["task"]) for ep in eps for q in ep["query"]]
        self.assertEqual(len(hashes), 20)
        self.assertEqual(len(set(hashes)), 20)

        reg = PocketGoblinSkillRegistry()
        reg.register("k1", {"terms": []}, provenance="test", discovery_ns=1000)
        ent, ret_ns = reg.retrieve("k1")
        self.assertIsNotNone(ent)
        self.assertGreaterEqual(ret_ns, 0)
        reg.update_repaired("k1", self.ana["compact_json"], discovery_ns=500)
        self.assertEqual(reg._skills["k1"]["repairs"], 1)
        reg.quarantine("k1")
        self.assertEqual(reg._skills["k1"]["status"], "quarantined")


if __name__ == "__main__":
    unittest.main()
