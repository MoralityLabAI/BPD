"""CPU regression tests for BPD-NR02 numerical perturbation amplification gym."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from research.bpd_foundations.rlt_gpu04 import experiment as gpu04_exp
from research.bpd_foundations.rlt_gpu04.nr02 import analyze, gym

REPO_ROOT = Path(__file__).resolve().parents[4]
REF_A_COMMITTED = (
    REPO_ROOT
    / "research"
    / "bpd_foundations"
    / "rlt_gpu04"
    / "nr01"
    / "results"
    / "WIN_RTX5080_CPU_REF_20261210"
    / "transfer"
    / "cpu-reference"
    / "cpu-reference-1262410.npz"
)


def _make_synthetic_bundle_pair(tmp: Path) -> tuple[Path, Path]:
    """Create a synthetic B bundle by adding small known FP32 perturbations to committed A."""
    assert REF_A_COMMITTED.exists(), f"missing committed ref A: {REF_A_COMMITTED}"
    a_path = tmp / "ref_a.npz"
    b_path = tmp / "ref_b.npz"
    with np.load(REF_A_COMMITTED, allow_pickle=False) as z:
        data_a = {k: np.array(z[k], copy=True) for k in z.files}
    np.savez(a_path, **data_a)

    rng = np.random.default_rng(20261210)
    data_b = {k: np.array(v, copy=True) for k, v in data_a.items()}
    for k in sorted(data_b):
        if k.startswith("03_teacher_final/weight.") and any(
            t in k for t in ("embed_tokens", "layers.0.", "lm_head")
        ):
            arr = data_b[k].astype(np.float64)
            data_b[k] = (arr + rng.normal(0.0, 1e-6, size=arr.shape)).astype(np.float32)
        elif k in (
            "04_prefix_states/train_H",
            "04_prefix_states/train_L",
            "04_prefix_states/held_H",
            "04_prefix_states/held_L",
        ):
            arr = data_b[k].astype(np.float64)
            data_b[k] = (arr + rng.normal(0.0, 2e-5, size=arr.shape)).astype(np.float32)
    np.savez(b_path, **data_b)
    return a_path, b_path


class TestNR02Gym(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_schedule_counts_and_synthetic_labels(self) -> None:
        sched = gym.build_schedule(smoke=False)
        self.assertEqual(len(sched), 102)
        p1 = [s for s in sched if s["phase"] == 1]
        p2 = [s for s in sched if s["phase"] == 2]
        self.assertEqual(len(p1), 12)
        self.assertEqual(len(p2), 90)
        # Coherent controls are not synthetic; crossed controls and perturbations are synthetic
        for s in p1:
            if s["condition"].startswith("crossed_"):
                self.assertTrue(s["synthetic_diagnostic"])
            else:
                self.assertFalse(s["synthetic_diagnostic"])
        for s in p2:
            self.assertTrue(s["synthetic_diagnostic"])
        # 2 families x 5 scales x 9 directions
        combos = {(s["family"], s["scale"], s["direction"]) for s in p2}
        self.assertEqual(len(combos), 90)

    def test_committed_ref_a_sha_and_perturbation_norms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a_path, b_path = _make_synthetic_bundle_pair(Path(td))
            ba = gym.load_bundle(REF_A_COMMITTED, expected_sha256=gym.EXPECTED_SHA_A)
            bb = gym.load_bundle(b_path, expected_sha256=None)
            gym.verify_bundle_pair(ba, bb)
            disp = gym.measure_displacement(ba, bb)
            self.assertEqual(disp["teacher_weights"]["active_tensors"], 6)
            self.assertEqual(disp["prefix_states"]["active_tensors"], 4)

            # Measured scale=1.0 recovers B byte-for-byte
            tw_m, px_m, meta_m = gym.apply_perturbation(ba, bb, "teacher_weights", 1.0, "measured")
            for k in ba["teacher_weights"]:
                self.assertTrue(np.array_equal(tw_m[k], bb["teacher_weights"][k]), k)
            for k in ba["prefix"]:
                self.assertTrue(np.array_equal(px_m[k], ba["prefix"][k]), k)
            self.assertAlmostEqual(meta_m["cosine_to_measured"], 1.0, places=5)

            # Random direction is deterministic, norm-matched, and preserves discrete states & zero-delta weights
            tw_r1, px_r1, meta_r1 = gym.apply_perturbation(ba, bb, "teacher_weights", 2.0, "rand3")
            tw_r2, _, _ = gym.apply_perturbation(ba, bb, "teacher_weights", 2.0, "rand3")
            for k in ba["teacher_weights"]:
                self.assertTrue(np.array_equal(tw_r1[k], tw_r2[k]))
            self.assertTrue(np.array_equal(tw_r1["H_init"], ba["teacher_weights"]["H_init"]))
            self.assertTrue(np.array_equal(px_r1["train_state"], ba["prefix"]["train_state"]))
            self.assertTrue(np.array_equal(px_r1["held_state"], ba["prefix"]["held_state"]))
            self.assertAlmostEqual(meta_r1["realized_to_target_ratio"], 1.0, delta=0.05)

            # Prefix perturbation keeps teacher weights fixed
            tw_p, px_p, meta_p = gym.apply_perturbation(ba, bb, "prefix_states", 1.0, "measured")
            for k in ba["teacher_weights"]:
                self.assertTrue(np.array_equal(tw_p[k], ba["teacher_weights"][k]))
            for k in gym.PREFIX_FLOAT_KEYS:
                self.assertTrue(np.array_equal(px_p[k], bb["prefix"][k]))
            self.assertAlmostEqual(meta_p["cosine_to_measured"], 1.0, places=5)

    def test_exact_rollout_parity_with_gpu04(self) -> None:
        ba = gym.load_bundle(REF_A_COMMITTED, expected_sha256=gym.EXPECTED_SHA_A)
        m = gym.restore_teacher(ba["teacher_weights"])
        lens = gym.restore_lens(ba["lens_weights"])
        tokens = torch.from_numpy(ba["tokens"].copy())
        h = torch.from_numpy(ba["prefix"]["held_H"].copy())
        l = torch.from_numpy(ba["prefix"]["held_L"].copy())
        s = torch.from_numpy(ba["prefix"]["held_state"].copy())
        target = 1 - s
        alpha = torch.full((len(l),), 0.5)
        d_fn = lambda x, y, j: lens(x, y)[-1]

        with torch.no_grad():
            p_orig, cert_orig, st_orig = gpu04_exp.rollout(m, h, l, tokens, target, d_fn, alpha, record=True)
            p_nr02, cert_nr02, st_nr02 = gym.instrumented_rollout(
                m, h, l, tokens, target, d_fn, alpha, record=True, capture_trace=True
            )
        self.assertTrue(torch.equal(p_orig, p_nr02))
        self.assertEqual(cert_orig["geometry"], cert_nr02["geometry"])
        self.assertTrue(torch.equal(st_orig["L0"], st_nr02["L0"]))
        self.assertTrue(torch.equal(st_orig["L1"], st_nr02["L1"]))
        self.assertTrue(torch.equal(st_orig["L1_edit"], st_nr02["L1_edit"]))
        self.assertIn("H2", st_nr02)
        self.assertIn("tan0", st_nr02)

    def test_tamper_and_nonfinite_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a_path, b_path = _make_synthetic_bundle_pair(Path(td))
            with self.assertRaises(ValueError):
                gym.load_bundle(a_path, expected_sha256="0" * 64)
            ba = gym.load_bundle(a_path)
            bb = gym.load_bundle(b_path)
            bb["tokens"][0] = (bb["tokens"][0] + 1) % 10
            with self.assertRaises(ValueError):
                gym.verify_bundle_pair(ba, bb)
            bb2 = gym.load_bundle(b_path)
            bb2["prefix"]["held_H"][0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                gym.apply_perturbation(ba, bb2, "prefix_states", 1.0, "measured")

    def test_end_to_end_cpu_smoke_and_analyze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            a_path, b_path = _make_synthetic_bundle_pair(tmp)
            run_out = tmp / "cpu-smoke"
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "research.bpd_foundations.rlt_gpu04.nr02.gym",
                "--ref-a",
                str(a_path),
                "--ref-b",
                str(b_path),
                "--skip-sha-check",
                "--device",
                "cpu",
                "--smoke",
                "--out",
                str(run_out),
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)

            receipt = json.loads((run_out / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["completed_fits"], 5)
            self.assertTrue(receipt["parity"]["argmax_equal"])
            self.assertTrue(receipt["confirmation_sealed"])

            # Verify pre_refit and amplification are populated on perturbation fits
            pert_rec = json.loads((run_out / "fits" / "smoke_pert_tw_1p00_measured.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(pert_rec["pre_refit"])
            self.assertIn("pre_refit", pert_rec["amplification"])
            self.assertIn("post_refit", pert_rec["amplification"])
            self.assertEqual(len(pert_rec["post_refit"]["arms"]), 14)

            # Run analyzer & SVG plot generator
            res_dir = tmp / "results"
            plot_dir = tmp / "plots"
            cmd_a = [
                sys.executable,
                "-B",
                "-m",
                "research.bpd_foundations.rlt_gpu04.nr02.analyze",
                str(run_out),
                "--out-results",
                str(res_dir),
                "--out-plots",
                str(plot_dir),
            ]
            res_a = subprocess.run(cmd_a, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(res_a.returncode, 0, msg=res_a.stdout + "\n" + res_a.stderr)
            self.assertTrue((res_dir / "SUMMARY.json").exists())
            self.assertTrue((res_dir / "RESULTS.md").exists())
            self.assertTrue((res_dir / "all_fits_table.csv").exists())
            self.assertTrue((res_dir / "all_fits_table.json").exists())
            for svg in (
                "phase1_controls.svg",
                "perturbation_response_curves.svg",
                "amplification_decomposition.svg",
                "stage_amplification_ratios.svg",
                "optimizer_bifurcation_trajectory.svg",
            ):
                p = plot_dir / svg
                self.assertTrue(p.exists(), svg)
                self.assertIn("<svg", p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
