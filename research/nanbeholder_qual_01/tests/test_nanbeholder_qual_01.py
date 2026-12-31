"""CPU unit tests for NANBEHOLDER-QUAL-01 (parameter counts, Pass-0 causality, deconfounding, hygiene)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beholder_model import BEHOLDER_50M_SPEC, SMALL_SPEC, Beholder68BObserver, count_parameters
from run_qual_01 import assert_no_local_paths, evaluate_predictions, fit_env_const_gate
from shard_dataset import ENV_ORDER, CausalPairBank, _extract_left_padded_p0


def test_exact_model_parameter_scales() -> None:
    small = Beholder68BObserver(SMALL_SPEC)
    n_sm = count_parameters(small)
    assert 2_000_000 <= n_sm <= 4_500_000, f"Unexpected Small param count: {n_sm}"

    with torch.device("meta"):
        b50 = Beholder68BObserver(BEHOLDER_50M_SPEC)
        n_50 = count_parameters(b50)
    assert 48_000_000 <= n_50 <= 56_000_000, f"Unexpected Beholder-50M param count: {n_50}"


def test_strict_pass0_causality_and_no_post_decision_leak() -> None:
    # Construct synthetic trajectory where Loop-1 visits (3..5) and post-decision tokens (> dec_rel) are poisoned
    L, dec_rel, K = 40, 20, 16
    wf = np.zeros((L, 6, 34), dtype=np.float16)
    wf[: dec_rel + 1, 0:3, :] = 1.0
    wf[:, 3:6, :] = 999.0        # Loop 1 poisoned
    wf[dec_rel + 1 :, :, :] = -999.0  # Post-decision tokens poisoned

    w_p0, pad = _extract_left_padded_p0(wf, dec_rel, K)
    assert w_p0.shape == (K, 3, 34)
    assert np.all(w_p0 == 1.0)
    assert not np.any(pad)

    model = Beholder68BObserver(SMALL_SPEC).eval()
    with torch.no_grad():
        out = model.forward_pass0_causal(
            torch.from_numpy(w_p0).unsqueeze(0).float(),
            torch.zeros((1, 11), dtype=torch.float32),
            tok_pad_mask=torch.from_numpy(pad).unsqueeze(0),
        )
    assert out["pred_dmargin"].shape == (1,)
    assert out["pred_dh"].shape == (1,)
    assert out["pred_utility"].shape == (1,)
    assert out["pred_blc"].shape == (1, 5)
    # Passing 6 visits into Pass-0 causal head MUST fail closed!
    with pytest.raises(AssertionError):
        model.forward_pass0_causal(torch.zeros((1, K, 6, 34)), torch.zeros((1, 11)))


def test_deconfounded_env_floor_and_hygiene() -> None:
    N = 60
    env_idx = np.repeat(np.arange(len(ENV_ORDER)), 10)
    ver_van = np.zeros(N, dtype=np.int32)
    ver_ebr = np.zeros(N, dtype=np.int32)
    # Env 0 (stagecraft): EBR wins; Env 1 (theysing): Vanilla wins
    ver_ebr[env_idx == 0] = 1
    ver_van[env_idx == 1] = 1
    bank = CausalPairBank(
        wire_p0=np.zeros((N, 8, 3, 34), dtype=np.float16),
        pad_mask=np.zeros((N, 8), dtype=bool),
        coda_p0_11d=np.zeros((N, 11), dtype=np.float32),
        env_idx=env_idx,
        shard_idx=np.zeros(N, dtype=np.int32),
        ver_van=ver_van,
        ver_ebr=ver_ebr,
        cdm=(ver_ebr - ver_van).astype(np.float32),
        dh_p1=-0.2 * (ver_ebr - ver_van).astype(np.float32),
        blc_van=np.zeros(N, dtype=np.int64),
        root_hashes=[f"r{i}" for i in range(N)],
    )
    eg = fit_env_const_gate(bank)
    assert bool(eg[0]) is True and bool(eg[1]) is False
    ev = evaluate_predictions(
        pred_dm=bank.cdm, pred_dh=bank.dh_p1, pred_util=bank.cdm,
        bank=bank, tau_dm=0.0, tau_util=0.0, env_const_gate=eg,
    )
    assert ev["env_id_floor_acc"] == pytest.approx(20.0 / 60.0)
    assert ev["delta_sel_dm_vs_env_floor_pp"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        assert_no_local_paths(r"leaked C:\Users\alice\file.pt")
