"""Public synthetic and PKNT III positive, negative, and unknown counterexample fixtures.

Generates 15 self-contained, deterministic JSON certificates covering:
- Positive exact tied MLP + PKNT III Seed 0 + contractive approx decision-safe circuits
- Negative fixtures: invalid permutation, illegal ReLU sign flip, singular state gauge,
  inconsistent visit assignments (tied diagonal failure), Abelian F_2^m sign-flip cocycle,
  Nonabelian Scott factor-graph cycle (ADS26 Lemma 5.15), structurally similar yet
  behaviorally different expansive circuit, behaviorally identical yet non-isomorphic circuit,
  understated Lipschitz claim, incomplete evidence, tampered BLAKE3 commitment, and
  honest commitment over semantically invalid witness (commitment != semantics!)
- Unknown fixture: approximate perturbation within tolerance whose propagated bound crosses margin.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from circuits import (
    apply_pknt_gauge,
    apply_tied_gauge_to_mlp_circuit,
    certify_step_lipschitz_inf,
    commit_circuit,
    commit_witness,
    eye_q,
    mat_det_and_inv,
    parse_mlp_circuit,
    parse_pknt_circuit,
    q_to_json,
    replay_mlp_exact,
    serialize_mlp_circuit,
    serialize_pknt_circuit,
)
from verifier import CERT_SCHEMA_VERSION, verify_certificate


def _make_base_tied_mlp(activation: str = "odd_cubic", alpha_res: Fraction = Fraction(1, 2), scale: Fraction = Fraction(1, 4)) -> dict[str, Any]:
    """Deterministic 2D state, 4-unit hidden, 3-visit tied recurrent circuit."""
    blk = {
        "W_in": [
            [scale, Fraction(-1, 8)],
            [Fraction(1, 8), scale],
            [Fraction(-1, 4), Fraction(1, 8)],
            [Fraction(1, 8), Fraction(-1, 4)],
        ],
        "b_in": [Fraction(1, 8), Fraction(-1, 8), Fraction(1, 16), Fraction(-1, 16)],
        "W_out": [
            [Fraction(1, 4), Fraction(-1, 8), Fraction(1, 8), Fraction(-1, 16)],
            [Fraction(-1, 8), Fraction(1, 4), Fraction(-1, 16), Fraction(1, 8)],
        ],
        "b_out": [Fraction(1, 8), Fraction(-1, 16)],
        "B_inp": [
            [Fraction(1, 2), Fraction(0)],
            [Fraction(0), Fraction(1, 2)],
        ],
        "alpha_res": alpha_res,
    }
    return {
        "family": "recurrent_mlp_v1",
        "state_dim": 2,
        "hidden_dim": 4,
        "input_dim": 2,
        "activation": activation,
        "schedule": ["R", "R", "R"],
        "blocks": {"R": blk},
        "E_in": [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
        "r": [Fraction(1), Fraction(1, 2)],
        "rb": Fraction(1, 4),
    }


def _pack_mlp_cert(
    c1: dict[str, Any],
    c2: dict[str, Any],
    G_list: list[list[list[Fraction]]],
    G_inv_list: list[list[list[Fraction]]],
    visit_gauges: list[dict[str, Any]],
    mode: str = "exact",
    state_subgroup: str = "gl",
    error_bounds: dict[str, Any] | None = None,
    extra_witness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    c1_s = serialize_mlp_circuit(c1, include_commitment=True)
    c2_s = serialize_mlp_circuit(c2, include_commitment=True)
    wit: dict[str, Any] = {
        "state_subgroup": state_subgroup,
        "state_gauges": [[[q_to_json(v) for v in row] for row in G] for G in G_list],
        "state_gauge_inverses": [[[q_to_json(v) for v in row] for row in Gi] for Gi in G_inv_list],
        "visit_block_gauges": visit_gauges,
    }
    if extra_witness:
        wit.update(extra_witness)
    cert: dict[str, Any] = {
        "schema_version": CERT_SCHEMA_VERSION,
        "mode": mode,
        "circuit_1": c1_s,
        "circuit_2": c2_s,
        "witness": wit,
        "commitments": {
            "circuit_1_blake3": commit_circuit(c1_s),
            "circuit_2_blake3": commit_circuit(c2_s),
            "witness_blake3": commit_witness(wit),
        },
    }
    if error_bounds is not None:
        cert["error_bounds"] = error_bounds
    return cert


def _load_pknt_seed0() -> dict[str, Any]:
    """Pinned frozen PKNT III Seed 0 weights (from stego-bench@a10e2082, denominator 4096)."""
    # Embedded directly from antiStego/PianoKeyNeckTie/gain/models.json (seed 0) so BPD fixture suite
    # is self-contained without hardcoding any local machine path; verified byte-exact by tests.
    d = 4096
    raw = {
        "b": [3859, 397, 36, -276, 10, 718],
        "d": [483, -1201],
        "k": [-3847, -531],
        "o": [2997, -3198],
        "q": [4162, -5887],
        "qb": [-162],
        "r": [4098, 5],
        "rb": [1],
        "u": [[-886, 1402], [1183, -404], [-5201, 1078], [3313, 1020], [308, -676], [1683, 1655]],
        "v": [-4249, 5],
        "w": [[-1555, -1654, 3017, -10130, 34, -6694], [159, 2293, 2117, 13684, -395, 2972]],
    }
    def scale(x):
        return [scale(v) for v in x] if isinstance(x, list) else f"{x}/{d}"
    return parse_pknt_circuit({
        "family": "pknt3_attention_v1",
        "horizon": 4,
        "params": {k: scale(v) for k, v in raw.items()},
        "E_in": [[1, 0], [0, 1]],
        "k_ext": scale(raw["k"]),
        "v_ext": scale(raw["v"]),
    })


def build_all_fixtures() -> dict[str, dict[str, Any]]:
    """Return mapping fixture_name -> {'expected_verdict', 'description', 'certificate'}."""
    fixtures: dict[str, dict[str, Any]] = {}

    # Shared unimodular shear G = [[1, 2], [0, 1]] and inverse [[1, -2], [0, 1]]
    G_shear = [[Fraction(1), Fraction(2)], [Fraction(0), Fraction(1)]]
    _, G_shear_inv = mat_det_and_inv(G_shear)
    assert G_shear_inv is not None
    perm4 = [2, 0, 3, 1]
    signs4 = [Fraction(-1), Fraction(1), Fraction(-1), Fraction(1)]

    # 1. POSITIVE: Exact tied odd_cubic MLP with B_4 signed permutation + GL_2 shear
    c1 = _make_base_tied_mlp("odd_cubic")
    c2 = apply_tied_gauge_to_mlp_circuit(c1, G_shear, {"R": (perm4, signs4)})
    vgs = [{"block_id": "R", "perm": perm4, "scales": [q_to_json(s) for s in signs4]} for _ in range(3)]
    fixtures["pos_exact_tied_b4_gl2"] = {
        "expected_verdict": "ACCEPT_EXACT",
        "description": "Exact 3-visit tied odd-cubic circuit under valid B_4 signed permutation and GL_2 shear.",
        "certificate": _pack_mlp_cert(c1, c2, [G_shear] * 4, [G_shear_inv] * 4, vgs, mode="exact"),
    }

    # 2. POSITIVE: Frozen PKNT III Seed 0 under B_6 x (2, 1/4) x GL_2 shear
    pk1 = _load_pknt_seed0()
    perm6 = [3, 5, 0, 4, 1, 2]
    signs6 = [Fraction(-1), Fraction(1), Fraction(-1), Fraction(1), Fraction(1), Fraction(-1)]
    alpha_pk, beta_pk = Fraction(2), Fraction(1, 4)
    pk2 = apply_pknt_gauge(pk1, perm6, signs6, alpha_pk, beta_pk, G_shear)
    pk1_s = serialize_pknt_circuit(pk1, include_commitment=True)
    pk2_s = serialize_pknt_circuit(pk2, include_commitment=True)
    pk_wit = {
        "visit_gauges": [
            {
                "perm": perm6,
                "signs": [q_to_json(s) for s in signs6],
                "alpha": q_to_json(alpha_pk),
                "beta": q_to_json(beta_pk),
                "G": [[q_to_json(v) for v in row] for row in G_shear],
                "G_inv": [[q_to_json(v) for v in row] for row in G_shear_inv],
            }
            for _ in range(4)
        ]
    }
    fixtures["pos_pknt3_seed0_exact_gauge"] = {
        "expected_verdict": "ACCEPT_EXACT",
        "description": "Frozen PKNT III Seed 0 (44 params) under B_6 x (alpha=2, beta=1/4) x GL_2 shear across 4 tied visits.",
        "certificate": {
            "schema_version": CERT_SCHEMA_VERSION,
            "mode": "exact",
            "circuit_1": pk1_s,
            "circuit_2": pk2_s,
            "witness": pk_wit,
            "commitments": {
                "circuit_1_blake3": commit_circuit(pk1_s),
                "circuit_2_blake3": commit_circuit(pk2_s),
                "witness_blake3": commit_witness(pk_wit),
            },
        },
    }

    # 3. POSITIVE: Contractive (L < 1) approximate reconstruction with safe decision margin
    c1_con = _make_base_tied_mlp("odd_cubic", alpha_res=Fraction(1, 4), scale=Fraction(1, 8))
    c2_con = apply_tied_gauge_to_mlp_circuit(c1_con, eye_q(2), {"R": (perm4, signs4)})
    # Add tiny bias perturbation 1/1024; certified L < 1, readout err well below margin 1/4
    c2_con["blocks"]["R"]["b_out"][0] += Fraction(1, 1024)
    L_con = certify_step_lipschitz_inf(c2_con["blocks"]["R"], "odd_cubic", Fraction(2))
    fixtures["pos_approx_contractive_safe"] = {
        "expected_verdict": "ACCEPT_APPROX",
        "description": "Contractive (L < 1) approximate gauge reconstruction whose certified readout error clears the decision margin.",
        "certificate": _pack_mlp_cert(
            c1_con,
            c2_con,
            [eye_q(2)] * 4,
            [eye_q(2)] * 4,
            vgs,
            mode="approx",
            error_bounds={
                "param_tol": "1/256",
                "readout_tol": "1/64",
                "state_radius": "2",
                "input_radius": "1",
                "claimed_lipschitz": q_to_json(L_con),
                "decision_margin": "1/4",
            },
        ),
    }

    # 4. NEGATIVE: Invalid permutation (duplicate index [0, 1, 1, 3])
    bad_vgs = [{"block_id": "R", "perm": [0, 1, 1, 3], "scales": ["1", "1", "1", "1"]} for _ in range(3)]
    fixtures["neg_invalid_permutation_dup"] = {
        "expected_verdict": "REJECT_INVALID_SYMMETRY",
        "description": "Non-bijective permutation [0, 1, 1, 3] with duplicate index.",
        "certificate": _pack_mlp_cert(c1, c2, [G_shear] * 4, [G_shear_inv] * 4, bad_vgs, mode="exact"),
    }

    # 5. NEGATIVE: Illegal sign flip on ReLU activation
    c1_relu = _make_base_tied_mlp("relu")
    c2_relu = copy.deepcopy(c1_relu)
    relu_bad_vgs = [{"block_id": "R", "perm": [0, 1, 2, 3], "scales": ["-1", "1", "1", "1"]} for _ in range(3)]
    fixtures["neg_illegal_relu_sign_flip"] = {
        "expected_verdict": "REJECT_INVALID_SYMMETRY",
        "description": "Negative sign flip (-1) applied to ReLU hidden unit (legal for tanh/odd_cubic, illegal for ReLU).",
        "certificate": _pack_mlp_cert(c1_relu, c2_relu, [eye_q(2)] * 4, [eye_q(2)] * 4, relu_bad_vgs, mode="exact"),
    }

    # 6. NEGATIVE: Singular state gauge (det G = 0)
    G_sing = [[Fraction(1), Fraction(2)], [Fraction(2), Fraction(4)]]
    fixtures["neg_singular_state_gauge"] = {
        "expected_verdict": "REJECT_INVALID_SYMMETRY",
        "description": "Singular 2x2 state basis matrix (det = 0).",
        "certificate": _pack_mlp_cert(c1, c1, [G_sing] * 4, [eye_q(2)] * 4, vgs, mode="exact"),
    }

    # 7. NEGATIVE: Inconsistent visit assignments on tied block (ListIso diagonal failure, CX-4)
    inconsistent_vgs = [
        {"block_id": "R", "perm": perm4, "scales": [q_to_json(s) for s in signs4]},
        {"block_id": "R", "perm": [0, 1, 2, 3], "scales": ["1", "1", "1", "1"]},
        {"block_id": "R", "perm": perm4, "scales": [q_to_json(s) for s in signs4]},
    ]
    fixtures["neg_inconsistent_visit_assignment"] = {
        "expected_verdict": "REJECT_DIAGONAL_CONSISTENCY",
        "description": "Visit 1 assigns a different permutation than Visits 0 and 2 on a tied block (violates diagonal subgroup).",
        "certificate": _pack_mlp_cert(c1, c2, [G_shear] * 4, [G_shear_inv] * 4, inconsistent_vgs, mode="exact"),
    }

    # 8. NEGATIVE: Abelian F_2^m sign-flip cocycle obstruction (ADS26 Sec. 5.4)
    fixtures["neg_abelian_sign_cocycle"] = {
        "expected_verdict": "REJECT_DIAGONAL_CONSISTENCY",
        "description": "ADS26 Sec. 5.4 Abelian F_2^4 sign-flip holonomy mismatch across tied visits.",
        "certificate": _pack_mlp_cert(
            c1,
            c2,
            [G_shear] * 4,
            [G_shear_inv] * 4,
            vgs,
            mode="exact",
            extra_witness={
                "abelian_cocycle": {
                    "width": 4,
                    "local_visit_signs": [[-1, 1, -1, 1], [1, 1, -1, 1], [-1, 1, -1, 1]],
                    "global_sign": [-1, 1, -1, 1],
                    "tied_pairs": [[0, 1], [1, 2]],
                }
            },
        ),
    }

    # 9. NEGATIVE: Nonabelian Scott factor-graph cycle obstruction (ADS26 Lemma 5.15, CX-5)
    fixtures["neg_nonabelian_scott_cycle"] = {
        "expected_verdict": "REJECT_DIAGONAL_CONSISTENCY",
        "description": "ADS26 Lemma 5.15 nonabelian S_5 factor-isomorphism cycle inconsistency.",
        "certificate": _pack_mlp_cert(
            c1,
            c2,
            [G_shear] * 4,
            [G_shear_inv] * 4,
            vgs,
            mode="exact",
            extra_witness={
                "scott_factor_graph": {
                    "degree": 5,
                    "factor_assignments": {
                        "D0": [0, 1, 2, 3, 4],
                        "D1": [0, 1, 2, 3, 4],
                        "D2": [0, 1, 2, 3, 4],
                    },
                    "edges": [
                        {"src": "D0", "dst": "D1", "theta_x": [0, 1, 2, 3, 4], "theta_y": [0, 1, 2, 3, 4]},
                        {"src": "D1", "dst": "D2", "theta_x": [0, 1, 2, 3, 4], "theta_y": [0, 1, 2, 3, 4]},
                        {"src": "D2", "dst": "D0", "theta_x": [1, 0, 2, 3, 4], "theta_y": [0, 1, 2, 3, 4]},
                    ],
                }
            },
        ),
    }

    # 10. NEGATIVE: Structurally similar yet behaviorally different expansive circuit (CX-2)
    c1_exp = _make_base_tied_mlp("odd_cubic", alpha_res=Fraction(2), scale=Fraction(1, 8))
    c2_exp = copy.deepcopy(c1_exp)
    # Perturb b_out by -1/4: small parameter perturbation amplified across 3 visits (L > 2) flips sign!
    c2_exp["blocks"]["R"]["b_out"][0] -= Fraction(1, 2)
    id_vgs = [{"block_id": "R", "perm": [0, 1, 2, 3], "scales": ["1", "1", "1", "1"]} for _ in range(3)]
    L_exp = certify_step_lipschitz_inf(c2_exp["blocks"]["R"], "odd_cubic", Fraction(4))
    fixtures["neg_structurally_similar_behaviorally_different"] = {
        "expected_verdict": "REJECT_RECONSTRUCTION_MISMATCH",
        "description": "Expansive (L > 2) circuit with structurally similar weights whose amplified perturbation flips output sign.",
        "certificate": _pack_mlp_cert(
            c1_exp,
            c2_exp,
            [eye_q(2)] * 4,
            [eye_q(2)] * 4,
            id_vgs,
            mode="approx",
            error_bounds={
                "param_tol": "1/16",
                "readout_tol": "1/4",
                "state_radius": "4",
                "input_radius": "1",
                "claimed_lipschitz": q_to_json(L_exp),
                "decision_margin": "1/2",
            },
        ),
    }

    # 11. NEGATIVE: Behaviorally identical yet NOT structurally isomorphic (CX-1: cancelled neuron pair)
    c1_cx1 = _make_base_tied_mlp("odd_cubic")
    # Zero out units 2 and 3 in c1_cx1; in c2_cx1 give units 2 and 3 equal-and-opposite outputs (+1/2, -1/2)
    # with identical inputs so they cancel identically on ALL inputs and visits, yet are NOT in the B_4 orbit!
    for j in (2, 3):
        c1_cx1["blocks"]["R"]["W_in"][j] = [Fraction(0), Fraction(0)]
        c1_cx1["blocks"]["R"]["b_in"][j] = Fraction(0)
        c1_cx1["blocks"]["R"]["W_out"][0][j] = Fraction(0)
        c1_cx1["blocks"]["R"]["W_out"][1][j] = Fraction(0)
    c2_cx1 = copy.deepcopy(c1_cx1)
    c2_cx1["blocks"]["R"]["W_in"][2] = [Fraction(1, 2), Fraction(1, 4)]
    c2_cx1["blocks"]["R"]["W_in"][3] = [Fraction(1, 2), Fraction(1, 4)]
    c2_cx1["blocks"]["R"]["W_out"][0][2] = Fraction(1, 2)
    c2_cx1["blocks"]["R"]["W_out"][0][3] = Fraction(-1, 2)
    fixtures["neg_behaviorally_equal_not_isomorphic"] = {
        "expected_verdict": "REJECT_RECONSTRUCTION_MISMATCH",
        "description": "CX-1: Two circuits with identical exact I/O on every input (cancelled neuron pair) yet not structurally isomorphic.",
        "certificate": _pack_mlp_cert(c1_cx1, c2_cx1, [eye_q(2)] * 4, [eye_q(2)] * 4, id_vgs, mode="exact"),
    }

    # 12. NEGATIVE: Prover understates Lipschitz constant (anti-spoofing check)
    cert_under_L = copy.deepcopy(fixtures["pos_approx_contractive_safe"]["certificate"])
    cert_under_L["error_bounds"]["claimed_lipschitz"] = "1/100"
    fixtures["neg_lipschitz_understated"] = {
        "expected_verdict": "REJECT_LIPSCHITZ_UNDERSTATED",
        "description": "Prover claims L=0.01 smaller than verifier's independently certified Lipschitz bound.",
        "certificate": cert_under_L,
    }

    # 13. NEGATIVE: Incomplete evidence (missing state_gauge_inverses -> default reject)
    cert_inc = copy.deepcopy(fixtures["pos_exact_tied_b4_gl2"]["certificate"])
    del cert_inc["witness"]["state_gauge_inverses"]
    cert_inc["commitments"]["witness_blake3"] = commit_witness(cert_inc["witness"])
    fixtures["neg_incomplete_evidence"] = {
        "expected_verdict": "REJECT_INCOMPLETE_EVIDENCE",
        "description": "Certificate omits required inverse state gauge matrices (rejected by default).",
        "certificate": cert_inc,
    }

    # 14. NEGATIVE: Tampered BLAKE3 commitment over mathematically valid witness
    cert_tamper = copy.deepcopy(fixtures["pos_exact_tied_b4_gl2"]["certificate"])
    cert_tamper["commitments"]["witness_blake3"] = "0" * 64
    fixtures["neg_tampered_commitment_valid_math"] = {
        "expected_verdict": "REJECT_COMMITMENT_MISMATCH",
        "description": "Mathematically valid gauge witness paired with a tampered BLAKE3 witness commitment.",
        "certificate": cert_tamper,
    }

    # 15. NEGATIVE: Valid BLAKE3 commitment over semantically INVALID witness (CX-6)
    # Note: neg_invalid_permutation_dup ALREADY has valid BLAKE3 commitments over an invalid permutation!
    # We also explicitly label a dedicated fixture highlighting commitment_integrity.all_ok == True while rejected == True.
    cert_comm_ok_sem_bad = copy.deepcopy(fixtures["neg_inconsistent_visit_assignment"]["certificate"])
    fixtures["neg_valid_commitment_invalid_semantics"] = {
        "expected_verdict": "REJECT_DIAGONAL_CONSISTENCY",
        "description": "CX-6: 100% valid BLAKE3 commitments over an inconsistent-visit witness (commitment integrity != semantic validity).",
        "certificate": cert_comm_ok_sem_bad,
    }

    # 16. UNKNOWN: Approximate bound within tolerance, but propagated readout error crosses decision margin
    c1_unk = _make_base_tied_mlp("odd_cubic", alpha_res=Fraction(1, 2), scale=Fraction(1, 8))
    c2_unk = apply_tied_gauge_to_mlp_circuit(c1_unk, eye_q(2), {"R": (perm4, signs4)})
    c2_unk["blocks"]["R"]["b_out"][0] += Fraction(1, 64)
    L_unk = certify_step_lipschitz_inf(c2_unk["blocks"]["R"], "odd_cubic", Fraction(2))
    fixtures["unknown_margin_crossing_approx"] = {
        "expected_verdict": "UNKNOWN_MARGIN_UNRESOLVED",
        "description": "Approximate reconstruction within tolerances, but propagated readout error exceeds small decision margin 1/64 -> abstains cleanly.",
        "certificate": _pack_mlp_cert(
            c1_unk,
            c2_unk,
            [eye_q(2)] * 4,
            [eye_q(2)] * 4,
            vgs,
            mode="approx",
            error_bounds={
                "param_tol": "1/16",
                "readout_tol": "1/2",
                "state_radius": "2",
                "input_radius": "1",
                "claimed_lipschitz": q_to_json(L_unk),
                "decision_margin": "1/64",
            },
        ),
    }

    return fixtures


def write_fixtures(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = build_all_fixtures()
    manifest: dict[str, Any] = {"fixture_count": len(fixtures), "fixtures": {}}
    for name, item in sorted(fixtures.items()):
        path = out_dir / f"{name}.json"
        payload = {
            "name": name,
            "expected_verdict": item["expected_verdict"],
            "description": item["description"],
            "certificate": item["certificate"],
        }
        raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        path.write_text(raw, encoding="utf-8", newline="\n")
        res = verify_certificate(item["certificate"])
        manifest["fixtures"][name] = {
            "file": f"{name}.json",
            "expected_verdict": item["expected_verdict"],
            "actual_verdict": res["verdict"],
            "matched": res["verdict"] == item["expected_verdict"],
            "commitment_all_ok": res["commitment_integrity"].get("all_ok", False),
            "bytes": len(raw.encode("utf-8")),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    summary = write_fixtures(Path(__file__).resolve().parent / "fixtures")
    print(json.dumps(summary, indent=2, sort_keys=True))
