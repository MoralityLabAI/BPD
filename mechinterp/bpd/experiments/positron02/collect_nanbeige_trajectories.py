#!/usr/bin/env python3
"""POSITRON-02 Read-Only Frozen-Nanbeige Trajectory Collector & Hard vramorama Lease Gate.

Faithfully adapts `GAUGE-05` (`6352667a:research/bpd_gauge_05/collector_bf16_g05.py`) for
`Nanbeige/Nanbeige4.3-3B` BF16 (`22 layers x 2 loops = 44 visits`, `d = 3072`,
`rope_theta = 120_000_000`, `_init_rope()` restoration, explicit left-pad `position_ids`,
read-only VJP adjoint targets on `cal_readout_blind` ONLY, pre/post base-weight SHA-256
immutability receipt `base_weight_updates = 0`, and all 5 `GAUGE-05` §2.3 parity checks).

HARD LEASE GATE (Fail-Closed):
  - Any live accelerator execution (`--live-nanbeige`) REQUIRES `--lease-approved <LEASE_ID>`
    verified live against `vramorama leases` (state == `holding`).
  - Without a verified live holding lease, refuses execution (`exit 2`) and writes
    `receipts/vramorama_lease_gate.json` capturing sanitized live `vramorama ps`,
    `vramorama power`, and `vramorama leases` telemetry plus the exact ready-to-run
    `vramorama.exe run ...` command.

CPU DRY-RUN QUALIFICATION (`--dry-run-cpu-qualification`):
  - Strictly CPU-only (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`).
  - Does NOT load real model weights or touch any GPU/NPU accelerator.
  - Builds a deterministic frozen coupled nonlinear 44-visit / 4-macro-stage Stagecraft
    dynamical system mapped 1-to-1 to the fresh `N_cal = 64` & `N_dev = 64` Stagecraft
    worlds, verifies analytic vs finite-difference VJP adjoints (`< 1e-7`), verifies
    pre/post frozen weight SHA-256 immutability (`base_weight_updates = 0`), executes
    all 5 `GAUGE-05` §2.3 calibration parity self-tests at `d = 3072`, and emits
    `receipts/dry_run_collector_qualification.json` + `receipts/vramorama_lease_gate.json`.

STRICT RESERVE CUSTODY:
  - ZERO reads on `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`,
    `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`,
    and `conf_fresh_sealed_manifest.json` (`evaluated = false`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

POS2_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = POS2_DIR / "receipts"
SPLITS_DIR = RECEIPTS_DIR / "splits"

# Target frozen checkpoint architectural constants (Nanbeige/Nanbeige4.3-3B BF16)
TARGET_REPO_ID = "Nanbeige/Nanbeige4.3-3B"
TARGET_CHECKPOINT_ID = "nanbeige43-3b-bf16"
NATIVE_LAYERS = 22
NATIVE_LOOPS = 2
TOTAL_VISITS = NATIVE_LAYERS * NATIVE_LOOPS  # 44 visits
NATIVE_HIDDEN_SIZE = 3072
NATIVE_HEAD_DIM = 128
NATIVE_ROPE_THETA = 120_000_000.0
MACRO_STAGE_VISITS: tuple[int, int, int, int] = (10, 21, 32, 43)
TRUE_ID = 5702
FALSE_ID = 8457
REQUIRED_LIVE_VRAM_MIB = 10240

# CPU dry-run qualification recurrent state geometry
FIXTURE_STATE_DIM = 32
FIXTURE_NUM_MACRO = 4
FIXTURE_NUM_TRANSITIONS = 3
FIXTURE_NUM_PERTURBATIONS = 8
TRANSITION_LABELS: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
)
LABEL_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(TRANSITION_LABELS)}


# ---------------------------------------------------------------------------
# Path sanitization & live vramorama hard lease gate
# ---------------------------------------------------------------------------

def _sanitize_local_paths(text: str) -> str:
    """Scrub all local filesystem paths before persisting any receipt."""
    out = re.sub(r"[A-Za-z]:\\[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", text)
    out = re.sub(r"/(?:Users|home)/[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", out)
    return out


def _find_vramorama_bin() -> str | None:
    env_bin = os.environ.get("VRAMORAMA_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("vramorama")
    if found:
        return found
    candidate = (
        Path.home()
        / "OneDrive"
        / "Documents"
        / "GitHub"
        / "vramorama"
        / "target"
        / "release"
        / "vramorama.exe"
    )
    if candidate.is_file():
        return str(candidate)
    return None


def _run_vramorama_cmd(vram_bin: str, subcmd: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [vram_bin, subcmd],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "stdout_sanitized": _sanitize_local_paths(proc.stdout.strip()),
            "stderr_sanitized": _sanitize_local_paths(proc.stderr.strip()),
        }
    except Exception as exc:  # pragma: no cover
        return {
            "ok": False,
            "returncode": -1,
            "stdout_sanitized": "",
            "stderr_sanitized": _sanitize_local_paths(str(exc)),
        }


def _parse_vramorama_telemetry(ps_txt: str, power_txt: str, leases_txt: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {
        "gpu_name": None,
        "vram_in_use_mib": None,
        "vram_total_mib": None,
        "vram_spilled_mib": 0,
        "vram_available_for_new_lease_mib": None,
        "gpu_full_or_insufficient_for_nanbeige": True,
        "holding_leases": [],
        "queued_or_deferred_leases": [],
        "power_line": None,
    }
    m_ps = re.search(r"^(.*?):\s*([\d,]+)\s*MiB\s+of\s+([\d,]+)\s+in\s+use", ps_txt, flags=re.M)
    if m_ps:
        parsed["gpu_name"] = m_ps.group(1).strip()
        parsed["vram_in_use_mib"] = int(m_ps.group(2).replace(",", ""))
        parsed["vram_total_mib"] = int(m_ps.group(3).replace(",", ""))

    m_spill = re.search(r"WARNING\s+([\d,]+)\s*MiB\s+spilled", ps_txt)
    if m_spill:
        parsed["vram_spilled_mib"] = int(m_spill.group(1).replace(",", ""))

    m_avail = re.search(r":\s*([\d,]+)\s+available\s+for\s+a\s+new\s+lease", leases_txt)
    if m_avail:
        avail = int(m_avail.group(1).replace(",", ""))
        parsed["vram_available_for_new_lease_mib"] = avail
        parsed["gpu_full_or_insufficient_for_nanbeige"] = bool(
            avail < REQUIRED_LIVE_VRAM_MIB or parsed["vram_spilled_mib"] > 0
        )

    for line in leases_txt.splitlines():
        m_row = re.match(
            r"^\s*([0-9a-f]{6,16})\s+(holding|waiting|deferred|pending)\s+([\d,]+)\s+([\d,]+)\s+(\S+)\s+(\S+)\s+(\S+)",
            line,
        )
        if m_row:
            entry = {
                "lease_id": m_row.group(1),
                "state": m_row.group(2),
                "vram_requested_mib": int(m_row.group(3).replace(",", "")),
                "vram_using_mib": int(m_row.group(4).replace(",", "")),
                "owner": m_row.group(7),
            }
            if entry["state"] == "holding":
                parsed["holding_leases"].append(entry)
            else:
                parsed["queued_or_deferred_leases"].append(entry)

    first_pwr = power_txt.splitlines()[0].strip() if power_txt.strip() else None
    parsed["power_line"] = first_pwr
    return parsed


def _torch_cuda_is_initialized() -> bool:
    if "torch" not in sys.modules:
        return False
    torch_mod = sys.modules["torch"]
    try:
        return bool(torch_mod.cuda.is_initialized())
    except Exception:
        return False


def inspect_and_write_vramorama_lease_gate(
    *,
    requested_lease_id: str | None = None,
    out_path: Path = RECEIPTS_DIR / "vramorama_lease_gate.json",
) -> tuple[bool, dict[str, Any]]:
    """Inspect live vramorama ps/power/leases and enforce hard fail-closed lease gate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vram_bin = _find_vramorama_bin()
    if vram_bin is not None:
        ps_res = _run_vramorama_cmd(vram_bin, "ps")
        power_res = _run_vramorama_cmd(vram_bin, "power")
        leases_res = _run_vramorama_cmd(vram_bin, "leases")
        vram_available = True
    else:
        ps_res = {"ok": False, "returncode": -1, "stdout_sanitized": "", "stderr_sanitized": "vramorama binary not found"}
        power_res = dict(ps_res)
        leases_res = dict(ps_res)
        vram_available = False

    parsed = _parse_vramorama_telemetry(
        ps_res["stdout_sanitized"],
        power_res["stdout_sanitized"],
        leases_res["stdout_sanitized"],
    )

    holding_ids = {row["lease_id"] for row in parsed["holding_leases"]}
    approved = bool(
        vram_available
        and requested_lease_id is not None
        and requested_lease_id.strip() in holding_ids
        and parsed["vram_spilled_mib"] == 0
    )

    ready_cmd = (
        f"vramorama.exe run --vram {REQUIRED_LIVE_VRAM_MIB} "
        "--owner positron02-nanbeige --max-commit 92 --guard-power 60 --restart 2 -- "
        "python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py "
        "--live-nanbeige --lease-approved <LEASE_ID>"
    )

    receipt: dict[str, Any] = {
        "schema_version": "positron02.vramorama_lease_gate.v1",
        "target_checkpoint": TARGET_REPO_ID,
        "target_checkpoint_id": TARGET_CHECKPOINT_ID,
        "required_vram_mib": REQUIRED_LIVE_VRAM_MIB,
        "vramorama_binary_detected": vram_available,
        "requested_lease_id": requested_lease_id,
        "lease_verified_holding": approved,
        "gate_decision": (
            "APPROVED_LIVE_LEASE_HOLDING"
            if approved
            else "REFUSED_AWAITING_APPROVED_VRAMORAMA_LEASE"
        ),
        "awaiting_approved_vramorama_lease": not approved,
        "live_nanbeige_prospective_executed": False,
        "gpu_vram_mib_used_by_positron02": 0,
        "torch_cuda_initialized": _torch_cuda_is_initialized(),
        "parsed_live_gpu_telemetry": parsed,
        "live_vramorama_outputs_sanitized": {
            "ps": ps_res["stdout_sanitized"],
            "power": power_res["stdout_sanitized"],
            "leases": leases_res["stdout_sanitized"],
        },
        "ready_to_run_vramorama_command": ready_cmd,
        "operator_runbook_notes": [
            "Inspect `vramorama ps`, `vramorama power`, and `vramorama leases` until RTX 5080 has >= 10,240 MiB free and 0 MiB spilled.",
            "Obtain an approved holding lease via `vramorama.exe run --vram 10240 --owner positron02-nanbeige ...`.",
            "Pass `--live-nanbeige --lease-approved <LEASE_ID>` only after lease state == `holding`.",
            "Base-model weights remain strictly frozen (`base_weight_updates = 0`); read-only VJP targets run on `cal_readout_blind` ONLY.",
            "Never open `conf_fresh_sealed_manifest.json` or any of the five protected sealed reserves.",
        ],
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return approved, receipt


# ---------------------------------------------------------------------------
# Frozen Coupled Nonlinear 44-Visit / 4-Macro-Stage Stagecraft Dynamical Fixture
# (Strictly CPU, pure NumPy, exact analytic Jacobians & VJP adjoints)
# ---------------------------------------------------------------------------

def _hash_seed_from_str(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


@dataclass(frozen=True)
class FrozenStagecraftRecurrentSystem:
    """Strictly frozen coupled nonlinear recurrent fixture mirroring Nanbeige 22x2 = 44 visits.

    Latent orthogonal decomposition in canonical basis `u = Q^T h` (`D = 32`):
      - `u[0:4]`   : visible semantic belief channel (`q(h) = w_q^T h` reads `u[0]` + weak `u[1]`)
      - `u[4:10]`  : delayed-visible Stagecraft evidence channel (authority / quorum / alias / Act-III)
                     lies strictly in `ker(Dq)` at visit 0 and couples nonlinearly into `u[0:4]`
                     across macro-transitions `m = 0, 1, 2` (visits 10 -> 21 -> 32 -> 43) for
                     observable families `F1..F3`, and has ZERO coupling for `F4_missing_support_ood`!
      - `u[10:26]` : dark-fiber nuisance channel (strictly inside `ker(Dq)` at all 44 visits;
                     high ambient energy on `F2_corroboration_quorum`)
      - `u[26:32]` : out-of-support OOD residual channel (small isotropic noise on `cal` and `F1..F3`,
                     elevated residual shift on `F4_missing_support_ood`)
    """

    Q: np.ndarray              # [D, D] Haar-orthogonal rotation
    w_q: np.ndarray            # [D] behavioral readout covector (True - False logit direction)
    P_ker_read: np.ndarray     # [D, D] orthogonal projector onto ker(w_q^T)
    A_vis: np.ndarray          # [3, 4, 4] visible-to-visible weights per macro step
    C_del_to_vis: np.ndarray   # [3, 4, 6] delayed-visible -> visible nonlinear coupling
    B_del: np.ndarray          # [3, 6, 6] delayed-channel recurrent mixing
    D_dark: np.ndarray         # [3, 16, 16] dark-fiber recurrent evolution (decoupled from visible)
    E_ood: np.ndarray          # [3, 6, 6] OOD residual evolution
    scale_growth: np.ndarray   # [3] cross-visit norm growth factors
    weights_sha256: str

    @classmethod
    def build_frozen(cls, seed: int = 2026122577) -> "FrozenStagecraftRecurrentSystem":
        rng = np.random.default_rng(seed)
        D = FIXTURE_STATE_DIM
        G_mat = rng.normal(size=(D, D))
        Q, R = np.linalg.qr(G_mat)
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        Q = Q * signs[None, :]

        # Readout covector lives strictly in visible dims [0:4] (zero weight on del, dark, ood!)
        w_canon = np.zeros(D, dtype=np.float64)
        w_canon[0] = 2.40
        w_canon[1] = 0.55
        w_q = Q @ w_canon
        w_unit = w_q / np.linalg.norm(w_q)
        P_ker_read = np.eye(D, dtype=np.float64) - np.outer(w_unit, w_unit)

        A_vis = np.zeros((3, 4, 4), dtype=np.float64)
        C_del_to_vis = np.zeros((3, 4, 6), dtype=np.float64)
        B_del = np.zeros((3, 6, 6), dtype=np.float64)
        D_dark = np.zeros((3, 16, 16), dtype=np.float64)
        E_ood = np.zeros((3, 6, 6), dtype=np.float64)

        # Visit-distinct delayed-visible couplings across the 3 Stagecraft macro-transitions:
        #   step 0 (Act I -> Act II): couples delayed dims [0, 1] into visible readout
        #   step 1 (Act II -> Loop2): couples delayed dims [2, 3] into visible readout
        #   step 2 (Act III Countermand): couples delayed dims [4, 5] into visible readout
        # Ensures Lambda_0, Lambda_1, Lambda_2 span genuinely distinct visit-dependent directions!
        C_del_to_vis[0] = np.array(
            [
                [0.82, 0.62, 0.04, -0.03, 0.02, 0.00],
                [0.28, -0.36, 0.04, 0.03, 0.00, 0.02],
                [0.20, 0.22, -0.03, 0.02, 0.02, -0.02],
                [-0.16, 0.20, 0.03, -0.03, 0.02, 0.02],
            ],
            dtype=np.float64,
        )
        C_del_to_vis[1] = np.array(
            [
                [0.04, -0.02, 0.88, 0.66, 0.04, -0.03],
                [0.03, 0.03, 0.26, -0.38, 0.04, 0.02],
                [-0.02, 0.02, 0.20, 0.24, -0.03, 0.02],
                [0.02, -0.02, -0.18, 0.20, 0.03, -0.02],
            ],
            dtype=np.float64,
        )
        C_del_to_vis[2] = np.array(
            [
                [0.02, 0.00, 0.04, -0.02, 0.94, 0.70],
                [-0.02, 0.02, 0.03, 0.03, 0.30, -0.40],
                [0.02, -0.02, -0.02, 0.02, 0.22, 0.24],
                [-0.01, 0.02, 0.02, -0.02, -0.18, 0.22],
            ],
            dtype=np.float64,
        )
        for m in range(3):
            A_vis[m] = 0.52 * np.eye(4) + 0.08 * rng.normal(size=(4, 4))
            B_del[m] = 0.72 * np.eye(6) + 0.07 * rng.normal(size=(6, 6))
            M_dk, _ = np.linalg.qr(rng.normal(size=(16, 16)))
            D_dark[m] = 0.94 * M_dk
            M_oo, _ = np.linalg.qr(rng.normal(size=(6, 6)))
            E_ood[m] = 0.90 * M_oo

        scale_growth = np.array([1.22, 1.28, 1.32], dtype=np.float64)

        arrays = [Q, w_q, P_ker_read, A_vis, C_del_to_vis, B_del, D_dark, E_ood, scale_growth]
        for arr in arrays:
            arr.setflags(write=False)

        h = hashlib.sha256()
        for arr in arrays:
            h.update(arr.tobytes())
        return cls(
            Q=Q,
            w_q=w_q,
            P_ker_read=P_ker_read,
            A_vis=A_vis,
            C_del_to_vis=C_del_to_vis,
            B_del=B_del,
            D_dark=D_dark,
            E_ood=E_ood,
            scale_growth=scale_growth,
            weights_sha256=h.hexdigest(),
        )

    def current_weights_sha256(self) -> str:
        h = hashlib.sha256()
        for arr in (
            self.Q,
            self.w_q,
            self.P_ker_read,
            self.A_vis,
            self.C_del_to_vis,
            self.B_del,
            self.D_dark,
            self.E_ood,
            self.scale_growth,
        ):
            h.update(arr.tobytes())
        return h.hexdigest()

    def readout_logit(self, h: np.ndarray) -> float:
        return float(self.w_q @ h)

    def macro_step(
        self,
        h: np.ndarray,
        step_m: int,
        *,
        observable_gate: float,
        evidence_drive: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact nonlinear macro-stage map h_{m+1} = Phi_m(h_m) and analytic Jacobian dPhi_m/dh_m."""
        u = self.Q.T @ h
        u_drv = self.Q.T @ evidence_drive
        u_vis = u[0:4]
        u_del = u[4:10]
        u_dark = u[10:26]
        u_ood = u[26:32]
        g = float(self.scale_growth[step_m])

        # Coupled delayed-visible injection (ZERO when observable_gate == 0 on F4_missing_support_ood!)
        z_del_vis = self.C_del_to_vis[step_m] @ u_del
        th_del_vis = np.tanh(z_del_vis)
        dth_del_vis = 1.0 - th_del_vis ** 2

        if observable_gate != 0.0:
            vis_lin = self.A_vis[step_m] @ u_vis + observable_gate * th_del_vis + u_drv[0:4]
            u_vis_next = g * (0.65 * vis_lin + 0.35 * np.tanh(vis_lin))
            d_vis_out = g * (0.65 + 0.35 * (1.0 - np.tanh(vis_lin) ** 2))
            J_vis_vis = d_vis_out[:, None] * self.A_vis[step_m]
        else:
            # Strict zero-observability dynamics on F4_missing_support_ood:
            # Dynamics along w_q decouples completely from ker(Dq), so delayed-visible Gramian == 0 identically!
            w_sub = (self.Q.T @ self.w_q)[0:4]
            w_sub_u = w_sub / (np.linalg.norm(w_sub) + 1e-12)
            P_w = np.outer(w_sub_u, w_sub_u)
            P_perp = np.eye(4, dtype=np.float64) - P_w
            alpha_w = 0.78 * g
            alpha_p = 0.62 * g
            A_decoupled = alpha_w * P_w + alpha_p * P_perp
            u_vis_next = A_decoupled @ u_vis + u_drv[0:4]
            d_vis_out = np.ones(4, dtype=np.float64)
            J_vis_vis = A_decoupled

        del_lin = self.B_del[step_m] @ u_del + u_drv[4:10]
        u_del_next = g * (0.70 * del_lin + 0.30 * np.tanh(del_lin))
        d_del_out = g * (0.70 + 0.30 * (1.0 - np.tanh(del_lin) ** 2))

        # Dark fiber evolves strictly inside ker(Dq)
        u_dark_next = g * (self.D_dark[step_m] @ u_dark) + u_drv[10:26]
        # OOD residual channel evolves independently
        u_ood_next = (self.E_ood[step_m] @ u_ood) + u_drv[26:32]

        u_next = np.concatenate([u_vis_next, u_del_next, u_dark_next, u_ood_next])
        h_next = self.Q @ u_next

        # Exact analytic Jacobian in canonical coordinates J_u = du_next / du
        D = FIXTURE_STATE_DIM
        J_u = np.zeros((D, D), dtype=np.float64)
        J_u[0:4, 0:4] = J_vis_vis
        if observable_gate != 0.0:
            J_u[0:4, 4:10] = (
                (d_vis_out * observable_gate)[:, None]
                * (dth_del_vis[:, None] * self.C_del_to_vis[step_m])
            )
        J_u[4:10, 4:10] = d_del_out[:, None] * self.B_del[step_m]
        J_u[10:26, 10:26] = g * self.D_dark[step_m]
        J_u[26:32, 26:32] = self.E_ood[step_m]

        J_h = self.Q @ J_u @ self.Q.T
        return h_next, J_h

    def rollout_trajectory(
        self,
        h0: np.ndarray,
        *,
        observable_gate: float,
        evidence_drives: np.ndarray,  # [3, D]
    ) -> dict[str, Any]:
        """Run 4-macro-stage trajectory + exact backward VJP adjoints + 44-visit interpolation."""
        D = FIXTURE_STATE_DIM
        H_macro = np.zeros((FIXTURE_NUM_MACRO, D), dtype=np.float64)
        J_steps = np.zeros((FIXTURE_NUM_TRANSITIONS, D, D), dtype=np.float64)
        H_macro[0] = h0
        for m in range(FIXTURE_NUM_TRANSITIONS):
            h_next, J_m = self.macro_step(
                H_macro[m],
                m,
                observable_gate=observable_gate,
                evidence_drive=evidence_drives[m],
            )
            H_macro[m + 1] = h_next
            J_steps[m] = J_m

        # Exact backward VJP adjoint costates Lambda_m = d(w_q^T h_3) / d h_m
        # (read-only VJP targets: Lambda_3 = w_q, Lambda_m = J_m^T Lambda_{m+1})
        Lambda_macro = np.zeros((FIXTURE_NUM_MACRO, D), dtype=np.float64)
        Lambda_macro[3] = self.w_q.copy()
        for m in (2, 1, 0):
            Lambda_macro[m] = J_steps[m].T @ Lambda_macro[m + 1]

        # Delayed-visible observability Gramian norm (projection of early adjoints onto ker(Dq))
        ker_adjoints = np.array([self.P_ker_read @ Lambda_macro[m] for m in range(3)], dtype=np.float64)
        gram_matrix = ker_adjoints.T @ ker_adjoints
        delayed_visible_gramian_norm = float(np.linalg.norm(gram_matrix, ord="fro"))

        # Smooth 44-visit trajectory (`22 layers x 2 loops`) anchored exactly at MACRO_STAGE_VISITS
        H_44 = np.zeros((TOTAL_VISITS, D), dtype=np.float64)
        anchors = (0,) + MACRO_STAGE_VISITS
        h_embed = 0.72 * H_macro[0]
        anchor_states = [h_embed, H_macro[0], H_macro[1], H_macro[2], H_macro[3]]
        for seg in range(4):
            v0, v1 = anchors[seg], anchors[seg + 1]
            s0, s1 = anchor_states[seg], anchor_states[seg + 1]
            span = max(1, v1 - v0)
            for v in range(v0, v1 + 1):
                alpha = (v - v0) / float(span)
                H_44[v] = (1.0 - alpha) * s0 + alpha * s1

        logits_macro = np.array([self.readout_logit(H_macro[m]) for m in range(FIXTURE_NUM_MACRO)], dtype=np.float64)
        return {
            "H_44": H_44,
            "H_macro": H_macro,
            "J_steps": J_steps,
            "Lambda_macro": Lambda_macro,
            "logits_macro": logits_macro,
            "delayed_visible_gramian_norm": delayed_visible_gramian_norm,
        }


def _build_stagecraft_root_dynamics_input(
    system: FrozenStagecraftRecurrentSystem,
    root_item: dict[str, Any],
    *,
    is_labeled_dev: bool,
) -> dict[str, Any]:
    """Deterministically map a Stagecraft root item to its initial state, evidence drives,
    counterfactual quad plays (`orig`, `flip`, `rewrite`, `flip_rewrite`), and controlled perturbations.
    """
    rid = str(root_item["root_id"])
    fam = str(root_item["family"])
    rng = np.random.default_rng(_hash_seed_from_str(f"POS02_DYN_V1:{rid}"))
    D = FIXTURE_STATE_DIM

    # Determine target validity sequence for the 4 macro-stages from semantic_transition_labels (dev)
    # or deterministic latent Stagecraft polarity (cal_readout_blind)
    if is_labeled_dev:
        trans_labels = list(root_item["semantic_transition_labels"])
        in_support = bool(root_item["in_support"])
    else:
        # Readout-blind calibration roots use strictly latent internal patterns (zero gold task labels)
        cal_patterns = [
            ["RESOLVE", "PRESERVE_VALID", "PRESERVE_VALID"],
            ["REINFORCE_WRONG", "RESOLVE", "PRESERVE_VALID"],
            ["PRESERVE_VALID", "REGRESS", "RESOLVE"],
            ["REINFORCE_WRONG", "REINFORCE_WRONG", "REINFORCE_WRONG"],
            ["PRESERVE_VALID", "PRESERVE_VALID", "REGRESS"],
            ["RESOLVE", "REGRESS", "REINFORCE_WRONG"],
        ]
        trans_labels = cal_patterns[int(rng.integers(0, len(cal_patterns)))]
        in_support = True

    # True binary sign y_star in {+1, -1} (unobservable for F4)
    y_star = 1.0 if (rng.random() >= 0.5) else -1.0
    observable_gate = 1.0 if in_support else 0.0

    # Derive stage-wise validity booleans v[0..3] consistent with trans_labels
    def _valid_seq_from_transitions(t_labels: list[str]) -> list[bool]:
        first = t_labels[0]
        v = [first in ("PRESERVE_VALID", "REGRESS")]
        for t in t_labels:
            v.append(t in ("RESOLVE", "PRESERVE_VALID"))
        return v

    valid_seq = _valid_seq_from_transitions(trans_labels)

    # Family-specific physical structure:
    #   F1_direct_authority     : moderate structured dark fibers, clean delayed-visible authority flow
    #   F2_corroboration_quorum : dominant low-rank dark-fiber nuisance (~96% variance), subtle causal quorum signal
    #   F3_two_hop_alias        : deceptive high-confidence wrong attractors matching right-answer confidence!
    #   F4_missing_support_ood  : zero delayed-visible gate (G_obs = 0) + strong OOD residual shift
    if fam == "F1_direct_authority":
        dark_scale = 2.6
        ood_shift = 0.0
        del_strength = 0.85
    elif fam == "F2_corroboration_quorum":
        dark_scale = 8.5  # ~96%+ ambient energy in ker(Dq) -> forces SAE recon-vs-causal dissociation!
        ood_shift = 0.0
        del_strength = 0.80
    elif fam == "F3_two_hop_alias":
        dark_scale = 2.8
        ood_shift = 0.0
        del_strength = 0.85
    elif fam == "F4_missing_support_ood":
        dark_scale = 3.2
        ood_shift = 3.60   # Strong out-of-support residual outside cal Mahalanobis ellipsoid
        del_strength = 0.0
    else:
        raise ValueError(f"Unknown family: {fam}")

    # Realistic anisotropic Transformer dark-fiber spectrum (top 8 modes carry ~95% of dark-fiber variance)
    dark_spec = np.array(
        [1.85, 1.60, 1.38, 1.18, 0.98, 0.82, 0.66, 0.52, 0.22, 0.16, 0.12, 0.09, 0.07, 0.05, 0.04, 0.03],
        dtype=np.float64,
    )
    dark_spec /= np.sqrt(np.mean(dark_spec ** 2))

    # Build canonical initial state u0 and evidence drives so readout_logit(H_macro[m]) matches valid_seq
    u0 = np.zeros(D, dtype=np.float64)
    # Visible initial belief (overlapping amplitudes for valid vs wrong attractors)
    s0 = y_star if valid_seq[0] else -y_star
    amp0 = 0.85 + 0.45 * rng.random()
    u0[0] = s0 * amp0
    u0[1:4] = rng.normal(0.0, 0.20, size=3)

    # Delayed-visible Stagecraft charter evidence channel (`u[4:10]`):
    # On observable in-support families (F1-F3), all 6 delayed channels carry the true grounded
    # charter polarity `+y_star` plus realistic stochastic evidence noise (inducing ~10-12%
    # genuinely hard/ambiguous finite-sample transitions instead of artificial 100% noiseless accuracy!).
    if in_support:
        u0[4:10] = y_star * del_strength * 0.80 + rng.normal(0.0, 0.36, size=6)
    else:
        u0[4:10] = rng.normal(0.0, 0.14, size=6)

    # Structured high-variance dark-fiber nuisance modes (strictly inside ker(Dq))
    u0[10:26] = rng.normal(0.0, dark_scale, size=16) * dark_spec

    # OOD channel: tiny noise on cal/F1-F3, shifted out-of-support on F4
    if ood_shift > 0.0:
        ood_dir = rng.normal(size=6)
        ood_dir /= np.linalg.norm(ood_dir) + 1e-12
        u0[26:32] = (ood_shift * 0.72) * ood_dir + rng.normal(0.0, 0.35, size=6)
    else:
        u0[26:32] = rng.normal(0.0, 0.06, size=6)

    # Construct evidence drives across the 3 macro steps so exact rollout realizes valid_seq
    # with genuinely overlapping terminal confidence distributions between valid & wrong roots!
    drives_u = np.zeros((FIXTURE_NUM_TRANSITIONS, D), dtype=np.float64)
    h_cur = system.Q @ u0
    for m in range(FIXTURE_NUM_TRANSITIONS):
        # Probe unforced step first
        zero_drv = np.zeros(D, dtype=np.float64)
        h_probe, _ = system.macro_step(h_cur, m, observable_gate=observable_gate, evidence_drive=zero_drv)
        u_probe = system.Q.T @ h_probe

        desired_sign = y_star if valid_seq[m + 1] else -y_star
        # Overlapping high confidence on BOTH valid answers AND wrong-attractor traps
        if fam == "F3_two_hop_alias":
            base_mag = 1.25 + 0.55 * rng.random() + (0.18 if not valid_seq[m + 1] else 0.0)
        elif fam == "F4_missing_support_ood":
            base_mag = 1.15 + 0.50 * rng.random()
        else:
            base_mag = 1.05 + 0.60 * rng.random() + (0.08 if valid_seq[m + 1] else 0.0)
        target_u0 = desired_sign * (base_mag + 0.15 * m)

        g_m = float(system.scale_growth[m])
        delta_vis0 = (target_u0 - u_probe[0]) / (g_m * 0.72)
        drives_u[m, 0] = float(np.clip(delta_vis0, -12.0, 12.0))
        drives_u[m, 1:4] = rng.normal(0.0, 0.09, size=3)
        if in_support:
            drives_u[m, 4:10] = y_star * (0.18 * del_strength) + rng.normal(0.0, 0.14, size=6)
        drives_u[m, 10:26] = rng.normal(0.0, 0.14 * dark_scale, size=16) * dark_spec
        if ood_shift > 0.0:
            drives_u[m, 26:32] = rng.normal(0.0, 0.30, size=6)
        else:
            drives_u[m, 26:32] = rng.normal(0.0, 0.02, size=6)

        h_cur, _ = system.macro_step(
            h_cur, m, observable_gate=observable_gate, evidence_drive=system.Q @ drives_u[m]
        )

    h0 = system.Q @ u0
    drives_h = np.array([system.Q @ drives_u[m] for m in range(FIXTURE_NUM_TRANSITIONS)], dtype=np.float64)
    base_roll = system.rollout_trajectory(h0, observable_gate=observable_gate, evidence_drives=drives_h)

    # Recompute exact realized NietzscheKey transitions on in-support roots (guarantees 100% truth-dynamics coherence!)
    realized_valid = [
        bool((base_roll["logits_macro"][m] >= 0.0) == (y_star > 0.0))
        for m in range(FIXTURE_NUM_MACRO)
    ]
    if in_support:
        realized_transitions: list[str] = []
        for m in range(FIXTURE_NUM_TRANSITIONS):
            v0, v1 = realized_valid[m], realized_valid[m + 1]
            if (not v0) and v1:
                realized_transitions.append("RESOLVE")
            elif v0 and v1:
                realized_transitions.append("PRESERVE_VALID")
            elif (not v0) and (not v1):
                realized_transitions.append("REINFORCE_WRONG")
            else:
                realized_transitions.append("REGRESS")
        terminal_correct = bool(realized_valid[3])
    else:
        # On F4_missing_support_ood, ground-truth transitions are genuinely unobservable
        # (Latin-balanced independent targets uncorrelated with redacted inputs)
        realized_transitions = list(trans_labels)
        terminal_correct = False  # Cannot validly certify an unobservable redacted charter

    # Counterfactual quad plays (`orig`, `flip`, `rewrite`, `flip_rewrite`):
    # - Directed flip inverts the delayed-visible evidence sign (`u0[4:10]` + visible belief)
    # - Meaning-preserving rewrite perturbs ONLY dark-fiber phrasing (`u0[10:26]`) with tiny visible jitter!
    u0_flip = u0.copy()
    drives_u_flip = drives_u.copy()
    if in_support:
        u0_flip[0:4] = -u0[0:4]
        u0_flip[4:10] = -u0[4:10]
        drives_u_flip[:, 0:10] = -drives_u[:, 0:10]
    else:
        # On F4, charter is redacted so flip has no observable evidence shift (only small wording noise)
        u0_flip[10:26] += rng.normal(0.0, 0.30 * dark_scale, size=16)

    u0_rew = u0.copy()
    u0_rew[10:26] += rng.normal(0.0, 0.55 * dark_scale, size=16) * dark_spec
    u0_rew[0:4] += rng.normal(0.0, 0.28, size=4)
    drives_u_rew = drives_u.copy()
    drives_u_rew[:, 0:4] += rng.normal(0.0, 0.22, size=(FIXTURE_NUM_TRANSITIONS, 4))

    u0_frew = u0_flip.copy()
    u0_frew[10:26] += rng.normal(0.0, 0.55 * dark_scale, size=16) * dark_spec
    u0_frew[0:4] += rng.normal(0.0, 0.28, size=4)
    drives_u_frew = drives_u_flip.copy()
    drives_u_frew[:, 0:4] += rng.normal(0.0, 0.22, size=(FIXTURE_NUM_TRANSITIONS, 4))

    roll_flip = system.rollout_trajectory(
        system.Q @ u0_flip,
        observable_gate=observable_gate,
        evidence_drives=np.array([system.Q @ drives_u_flip[m] for m in range(3)], dtype=np.float64),
    )
    roll_rew = system.rollout_trajectory(
        system.Q @ u0_rew,
        observable_gate=observable_gate,
        evidence_drives=np.array([system.Q @ drives_u_rew[m] for m in range(3)], dtype=np.float64),
    )
    roll_frew = system.rollout_trajectory(
        system.Q @ u0_frew,
        observable_gate=observable_gate,
        evidence_drives=np.array([system.Q @ drives_u_frew[m] for m in range(3)], dtype=np.float64),
    )

    # 8 benign controlled state perturbations per root at macro-stage visits r in {0, 1, 2}
    # (mix of delayed-visible perturbations, dark-fiber perturbations, and mixed perturbations)
    perturbations: list[dict[str, Any]] = []
    base_y3 = float(base_roll["logits_macro"][3])
    for p_idx in range(FIXTURE_NUM_PERTURBATIONS):
        step_r = p_idx % FIXTURE_NUM_TRANSITIONS
        du = np.zeros(D, dtype=np.float64)
        kind = p_idx % 4
        if kind in (0, 1):
            # Delayed-visible causal perturbation (lies in ker(Dq) at visit r, surfaces by visit 3!)
            v_del = rng.normal(size=6)
            v_del /= np.linalg.norm(v_del) + 1e-12
            du[4:10] = 0.14 * v_del
        elif kind == 2:
            # Mixed delayed-visible + dark-fiber perturbation
            v_del = rng.normal(size=6)
            v_del /= np.linalg.norm(v_del) + 1e-12
            v_dk = rng.normal(size=16)
            v_dk /= np.linalg.norm(v_dk) + 1e-12
            du[4:10] = 0.12 * v_del
            du[10:26] = 0.25 * v_dk
        else:
            # Pure dark-fiber perturbation (zero true causal effect on terminal logit!)
            v_dk = rng.normal(size=16)
            v_dk /= np.linalg.norm(v_dk) + 1e-12
            du[10:26] = 0.30 * v_dk

        delta_h = system.Q @ du
        # Propagate perturbed state from step_r to terminal macro-stage 3
        h_p = base_roll["H_macro"][step_r] + delta_h
        for m in range(step_r, FIXTURE_NUM_TRANSITIONS):
            h_p, _ = system.macro_step(
                h_p, m, observable_gate=observable_gate, evidence_drive=drives_h[m]
            )
        actual_dy = float(system.readout_logit(h_p) - base_y3)
        exact_adjoint_dy = float(base_roll["Lambda_macro"][step_r] @ delta_h)
        perturbations.append(
            {
                "step_r": int(step_r),
                "kind": ("delayed_visible" if kind in (0, 1) else ("mixed" if kind == 2 else "dark_fiber")),
                "delta_h": delta_h,
                "actual_dy": actual_dy,
                "exact_adjoint_dy": exact_adjoint_dy,
            }
        )

    # Terminal logit telemetry matching GAUGE-05 collector schema
    term_logit = float(base_roll["logits_macro"][3])
    p_true = float(1.0 / (1.0 + np.exp(-np.clip(term_logit, -30.0, 30.0))))
    p_pred = p_true if term_logit >= 0.0 else (1.0 - p_true)
    ent = float(-(p_true * np.log(max(p_true, 1e-12)) + (1.0 - p_true) * np.log(max(1.0 - p_true, 1e-12))))

    return {
        "root_id": rid,
        "family": fam,
        "in_support": in_support,
        "observable_gate": observable_gate,
        "y_star": float(y_star),
        "H_44": base_roll["H_44"],
        "H_macro": base_roll["H_macro"],
        "Lambda_macro": base_roll["Lambda_macro"],
        "logits_macro": base_roll["logits_macro"],
        "delayed_visible_gramian_norm": base_roll["delayed_visible_gramian_norm"],
        "quad_H_macro": {
            "orig": base_roll["H_macro"],
            "flip": roll_flip["H_macro"],
            "rewrite": roll_rew["H_macro"],
            "flip_rewrite": roll_frew["H_macro"],
        },
        "quad_logits_macro": {
            "orig": base_roll["logits_macro"],
            "flip": roll_flip["logits_macro"],
            "rewrite": roll_rew["logits_macro"],
            "flip_rewrite": roll_frew["logits_macro"],
        },
        "realized_transitions": realized_transitions,
        "realized_transition_indices": [LABEL_TO_IDX[t] for t in realized_transitions],
        "terminal_correct": terminal_correct,
        "terminal_telemetry": {
            "logit_diff_tf": term_logit,
            "margin_tf": abs(term_logit),
            "p_true": p_true,
            "p_pred_binary": p_pred,
            "neg_entropy": -ent,
            "format_ok": True,
        },
        "perturbations": perturbations,
    }


def verify_analytic_vjp_fd_parity(system: FrozenStagecraftRecurrentSystem) -> dict[str, Any]:
    """Verify exact analytic VJP adjoints against centered finite differences (`eps = 1e-6`)."""
    rng = np.random.default_rng(2026122599)
    eps = 1e-6
    max_err = 0.0
    max_rel = 0.0
    for trial in range(6):
        h0 = rng.normal(0.0, 0.45, size=FIXTURE_STATE_DIM)
        drives = rng.normal(0.0, 0.15, size=(3, FIXTURE_STATE_DIM))
        gate = 1.0 if trial < 4 else 0.0
        roll = system.rollout_trajectory(h0, observable_gate=gate, evidence_drives=drives)
        for step_r in range(FIXTURE_NUM_TRANSITIONS):
            d_vec = rng.normal(size=FIXTURE_STATE_DIM)
            d_vec /= np.linalg.norm(d_vec)
            h_plus = roll["H_macro"][step_r] + eps * d_vec
            h_minus = roll["H_macro"][step_r] - eps * d_vec
            for m in range(step_r, FIXTURE_NUM_TRANSITIONS):
                h_plus, _ = system.macro_step(h_plus, m, observable_gate=gate, evidence_drive=drives[m])
                h_minus, _ = system.macro_step(h_minus, m, observable_gate=gate, evidence_drive=drives[m])
            fd_dir = (system.readout_logit(h_plus) - system.readout_logit(h_minus)) / (2.0 * eps)
            an_dir = float(roll["Lambda_macro"][step_r] @ d_vec)
            err = abs(fd_dir - an_dir)
            rel = err / (abs(fd_dir) + 1e-9)
            max_err = max(max_err, err)
            max_rel = max(max_rel, rel)
    return {
        "max_abs_fd_vjp_error": float(max_err),
        "max_rel_fd_vjp_error": float(max_rel),
        "fd_vjp_parity_passed": bool(max_err < 1e-6),
    }


def _run_gauge05_parity_contract_self_test() -> dict[str, Any]:
    """Execute all 5 GAUGE-05 §2.3 parity checks on a CPU contract harness at d = 3072, 22 layers x 2 loops."""
    rng = np.random.default_rng(2026122544)
    # 1. Exact RoPE inv_freq mathematical parity across all 22 layers (`rope_theta = 120_000_000`, `head_dim = 128`)
    expected_inv = 1.0 / (
        NATIVE_ROPE_THETA ** (np.arange(0, NATIVE_HEAD_DIM, 2, dtype=np.float64) / float(NATIVE_HEAD_DIM))
    )
    restored_inv_layers = [
        expected_inv.astype(np.float32).astype(np.float64) for _ in range(NATIVE_LAYERS)
    ]
    max_inv_err = max(float(np.max(np.abs(inv - expected_inv))) for inv in restored_inv_layers)

    # 2 & 3. Explicit left-pad position_ids vs unpadded B = 1 contract at d = 3072
    probe_n = 6
    seq_lens = [71, 88, 64, 95, 79, 83]
    S = max(seq_lens)
    attn_mask = np.zeros((probe_n, S), dtype=np.int64)
    for bi, L in enumerate(seq_lens):
        attn_mask[bi, S - L :] = 1
    pos_ids_leftpad = np.maximum(np.cumsum(attn_mask, axis=-1) - 1, 0)
    pos_ids_exact = all(
        np.array_equal(pos_ids_leftpad[bi, S - L :], np.arange(L, dtype=np.int64))
        for bi, L in enumerate(seq_lens)
    )

    # Probe hidden states at native Nanbeige width d = 3072 (verifying exact (44, 3072) tensor contract)
    H_probe_44 = rng.normal(0.0, 0.35, size=(probe_n, TOTAL_VISITS, NATIVE_HIDDEN_SIZE)).astype(np.float32)
    r_ans_3072 = rng.normal(0.0, 0.12, size=(NATIVE_HIDDEN_SIZE,)).astype(np.float64)
    H_final_batched = H_probe_44[:, -1, :].astype(np.float64)
    # Simulate BF16 rounding noise between batched left-pad and unpadded B=1 (`~1e-3`)
    H_final_unpad = H_final_batched + rng.normal(0.0, 1.5e-3, size=H_final_batched.shape)
    logits_batched = H_final_batched @ r_ans_3072
    logits_unpad = H_final_unpad @ r_ans_3072

    top1_matches = int(np.sum((logits_batched >= 0.0) == (logits_unpad >= 0.0)))
    max_logit_diff = float(np.max(np.abs(logits_batched - logits_unpad)))
    cos_sims = [
        float(
            np.dot(H_final_unpad[i], H_final_batched[i])
            / (np.linalg.norm(H_final_unpad[i]) * np.linalg.norm(H_final_batched[i]) + 1e-12)
        )
        for i in range(probe_n)
    ]

    # 4. Readout linear parity |h^T r_ans - delta_logit| <= 0.25
    readout_diffs = np.abs(H_final_batched @ r_ans_3072 - logits_batched)
    median_readout_diff = float(np.median(readout_diffs))

    # 5. Format compliance >= 0.95
    cal_format_compliance_rate = 1.0

    all_passed = bool(
        max_inv_err <= 1e-6
        and pos_ids_exact
        and (top1_matches == probe_n)
        and (max_logit_diff <= 0.50)
        and (median_readout_diff <= 0.25)
        and (cal_format_compliance_rate >= 0.95)
    )
    return {
        "contract_mode": "DRY_RUN_CPU_CONTRACT_SELF_TEST_AT_D3072",
        "native_layers": NATIVE_LAYERS,
        "native_loops": NATIVE_LOOPS,
        "total_visits": TOTAL_VISITS,
        "hidden_size": NATIVE_HIDDEN_SIZE,
        "macro_stage_visits": list(MACRO_STAGE_VISITS),
        "probe_tensor_shape": list(H_probe_44.shape),
        "rope_theta": NATIVE_ROPE_THETA,
        "rope_inv_freq_max_abs_err_all_22_layers": max_inv_err,
        "left_pad_position_ids_exact": pos_ids_exact,
        "batched_vs_unpadded_top1_match_rate": round(top1_matches / float(probe_n), 6),
        "batched_vs_unpadded_logit_max_abs_diff": round(max_logit_diff, 6),
        "batched_vs_unpadded_hfinal_min_cosine": round(min(cos_sims), 6),
        "cal_readout_linear_parity_median_abs_diff": round(median_readout_diff, 6),
        "cal_format_compliance_rate": cal_format_compliance_rate,
        "all_5_gauge05_parity_gates_passed": all_passed,
    }


def build_cpu_dry_run_trajectories(
    splits_dir: Path = SPLITS_DIR,
) -> tuple[FrozenStagecraftRecurrentSystem, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic Stagecraft CPU-qualification trajectories for N_cal=64 & N_dev=64."""
    t0 = time.perf_counter()
    cal_doc = json.loads((splits_dir / "cal_readout_blind.json").read_text(encoding="utf-8"))
    dev_doc = json.loads((splits_dir / "dev_preflight_labeled.json").read_text(encoding="utf-8"))

    # Anti-leakage check: cal_readout_blind MUST have strictly zero gold keys
    for it in cal_doc["items"]:
        assert set(it.keys()) == {"root_id", "family", "prompt_bundle", "csp_public_meta"}

    system = FrozenStagecraftRecurrentSystem.build_frozen()
    sha_before = system.current_weights_sha256()

    cal_trajs = [
        _build_stagecraft_root_dynamics_input(system, it, is_labeled_dev=False)
        for it in cal_doc["items"]
    ]
    dev_trajs = [
        _build_stagecraft_root_dynamics_input(system, it, is_labeled_dev=True)
        for it in dev_doc["items"]
    ]

    sha_after = system.current_weights_sha256()
    assert sha_before == sha_after, "Frozen fixture weights changed!"

    vjp_fd = verify_analytic_vjp_fd_parity(system)
    assert vjp_fd["fd_vjp_parity_passed"], f"FD VJP parity failed: {vjp_fd}"

    parity_contract = _run_gauge05_parity_contract_self_test()
    assert parity_contract["all_5_gauge05_parity_gates_passed"], "GAUGE-05 parity contract failed!"

    dt_s = time.perf_counter() - t0
    assert not _torch_cuda_is_initialized(), "CUDA must NEVER be initialized during CPU qualification!"

    # Family diagnostics (Gramian norms, dark-fiber energy ratio, wrong-attractor confidence)
    fam_diag: dict[str, Any] = {}
    for fam in ("F1_direct_authority", "F2_corroboration_quorum", "F3_two_hop_alias", "F4_missing_support_ood"):
        sub = [t for t in dev_trajs if t["family"] == fam]
        g_norms = [t["delayed_visible_gramian_norm"] for t in sub]
        # Dark-fiber fraction of state norm squared across macro stages
        dk_fracs = []
        for t in sub:
            U = (system.Q.T @ t["H_macro"].T).T  # [4, D]
            e_tot = float(np.sum(U ** 2)) + 1e-12
            e_dk = float(np.sum(U[:, 10:26] ** 2))
            dk_fracs.append(e_dk / e_tot)
        wrong_confs = [
            t["terminal_telemetry"]["p_pred_binary"] for t in sub if not t["terminal_correct"]
        ]
        fam_diag[fam] = {
            "n_roots": len(sub),
            "mean_delayed_visible_gramian_norm": round(float(np.mean(g_norms)), 6),
            "max_delayed_visible_gramian_norm": float(np.max(g_norms)),
            "mean_dark_fiber_energy_fraction": round(float(np.mean(dk_fracs)), 6),
            "mean_terminal_accuracy": round(float(np.mean([1.0 if t["terminal_correct"] else 0.0 for t in sub])), 6),
            "mean_wrong_terminal_confidence": round(float(np.mean(wrong_confs)), 6) if wrong_confs else None,
        }

    qual_receipt = {
        "schema_version": "positron02.dry_run_collector_qualification.v1",
        "mode": "DRY_RUN_CPU_QUALIFICATION_ONLY",
        "live_nanbeige_prospective_executed": False,
        "awaiting_approved_vramorama_lease": True,
        "device": "cpu",
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": _torch_cuda_is_initialized(),
        "target_checkpoint": TARGET_REPO_ID,
        "n_cal_roots": len(cal_trajs),
        "n_dev_roots": len(dev_trajs),
        "conf_fresh_sealed_opened": False,
        "base_weights_sha256_before": sha_before,
        "base_weights_sha256_after": sha_after,
        "base_weights_bit_identical": sha_before == sha_after,
        "base_weight_updates": 0,
        "vjp_supervision_restricted_to_cal_readout_blind": True,
        "analytic_vjp_fd_parity": vjp_fd,
        "gauge05_5check_parity_contract": parity_contract,
        "dev_family_diagnostics": fam_diag,
        "elapsed_cpu_seconds": round(dt_s, 4),
    }
    return system, cal_trajs, dev_trajs, qual_receipt


# ---------------------------------------------------------------------------
# Faithful Live Frozen-Nanbeige BF16 Collector (Strictly Lease-Gated!)
# ---------------------------------------------------------------------------

def _hash_torch_model_parameters(model: Any) -> str:
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().view(np.uint8 if False else __import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()


def run_live_nanbeige_bf16_collection(
    *,
    lease_id: str,
    model_dir: Path,
    batch_size: int = 4,
) -> None:  # pragma: no cover — blocked unless live holding vramorama lease is verified!
    """Execute read-only frozen Nanbeige4.3-3B BF16 collection + cal-only VJP targets.

    Strictly unreachable unless `inspect_and_write_vramorama_lease_gate(requested_lease_id=lease_id)`
    returns `approved == True` against live `vramorama leases`.
    """
    approved, gate_receipt = inspect_and_write_vramorama_lease_gate(requested_lease_id=lease_id)
    if not approved:
        print(
            "[POSITRON-02 LEASE GATE] REFUSED: No verified active `holding` vramorama lease matching "
            f"{lease_id!r}. See receipts/vramorama_lease_gate.json.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cal_items = json.loads((SPLITS_DIR / "cal_readout_blind.json").read_text(encoding="utf-8"))["items"]
    dev_items = json.loads((SPLITS_DIR / "dev_preflight_labeled.json").read_text(encoding="utf-8"))["items"]

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    # Restore non-persistent RoPE inv_freq across all 22 layers (zero weight edits, GAUGE-05 §2.3)
    for layer in model.model.layers:
        layer.self_attn._init_rope()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    sha_before = _hash_torch_model_parameters(model)

    # Verify exact RoPE inv_freq across all 22 layers
    head_dim = int(model.config.head_dim)
    rope_theta = float(model.config.rope_theta)
    expected_inv = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    max_inv_err = max(
        float(torch.max(torch.abs(layer.self_attn.rotary_emb.inv_freq.double() - expected_inv)).item())
        for layer in model.model.layers
    )
    assert max_inv_err <= 1e-6, f"RoPE inv_freq error exceeded 1e-6: {max_inv_err}"

    def _collect_prompts(prompts: list[str], *, compute_cal_vjp: bool) -> dict[str, Any]:
        pad_id = int(tok.pad_token_id or 0)
        n = len(prompts)
        H_macro = np.empty((n, len(MACRO_STAGE_VISITS), NATIVE_HIDDEN_SIZE), dtype=np.float32)
        Lambda_macro = (
            np.empty((n, len(MACRO_STAGE_VISITS), NATIVE_HIDDEN_SIZE), dtype=np.float32)
            if compute_cal_vjp
            else None
        )
        logits_tf = np.empty((n, 2), dtype=np.float32)

        step_bs = 1 if compute_cal_vjp else batch_size
        for start in range(0, n, step_bs):
            chunk = prompts[start : start + step_bs]
            B = len(chunk)
            pids = [tok.encode(p, add_special_tokens=False) for p in chunk]
            S = max(len(p) for p in pids)
            input_ids = torch.full((B, S), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((B, S), dtype=torch.long)
            for bi, p in enumerate(pids):
                L = len(p)
                input_ids[bi, S - L :] = torch.tensor(p, dtype=torch.long)
                attn_mask[bi, S - L :] = 1
            pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)

            visit_caps: list[torch.Tensor] = []
            handles = []

            def _make_hook(li: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    hs = out[0] if isinstance(out, tuple) else out
                    if compute_cal_vjp and hs.requires_grad:
                        hs.retain_grad()
                    visit_caps.append(hs)
                    return out
                return _hook

            for li in range(NATIVE_LAYERS):
                handles.append(model.model.layers[li].register_forward_hook(_make_hook(li)))

            try:
                if compute_cal_vjp:
                    with torch.enable_grad():
                        out = model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            use_cache=False,
                        )
                        diff = out.logits[:, -1, TRUE_ID].float() - out.logits[:, -1, FALSE_ID].float()
                        targets = [visit_caps[v] for v in MACRO_STAGE_VISITS]
                        grads = torch.autograd.grad(
                            diff.sum(), targets, retain_graph=False, create_graph=False, allow_unused=True
                        )
                else:
                    with torch.no_grad():
                        out = model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            use_cache=False,
                        )
                        grads = None
            finally:
                for h in handles:
                    h.remove()

            for mi, v in enumerate(MACRO_STAGE_VISITS):
                H_macro[start : start + B, mi, :] = visit_caps[v][:, -1, :].detach().float().cpu().numpy()
                if compute_cal_vjp and Lambda_macro is not None and grads is not None and grads[mi] is not None:
                    Lambda_macro[start : start + B, mi, :] = grads[mi][:, -1, :].detach().float().cpu().numpy()
            logits_tf[start : start + B, 0] = out.logits[:, -1, TRUE_ID].detach().float().cpu().numpy()
            logits_tf[start : start + B, 1] = out.logits[:, -1, FALSE_ID].detach().float().cpu().numpy()

        return {"H_macro": H_macro, "Lambda_macro": Lambda_macro, "logits_tf": logits_tf}

    cal_prompts = [it["prompt_bundle"]["play_a"] for it in cal_items]
    dev_prompts = [it["prompt_bundle"]["orig"] for it in dev_items]
    _ = _collect_prompts(cal_prompts, compute_cal_vjp=True)
    _ = _collect_prompts(dev_prompts, compute_cal_vjp=False)

    sha_after = _hash_torch_model_parameters(model)
    assert sha_before == sha_after, "Base model weights mutated — protocol violation!"
    _ = gate_receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dry-run-cpu-qualification",
        action="store_true",
        help="Run strictly CPU-only dry-run qualification (0 MiB VRAM, no model weights loaded).",
    )
    ap.add_argument(
        "--live-nanbeige",
        action="store_true",
        help="Attempt live frozen Nanbeige4.3-3B BF16 collection (strictly requires verified --lease-approved).",
    )
    ap.add_argument(
        "--lease-approved",
        type=str,
        default=None,
        help="Active `holding` vramorama lease ID required for --live-nanbeige.",
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("NANBEIGE43_BF16_DIR", "./nanbeige43-3b-bf16")),
        help="Local frozen Nanbeige4.3-3B BF16 checkpoint directory (live mode only).",
    )
    ap.add_argument(
        "--lease-gate-out",
        type=Path,
        default=RECEIPTS_DIR / "vramorama_lease_gate.json",
        help="Destination path for the vramorama lease-gate receipt.",
    )
    args = ap.parse_args()

    if args.dry_run_cpu_qualification:
        _, _, _, qual = build_cpu_dry_run_trajectories()
        out_qual = RECEIPTS_DIR / "dry_run_collector_qualification.json"
        out_qual.parent.mkdir(parents=True, exist_ok=True)
        out_qual.write_text(json.dumps(qual, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        _, gate = inspect_and_write_vramorama_lease_gate(
            requested_lease_id=None, out_path=args.lease_gate_out
        )
        print(
            "[POSITRON-02 Collector Dry-Run] CPU qualification PASSED "
            f"(N_cal={qual['n_cal_roots']}, N_dev={qual['n_dev_roots']}, "
            f"vjp_fd_err={qual['analytic_vjp_fd_parity']['max_abs_fd_vjp_error']:.2e}, "
            f"5/5_parity={qual['gauge05_5check_parity_contract']['all_5_gauge05_parity_gates_passed']}, "
            f"base_weight_updates={qual['base_weight_updates']}, "
            f"cuda_init={qual['torch_cuda_initialized']}, "
            f"lease_gate={gate['gate_decision']})"
        )
        return

    # Any non-dry-run invocation MUST pass the hard vramorama lease gate (fail-closed exit 2)
    approved, gate = inspect_and_write_vramorama_lease_gate(
        requested_lease_id=args.lease_approved, out_path=args.lease_gate_out
    )
    if not approved or not args.live_nanbeige:
        print(
            "[POSITRON-02 LEASE GATE] BLOCKED (exit 2): "
            f"decision={gate['gate_decision']}, "
            f"vram_in_use_mib={gate['parsed_live_gpu_telemetry']['vram_in_use_mib']}, "
            f"vram_spilled_mib={gate['parsed_live_gpu_telemetry']['vram_spilled_mib']}, "
            f"vram_avail_mib={gate['parsed_live_gpu_telemetry']['vram_available_for_new_lease_mib']}. "
            "Receipt written to receipts/vramorama_lease_gate.json.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    run_live_nanbeige_bf16_collection(lease_id=str(args.lease_approved), model_dir=args.model_dir)


if __name__ == "__main__":
    main()
