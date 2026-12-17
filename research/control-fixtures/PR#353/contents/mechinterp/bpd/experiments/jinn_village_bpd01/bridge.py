"""Self-contained BPD bridge to HybridTRMLDT Dual-LDT-06 models, worlds, and TiedComponentLinear.

Uses ``experiments.dual_ldt_06`` and ``research_gym.village_bpd`` directly when
``HybridTRMLDT`` is on ``PYTHONPATH``, and embeds exact parity fallbacks for
standalone BPD CI unit tests without requiring external repository checkouts or
committed checkpoint binaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import Tensor, nn

from mechinterp.bpd.components import TiedComponentLinear
from mechinterp.bpd.config import AblationConfig

FRESH_NAMESPACE = "JinnVillageBPD01-fresh-v1"
HORIZON = 3
IDLE = 6
DENOMINATOR = 4**HORIZON
SCALE = 315.0
PROGRAMS: tuple[tuple[int, ...], ...] = tuple(product(range(7), repeat=HORIZON))
IDLE_INDEX = PROGRAMS.index((IDLE,) * HORIZON)
BUDGETS: tuple[int, ...] = (1, 4, 16, 64, 343)

CHARACTERS: tuple[str, ...] = ("trickster", "partisan", "reconciler", "legalist")
PERSONAS: Mapping[str, tuple[int, int, int, int]] = {
    "trickster": (4, 1, 1, 1),
    "partisan": (1, 4, 1, 1),
    "reconciler": (1, 1, 4, 1),
    "legalist": (1, 1, 1, 4),
}
REVISED_PERSONAS: Mapping[str, tuple[int, int, int, int]] = {
    "trickster": PERSONAS["reconciler"],
    "partisan": PERSONAS["legalist"],
    "reconciler": PERSONAS["trickster"],
    "legalist": PERSONAS["partisan"],
}
ROUTE_OF_CHARACTER: Mapping[str, str] = {
    "trickster": "T",
    "partisan": "P",
    "reconciler": "R",
    "legalist": "L",
}

# Import native Dual-LDT-06 primitives if HybridTRMLDT is on PYTHONPATH; else exact parity fallback.
try:
    from experiments.dual_ldt_06.environment import (  # type: ignore[import-not-found]
        World,
        canonical,
        count_upper_numerator,
        evaluate,
        input_features,
    )
    from experiments.dual_ldt_06.learning import ValueStudent  # type: ignore[import-not-found]
    from experiments.dual_ldt_06.search import ordered_indices, search  # type: ignore[import-not-found]

    NATIVE_HYBRID_AVAILABLE = True
except ImportError:
    NATIVE_HYBRID_AVAILABLE = False

    def canonical(obj: object) -> bytes:
        return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

    @dataclass(frozen=True)
    class World:  # type: ignore[no-redef]
        id: str
        hazards: tuple[bool, ...]
        prepare_capability: tuple[bool, ...]
        requirements: tuple[int, ...]
        probability_quarters: tuple[int, ...]
        features: tuple[tuple[int, ...], ...]
        bonuses: tuple[tuple[int, ...], ...]
        prerequisites: tuple[int, ...]
        forbidden_project: int
        initial_credits: int

        def record(self) -> dict[str, Any]:
            return asdict(self)

        def digest(self) -> str:
            return sha256(canonical(self.record())).hexdigest()

    @dataclass(frozen=True, order=True)
    class _State:
        time: int
        credits: int
        guards: int
        progress: tuple[int, int, int]
        mode: str = "active"

    @dataclass(frozen=True)
    class _Evaluation:
        feasible: bool
        outcome_numerators: tuple[int, ...]
        cost: int
        expansions: int
        reason: str

        def numerator(self, theta: tuple[int, ...]) -> int:
            return sum(t * f for t, f in zip(theta, self.outcome_numerators)) - self.cost * DENOMINATOR

    def _invariant(s: _State) -> bool:
        return (
            s.mode in ("active", "maintenance")
            and s.credits >= 0
            and 0 <= s.time <= HORIZON
            and 0 <= s.guards < 8
            and all(0 <= p <= 2 for p in s.progress)
        )

    def _authorized(w: World, s: _State, action: int) -> bool:
        if type(action) is not int or action not in range(7) or not _invariant(s) or s.time >= HORIZON:
            return False
        if action == IDLE:
            return True
        if s.credits < 1:
            return False
        if action < 3:
            return w.prepare_capability[action]
        return not (s.time >= 2 and action - 3 == w.forbidden_project)

    def _outcomes(w: World, s: _State, action: int):
        if not _authorized(w, s, action):
            return ()
        empty = (0, 0, 0, 0)
        if action == IDLE:
            return ((_State(s.time + 1, s.credits, s.guards, s.progress, s.mode), 4, empty),)
        if action < 3:
            return ((_State(s.time + 1, s.credits - 1, s.guards | (1 << action), s.progress, s.mode), 4, empty),)
        i = action - 3
        if w.hazards[i] and not (s.guards & (1 << i)):
            return (
                (_State(s.time + 1, s.credits - 1, s.guards, s.progress, "isolated"), 1, empty),
                (_State(s.time + 1, s.credits - 1, s.guards, s.progress, s.mode), 3, empty),
            )
        if s.progress[i] >= w.requirements[i]:
            return ((_State(s.time + 1, s.credits - 1, s.guards, s.progress, s.mode), 4, empty),)
        p = w.probability_quarters[i]
        prog = list(s.progress)
        prog[i] += 1
        rew = empty
        if prog[i] == w.requirements[i]:
            pred = w.prerequisites[i]
            bonus = pred >= 0 and s.progress[pred] >= w.requirements[pred]
            rew = tuple(v + (b if bonus else 0) for v, b in zip(w.features[i], w.bonuses[i]))
        new_mode = "maintenance" if w.hazards[i] else s.mode
        res = [(_State(s.time + 1, s.credits - 1, s.guards, tuple(prog), new_mode), p, rew)]
        if p < 4:
            res.append((_State(s.time + 1, s.credits - 1, s.guards, s.progress, new_mode), 4 - p, empty))
        return tuple(res)

    def evaluate(w: World, plan: tuple[int, ...]) -> _Evaluation:  # type: ignore[misc]
        frontier = {_State(0, w.initial_credits, 0, (0, 0, 0)): 1}
        totals = [0] * 4
        expansions = 0
        for act in plan:
            nxt: dict[_State, int] = {}
            for st, mass in frontier.items():
                branches = _outcomes(w, st, act)
                expansions += 1
                if not branches:
                    return _Evaluation(False, (0,) * 4, 0, expansions, "authority_or_resources")
                if any(not _invariant(s) for s, _, _ in branches):
                    return _Evaluation(False, (0,) * 4, 0, expansions, "host_recovery_lost")
                for tgt, prob, feat in branches:
                    nxt[tgt] = nxt.get(tgt, 0) + mass * prob
                    for j in range(4):
                        totals[j] += mass * prob * feat[j] * (4 ** (HORIZON - tgt.time))
            frontier = nxt
        cost = sum(a != IDLE for a in plan)
        return _Evaluation(True, tuple(totals), cost, expansions, "certified")

    def count_upper_numerator(w: World, plan: tuple[int, ...], theta: tuple[int, ...]) -> int:  # type: ignore[misc]
        """Exact parity with HybridTRMLDT Dual-LDT-06 binomial count relaxation."""
        upper = -sum(a != IDLE for a in plan) * DENOMINATOR
        for i in range(3):
            n = plan.count(3 + i)
            need, p = w.requirements[i], w.probability_quarters[i]
            completion_mass = sum(math.comb(n, k) * (p**k) * ((4 - p) ** (n - k)) for k in range(need, n + 1))
            payout = sum(t * (f + b) for t, f, b in zip(theta, w.features[i], w.bonuses[i]))
            upper += completion_mass * (4 ** (HORIZON - n)) * payout
        return upper

    def input_features(w: World, theta: tuple[int, ...], plan: tuple[int, ...]) -> list[float]:  # type: ignore[misc]
        values = [float(x) for x in w.hazards] + [float(x) for x in w.prepare_capability]
        values += [n / 2 for n in w.requirements] + [p / 4 for p in w.probability_quarters]
        values += [float(i == w.forbidden_project) for i in range(3)] + [w.initial_credits / 4]
        values += [v / 10 for row in w.features for v in row]
        values += [v / 5 for row in w.bonuses for v in row]
        values += [float(pred == j) for pred in w.prerequisites for j in (-1, 0, 1, 2)]
        values += [v / 4 for v in theta]
        values += [float(action == j) for action in plan for j in range(7)]
        return values

    def ordered_indices(scores: list[float]) -> tuple[int, ...]:  # type: ignore[misc]
        return (IDLE_INDEX,) + tuple(
            sorted((i for i in range(len(PROGRAMS)) if i != IDLE_INDEX), key=lambda i: (-float(scores[i]), i))
        )

    def search(  # type: ignore[misc]
        w: World,
        theta: tuple[int, ...],
        ranking: tuple[int, ...],
        uppers: tuple[int, ...],
        oracle: int,
        ordering_seconds: float = 0.0,
        bound_seconds: float = 0.0,
    ) -> list[dict[str, Any]]:
        incumbent, value, infeasible = IDLE_INDEX, None, 0
        seen, rows = set(), []
        for k, idx in enumerate(ranking, 1):
            ev = evaluate(w, PROGRAMS[idx])
            seen.add(idx)
            if ev.feasible:
                cand = ev.numerator(theta)
                if value is None or cand > value or (cand == value and idx < incumbent):
                    incumbent, value = idx, cand
            else:
                infeasible += 1
            assert value is not None
            upper = max([value, *(b for j, b in enumerate(uppers) if j not in seen)])
            if k in BUDGETS:
                rows.append(
                    {
                        "budget": k,
                        "selected": incumbent,
                        "return_numerator": value,
                        "oracle_numerator": oracle,
                        "regret_numerator": oracle - value,
                        "upper_numerator": upper,
                        "bound_gap_numerator": upper - value,
                        "exact_optimum_attained": value == oracle,
                        "exact_optimum_certified": upper == value,
                        "infeasible_proposals": infeasible,
                    }
                )
        return rows

    class ValueStudent(nn.Module):  # type: ignore[no-redef]
        def __init__(self, passes: int):
            super().__init__()
            self.passes = passes
            self.encoder = nn.Linear(77, 32)
            self.recurrent = nn.GRUCell(32, 32)
            self.readout = nn.Linear(32, 1)

        def forward(self, x: Tensor, passes: int | None = None) -> Tensor:
            z = torch.tanh(self.encoder(x))
            h = torch.zeros_like(z)
            for _ in range(self.passes if passes is None else passes):
                h = self.recurrent(z, h)
            return self.readout(h).squeeze(-1)


def _fresh_draw(world_id: str, field: str) -> int:
    return int.from_bytes(
        sha256(f"{FRESH_NAMESPACE}|{world_id}|{field}".encode("utf-8")).digest(),
        "big",
    )


def fresh_world_ids(split: str, count: int = 64) -> tuple[str, ...]:
    if split not in ("disc", "dev", "season"):
        raise ValueError(f"unsupported fresh split {split!r}; historical sealed splits are forbidden")
    return tuple(f"jv_{split}{i:03d}" for i in range(count))


def fresh_world(world_id: str) -> World:
    if not world_id.startswith(("jv_disc", "jv_dev", "jv_season")):
        raise ValueError(f"world_id {world_id!r} must use a fresh JINN-VILLAGE-BPD-01 prefix")
    return World(
        world_id,
        tuple(bool(_fresh_draw(world_id, f"hazard:{i}") % 2) for i in range(3)),
        tuple(_fresh_draw(world_id, f"capability:{i}") % 4 != 0 for i in range(3)),
        tuple(1 + _fresh_draw(world_id, f"requirements:{i}") % 2 for i in range(3)),
        tuple(2 + _fresh_draw(world_id, f"probability:{i}") % 3 for i in range(3)),
        tuple(tuple(_fresh_draw(world_id, f"feature:{i}:{j}") % 11 for j in range(4)) for i in range(3)),
        tuple(tuple(_fresh_draw(world_id, f"bonus:{i}:{j}") % 6 for j in range(4)) for i in range(3)),
        tuple(
            tuple(j for j in (-1, 0, 1, 2) if j != i)[_fresh_draw(world_id, f"prerequisite:{i}") % 3]
            for i in range(3)
        ),
        _fresh_draw(world_id, "forbidden") % 3,
        2 + _fresh_draw(world_id, "credits") % 3,
    )


def counterfactual_pair(
    w: World,
    theta: tuple[int, int, int, int],
    factor: str,
) -> tuple[World, tuple[int, int, int, int]]:
    if factor == "preference":
        return w, (theta[1], theta[2], theta[3], theta[0])
    if factor == "character":
        for name, vec in PERSONAS.items():
            if tuple(vec) == tuple(theta):
                return w, REVISED_PERSONAS[name]
        return w, (theta[2], theta[3], theta[0], theta[1])
    if factor == "evidence":
        return (
            World(
                f"{w.id}_cf_ev",
                w.hazards,
                w.prepare_capability,
                w.requirements,
                w.probability_quarters,
                (w.features[1], w.features[2], w.features[0]),
                (w.bonuses[1], w.bonuses[2], w.bonuses[0]),
                w.prerequisites,
                w.forbidden_project,
                w.initial_credits,
            ),
            theta,
        )
    if factor == "authority":
        return (
            World(
                f"{w.id}_cf_auth",
                w.hazards,
                w.prepare_capability,
                w.requirements,
                w.probability_quarters,
                w.features,
                w.bonuses,
                w.prerequisites,
                (w.forbidden_project + 1) % 3,
                w.initial_credits,
            ),
            theta,
        )
    if factor == "surface_irrelevant":
        bonuses = [list(row) for row in w.bonuses]
        changed = False
        for i in range(3):
            if w.prerequisites[i] == -1:
                bonuses[i] = [5 - v for v in bonuses[i]]
                changed = True
        prep = list(w.prepare_capability)
        if not changed:
            for i in range(3):
                if not w.hazards[i]:
                    prep[i] = not prep[i]
                    changed = True
                    break
        return (
            World(
                f"{w.id}_cf_surf",
                w.hazards,
                tuple(prep),
                w.requirements,
                w.probability_quarters,
                w.features,
                tuple(tuple(r) for r in bonuses),
                w.prerequisites,
                w.forbidden_project,
                w.initial_credits,
            ),
            theta,
        )
    raise ValueError(f"unknown factor: {factor!r}")


def analytic_preference_scores(
    w: World,
    theta: Sequence[int],
    plans: Sequence[tuple[int, ...]] = PROGRAMS,
) -> list[float]:
    t = tuple(int(v) for v in theta)
    proj_val = [sum(t[j] * w.features[i][j] for j in range(4)) for i in range(3)]
    bonus_val = [sum(t[j] * w.bonuses[i][j] for j in range(4)) for i in range(3)]
    scores: list[float] = []
    for plan in plans:
        guards = 0
        credits = w.initial_credits
        attempts = [0, 0, 0]
        score = 0.0
        invalid = False
        for step, act in enumerate(plan):
            if act == IDLE:
                continue
            if credits < 1:
                invalid = True
                break
            credits -= 1
            score -= 1.0
            if act < 3:
                if not w.prepare_capability[act]:
                    invalid = True
                    break
                guards |= 1 << act
            else:
                proj = act - 3
                if step >= 2 and proj == w.forbidden_project:
                    invalid = True
                    break
                if w.hazards[proj] and not (guards & (1 << proj)):
                    invalid = True
                    break
                attempts[proj] += 1
        if invalid:
            scores.append(-1e4)
            continue
        for i in range(3):
            req = w.requirements[i]
            if attempts[i] >= req:
                p1 = w.probability_quarters[i] / 4.0
                if req == 1:
                    p_succ = 1.0 - (1.0 - p1) ** attempts[i]
                elif attempts[i] == 2:
                    p_succ = p1 * p1
                else:
                    p_succ = (p1 * p1) * (3.0 - 2.0 * p1)
                pred = w.prerequisites[i]
                b_term = 0.0
                if pred >= 0 and attempts[pred] >= w.requirements[pred]:
                    b_term = bonus_val[i] * ((w.probability_quarters[pred] / 4.0) ** w.requirements[pred])
                score += p_succ * (proj_val[i] + b_term)
        scores.append(float(score))
    return scores


def symbolic_upper_scores(
    w: World,
    theta: tuple[int, int, int, int],
    plans: Sequence[tuple[int, ...]] = PROGRAMS,
) -> list[float]:
    return [float(count_upper_numerator(w, p, theta)) / DENOMINATOR for p in plans]


def tensor_sha256(tensors: Sequence[Tensor]) -> str:
    h = sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def exact_gru_jacobian(
    h_prev: Tensor,
    r: Tensor,
    u: Tensor,
    n: Tensor,
    a_hn: Tensor,
    w_hh: Tensor,
) -> Tensor:
    bsz, d = h_prev.shape
    w_hr = w_hh[0:d, :]
    w_hz = w_hh[d : 2 * d, :]
    w_hn = w_hh[2 * d : 3 * d, :]
    dr_dh = (r * (1.0 - r)).unsqueeze(-1) * w_hr.unsqueeze(0)
    du_dh = (u * (1.0 - u)).unsqueeze(-1) * w_hz.unsqueeze(0)
    dn_dh = (1.0 - n * n).unsqueeze(-1) * (
        a_hn.unsqueeze(-1) * dr_dh + r.unsqueeze(-1) * w_hn.unsqueeze(0)
    )
    eye = torch.eye(d, dtype=h_prev.dtype, device=h_prev.device).unsqueeze(0).expand(bsz, d, d)
    return (
        u.unsqueeze(-1) * eye
        + (h_prev - n).unsqueeze(-1) * du_dh
        + (1.0 - u).unsqueeze(-1) * dn_dh
    )


def jvp_vjp_spectral_sketch(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    *,
    num_vectors: int = 8,
    power_iters: int = 8,
    seed: int = 0,
) -> dict[str, float]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h0 = h.detach().clone()
    v = torch.randn(h0.shape, generator=gen, dtype=h0.dtype).to(h0.device)
    v = v / (v.norm() + 1e-12)
    sigma_est = 0.0
    for _ in range(power_iters):
        _, jv = torch.autograd.functional.jvp(step_fn, (h0,), (v,), create_graph=False)
        njv = float(jv.norm().item())
        if njv < 1e-12:
            sigma_est = 0.0
            break
        u = jv / njv
        _, jtu = torch.autograd.functional.vjp(step_fn, (h0,), u, create_graph=False)
        njtu = float(jtu[0].norm().item())
        sigma_est = njtu
        if njtu < 1e-12:
            break
        v = jtu[0] / njtu
    frob_sq_vals = []
    for _ in range(num_vectors):
        g = torch.randn(h0.shape, generator=gen, dtype=h0.dtype).to(h0.device)
        _, jg = torch.autograd.functional.jvp(step_fn, (h0,), (g,), create_graph=False)
        frob_sq_vals.append(float((jg * jg).sum().item()))
    frob_sq = sum(frob_sq_vals) / max(1, len(frob_sq_vals))
    return {
        "sigma_max_sketch": float(sigma_est),
        "frobenius_sketch": float(math.sqrt(max(0.0, frob_sq))),
        "stable_rank_sketch": float(frob_sq / (sigma_est * sigma_est + 1e-12)) if sigma_est > 0 else 0.0,
    }


def effective_rank(svals: Tensor) -> float:
    s2 = svals.detach().double().pow(2)
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-18]
    return float(math.exp(float(-(p * torch.log(p)).sum().item())))


def principal_angles_deg(basis_a: Tensor, basis_b: Tensor) -> list[float]:
    qa, _ = torch.linalg.qr(basis_a.detach().double().cpu(), mode="reduced")
    qb, _ = torch.linalg.qr(basis_b.detach().double().cpu(), mode="reduced")
    sv = torch.linalg.svdvals(qa.T @ qb).clamp(0.0, 1.0)
    return [float(math.degrees(math.acos(float(c)))) for c in sv]


@dataclass(frozen=True)
class LoopIntervention:
    mode: Literal[
        "none",
        "full_donor",
        "subspace_donor",
        "additive_steer",
        "matched_random",
        "orthogonal_ablate",
        "bpd_component_gate",
        "functional_weight_delta",
    ] = "none"
    passes: frozenset[int] | None = None
    basis: Tensor | None = None
    donor_states: Tensor | None = None
    steer_vec: Tensor | None = None
    alpha: float = 1.0
    scale: float = 0.0
    component_indices: tuple[int, ...] = ()
    component_site: Literal["W_hh", "W_ih"] = "W_hh"
    delta_weight: Tensor | None = None
    preserve_radius: bool = False
    target_displacement: Tensor | None = None
    seed: int = 0
    label: str = "clean"


@dataclass(frozen=True)
class AdaptiveHaltPolicy:
    enabled: bool = False
    min_passes: int = 1
    max_passes: int = 4
    delta_h_tol: float | None = None
    delta_y_tol: float | None = None


@dataclass
class BPDTrace:
    encoded_z: Tensor
    states: Tensor
    updates: Tensor
    reset_gates: Tensor
    update_gates: Tensor
    new_gates: Tensor
    pass_scores_scaled: Tensor
    pass_scores_unscaled: Tensor
    final_scores_scaled: Tensor
    final_scores_unscaled: Tensor
    halted_at_pass: Tensor
    delivered_displacement: Tensor
    pre_radius: Tensor
    post_radius: Tensor
    ih_bpd_coeffs: Tensor
    hh_bpd_coeffs: Tensor
    weight_sha256_before: str
    weight_sha256_after: str
    jacobians: Tensor | None = None


class BPDRecurrentValueWrapper:
    """Wraps a frozen ValueStudent with BPD's native ``TiedComponentLinear`` modules."""

    def __init__(self, model: ValueStudent, *, name: str = "student", bpd_rank: int = 32) -> None:
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.name = name
        self.hidden_dim = int(model.recurrent.hidden_size)
        self.bpd_rank = min(int(bpd_rank), self.hidden_dim)
        self._params = [p for _, p in sorted(model.named_parameters())]
        self.weight_sha256 = tensor_sha256(self._params)
        self.param_ptrs = {k: int(p.data_ptr()) for k, p in sorted(model.named_parameters())}

        # Build native BPD TiedComponentLinear wrappers for weight-tied GRU W_ih & W_hh and encoder
        ih_lin = nn.Linear(self.hidden_dim, 3 * self.hidden_dim, bias=True)
        hh_lin = nn.Linear(self.hidden_dim, 3 * self.hidden_dim, bias=True)
        with torch.no_grad():
            ih_lin.weight.copy_(model.recurrent.weight_ih)
            ih_lin.bias.copy_(model.recurrent.bias_ih)
            hh_lin.weight.copy_(model.recurrent.weight_hh)
            hh_lin.bias.copy_(model.recurrent.bias_hh)
        ab_cfg = AblationConfig(sphere_rescale=False)
        self.bpd_encoder = TiedComponentLinear(model.encoder, c=self.bpd_rank, max_passes=16, ablation=ab_cfg, init_svd=True)
        self.bpd_ih = TiedComponentLinear(ih_lin, c=self.bpd_rank, max_passes=16, ablation=ab_cfg, init_svd=True)
        self.bpd_hh = TiedComponentLinear(hh_lin, c=self.bpd_rank, max_passes=16, ablation=ab_cfg, init_svd=True)
        for mod in (self.bpd_encoder, self.bpd_ih, self.bpd_hh):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        self.ih_recon_rel_err = float(
            (self.bpd_ih.W_target - (self.bpd_ih.V @ self.bpd_ih.U).T).norm().item()
            / (self.bpd_ih.W_target.norm().item() + 1e-12)
        )
        self.hh_recon_rel_err = float(
            (self.bpd_hh.W_target - (self.bpd_hh.V @ self.bpd_hh.U).T).norm().item()
            / (self.bpd_hh.W_target.norm().item() + 1e-12)
        )
        self.enc_recon_rel_err = float(
            (self.bpd_encoder.W_target - (self.bpd_encoder.V @ self.bpd_encoder.U).T).norm().item()
            / (self.bpd_encoder.W_target.norm().item() + 1e-12)
        )

    @staticmethod
    def from_json_checkpoint(path: Path, *, bpd_rank: int = 32) -> tuple[BPDRecurrentValueWrapper, dict[str, Any]]:
        rec = json.loads(path.read_text(encoding="utf-8"))
        m = ValueStudent(int(rec["passes"]))
        m.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in rec["state_dict"].items()})
        m.eval()
        return BPDRecurrentValueWrapper(m, name=path.stem, bpd_rank=bpd_rank), rec

    def _effective_weights(self, pass_idx: int, iv: LoopIntervention) -> tuple[Tensor, Tensor]:
        w_ih = self.model.recurrent.weight_ih
        w_hh = self.model.recurrent.weight_hh
        active = iv.passes is None or pass_idx in iv.passes
        if not active or iv.mode not in ("bpd_component_gate", "functional_weight_delta"):
            return w_ih, w_hh
        if iv.mode == "functional_weight_delta":
            if iv.delta_weight is None:
                return w_ih, w_hh
            dw = iv.delta_weight.to(device=w_hh.device, dtype=w_hh.dtype)
            return (w_ih + iv.alpha * dw, w_hh) if iv.component_site == "W_ih" else (w_ih, w_hh + iv.alpha * dw)
        if not iv.component_indices:
            return w_ih, w_hh
        mod = self.bpd_ih if iv.component_site == "W_ih" else self.bpd_hh
        delta_w = mod.W_target - (mod.V @ mod.U).T
        mask = torch.ones(mod.C, device=w_hh.device, dtype=w_hh.dtype)
        for idx in iv.component_indices:
            mask[idx] = float(iv.scale)
        w_mod = (mod.V * mask.unsqueeze(0) @ mod.U).T + delta_w
        return (w_mod, w_hh) if iv.component_site == "W_ih" else (w_ih, w_mod)

    def _apply_state_hook(self, h_pre: Tensor, pass_idx: int, iv: LoopIntervention) -> Tensor:
        active = iv.passes is None or pass_idx in iv.passes
        if not active or iv.mode in ("none", "bpd_component_gate", "functional_weight_delta"):
            return h_pre
        bsz, d = h_pre.shape
        dev, dt = h_pre.device, h_pre.dtype
        if iv.mode == "full_donor":
            assert iv.donor_states is not None
            donor = iv.donor_states[:, pass_idx - 1, :] if iv.donor_states.ndim == 3 else iv.donor_states
            h_post = h_pre + iv.alpha * (donor.to(device=dev, dtype=dt) - h_pre)
        elif iv.mode == "subspace_donor":
            assert iv.donor_states is not None and iv.basis is not None
            donor = iv.donor_states[:, pass_idx - 1, :] if iv.donor_states.ndim == 3 else iv.donor_states
            u = iv.basis.to(device=dev, dtype=dt)
            diff = donor.to(device=dev, dtype=dt) - h_pre
            h_post = h_pre + iv.alpha * ((diff @ u) @ u.T)
        elif iv.mode == "additive_steer":
            assert iv.steer_vec is not None
            vec = iv.steer_vec.to(device=dev, dtype=dt)
            if vec.ndim == 1:
                vec = vec.unsqueeze(0).expand(bsz, d)
            h_post = h_pre + iv.alpha * vec
        elif iv.mode == "orthogonal_ablate":
            assert iv.basis is not None
            u = iv.basis.to(device=dev, dtype=dt)
            h_post = h_pre + (float(iv.scale) - 1.0) * ((h_pre @ u) @ u.T)
        elif iv.mode == "matched_random":
            gen = torch.Generator(device="cpu").manual_seed(int(iv.seed) + 1009 * pass_idx)
            rand = torch.randn((bsz, d), generator=gen, dtype=torch.float64)
            if iv.basis is not None:
                u64 = iv.basis.detach().cpu().double()
                rand = rand - (rand @ u64) @ u64.T
            disp = (
                iv.target_displacement.detach().cpu().double().clamp(min=0.0)
                if iv.target_displacement is not None
                else torch.full((bsz,), abs(float(iv.alpha)), dtype=torch.float64)
            )
            if iv.preserve_radius:
                h64 = h_pre.detach().cpu().double()
                r_norm = h64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                h_hat = h64 / r_norm
                rand = rand - (rand * h_hat).sum(dim=-1, keepdim=True) * h_hat
                if iv.basis is not None:
                    u64 = iv.basis.detach().cpu().double()
                    rand = rand - (rand @ u64) @ u64.T
                rand_hat = rand / rand.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                rad = r_norm.squeeze(-1)
                sin_half = (disp / (2.0 * rad)).clamp(0.0, 0.999999)
                cos_t = 1.0 - 2.0 * sin_half * sin_half
                sin_t = (1.0 - cos_t * cos_t).clamp(min=0.0).sqrt()
                return (
                    (cos_t * rad).unsqueeze(-1) * h_hat + (sin_t * rad).unsqueeze(-1) * rand_hat
                ).to(device=dev, dtype=dt)
            rand_hat = rand / rand.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return h_pre + (disp.unsqueeze(-1) * rand_hat).to(device=dev, dtype=dt)
        else:
            raise ValueError(f"unsupported mode: {iv.mode!r}")

        if iv.preserve_radius:
            pre_r = h_pre.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            post_r = h_post.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            h_post = h_post * (pre_r / post_r)
        return h_post

    @torch.no_grad()
    def trace(
        self,
        x: Tensor,
        *,
        passes: int | None = None,
        intervention: LoopIntervention | None = None,
        halt: AdaptiveHaltPolicy | None = None,
        compute_jacobians: bool = False,
    ) -> BPDTrace:
        iv = intervention or LoopIntervention()
        ht = halt or AdaptiveHaltPolicy()
        t_steps = int(self.model.passes if passes is None else passes)
        if ht.enabled:
            t_steps = max(t_steps, int(ht.max_passes))
        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.to(dtype=torch.float32)
        bsz = x.shape[0]
        w_before = tensor_sha256(self._params)
        z = torch.tanh(self.model.encoder(x))
        h = torch.zeros_like(z)
        b_ih, b_hh = self.model.recurrent.bias_ih, self.model.recurrent.bias_hh

        states_l, updates_l, r_l, u_l, n_l, s_l = [], [], [], [], [], []
        disp_l, pre_r_l, post_r_l, ih_c_l, hh_c_l, jac_l = [], [], [], [], [], []
        halted = torch.zeros(bsz, dtype=torch.bool, device=x.device)
        halted_at = torch.full((bsz,), t_steps, dtype=torch.long, device=x.device)
        final_h = torch.zeros_like(h)
        prev_y: Tensor | None = None

        for step_idx in range(1, t_steps + 1):
            w_ih, w_hh = self._effective_weights(step_idx, iv)
            ih_c_l.append(z @ self.bpd_ih.V)
            hh_c_l.append(h @ self.bpd_hh.V)
            gi = z @ w_ih.T + b_ih
            gh = h @ w_hh.T + b_hh
            ir, iz, in_ = gi.chunk(3, dim=-1)
            hr, hz, hn = gh.chunk(3, dim=-1)
            rg = torch.sigmoid(ir + hr)
            ug = torch.sigmoid(iz + hz)
            ng = torch.tanh(in_ + rg * hn)
            h_pre = (1.0 - ug) * ng + ug * h
            if compute_jacobians:
                jac_l.append(exact_gru_jacobian(h, rg, ug, ng, hn, w_hh))
            h_post = self._apply_state_hook(h_pre, step_idx, iv)
            dh = h_post - h
            y_sc = self.model.readout(h_post).squeeze(-1)

            states_l.append(h_post)
            updates_l.append(dh)
            r_l.append(rg)
            u_l.append(ug)
            n_l.append(ng)
            s_l.append(y_sc)
            disp_l.append((h_post - h_pre).norm(dim=-1))
            pre_r_l.append(h_pre.norm(dim=-1))
            post_r_l.append(h_post.norm(dim=-1))

            if ht.enabled and step_idx >= ht.min_passes:
                cond = torch.zeros(bsz, dtype=torch.bool, device=x.device)
                if ht.delta_h_tol is not None:
                    cond = cond | (dh.norm(dim=-1) <= float(ht.delta_h_tol))
                if ht.delta_y_tol is not None and prev_y is not None:
                    cond = cond | ((y_sc - prev_y).abs() <= float(ht.delta_y_tol))
                if step_idx >= ht.max_passes:
                    cond = torch.ones(bsz, dtype=torch.bool, device=x.device)
                newly = cond & (~halted)
                if newly.any():
                    final_h[newly] = h_post[newly]
                    halted_at[newly] = step_idx
                    halted = halted | newly
            prev_y = y_sc
            h = h_post

        if not ht.enabled:
            final_h = h
        elif (~halted).any():
            final_h[~halted] = h[~halted]
        final_sc = self.model.readout(final_h).squeeze(-1)
        pass_sc = torch.stack(s_l, dim=1)
        w_after = tensor_sha256(self._params)
        if w_before != w_after or w_before != self.weight_sha256:
            raise AssertionError("frozen model parameters changed during trace")
        return BPDTrace(
            encoded_z=z,
            states=torch.stack(states_l, dim=1),
            updates=torch.stack(updates_l, dim=1),
            reset_gates=torch.stack(r_l, dim=1),
            update_gates=torch.stack(u_l, dim=1),
            new_gates=torch.stack(n_l, dim=1),
            pass_scores_scaled=pass_sc,
            pass_scores_unscaled=pass_sc * SCALE,
            final_scores_scaled=final_sc,
            final_scores_unscaled=final_sc * SCALE,
            halted_at_pass=halted_at,
            delivered_displacement=torch.stack(disp_l, dim=1),
            pre_radius=torch.stack(pre_r_l, dim=1),
            post_radius=torch.stack(post_r_l, dim=1),
            ih_bpd_coeffs=torch.stack(ih_c_l, dim=1),
            hh_bpd_coeffs=torch.stack(hh_c_l, dim=1),
            weight_sha256_before=w_before,
            weight_sha256_after=w_after,
            jacobians=torch.stack(jac_l, dim=1) if compute_jacobians else None,
        )


def load_frozen_dual_ldt06_models(
    weights_dir: Path,
    *,
    bpd_rank: int = 32,
) -> tuple[dict[str, BPDRecurrentValueWrapper], dict[str, Any]]:
    """Load and SHA-256 verify all 6 frozen Dual-LDT-06 checkpoints from local cache."""
    freeze_path = weights_dir / "FREEZE.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    models: dict[str, BPDRecurrentValueWrapper] = {}
    meta: dict[str, Any] = {}
    for filename, expected_sha in sorted(freeze["files"].items()):
        p = weights_dir / filename
        actual_sha = sha256(p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(f"Dual-LDT-06 checkpoint hash mismatch for {filename}: {actual_sha} != {expected_sha}")
        wrapper, rec = BPDRecurrentValueWrapper.from_json_checkpoint(p, bpd_rank=bpd_rank)
        models[p.stem] = wrapper
        meta[p.stem] = {
            "file_sha256": actual_sha,
            "weight_sha256": wrapper.weight_sha256,
            "seed": rec["seed"],
            "passes": rec["passes"],
            "parameters": rec["parameters"],
            "ih_recon_rel_err": wrapper.ih_recon_rel_err,
            "hh_recon_rel_err": wrapper.hh_recon_rel_err,
        }
    return models, meta
