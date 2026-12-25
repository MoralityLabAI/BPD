"""Loop Schedule Algebra (LSA) notation, parser, and non-interference verifier.

Conforms to MoralityLabAI's canonical 8-tuple LSA representation:
    (S, Phi, w, input, g, sigma, pi, rho)
with explicit visit symbols (reads, writes, is_observer), schedule words supporting
concatenation ('.'), integer powers ('^'), and parallel observer taps ('||'), and a
formal dataflow verifier separating passive coordinate observers (Arms A-D) from
state-mutating recurrent models (Dory 1.0, Dory 2.0, EBR, Prospective Proposals P1-P4).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any, Mapping


@dataclass(frozen=True)
class VisitSymbol:
    """Single physical module or passive observer application with typed registers."""

    name: str
    module: str
    reads: frozenset[str]
    writes: frozenset[str]
    is_observer: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.module or not self.writes:
            raise ValueError("visit symbol requires non-empty name, module, and writes")


@dataclass(frozen=True)
class ExpandedVisit:
    position: int
    symbol: VisitSymbol
    symbol_round: int
    module_round: int

    @property
    def label(self) -> str:
        return f"{self.symbol.name}@{self.symbol_round}"


class Word(ABC):
    @abstractmethod
    def symbols(self) -> tuple[VisitSymbol, ...]:
        """Return ordered visit symbols represented by this schedule word."""

    @abstractmethod
    def to_string(self) -> str:
        """Canonical LSA notation string."""

    def expand(self) -> tuple[ExpandedVisit, ...]:
        sym_counts: dict[str, int] = {}
        mod_counts: dict[str, int] = {}
        out: list[ExpandedVisit] = []
        for pos, sym in enumerate(self.symbols()):
            sym_counts[sym.name] = sym_counts.get(sym.name, 0) + 1
            mod_counts[sym.module] = mod_counts.get(sym.module, 0) + 1
            out.append(
                ExpandedVisit(
                    position=pos,
                    symbol=sym,
                    symbol_round=sym_counts[sym.name],
                    module_round=mod_counts[sym.module],
                )
            )
        return tuple(out)


@dataclass(frozen=True)
class SymbolWord(Word):
    symbol: VisitSymbol

    def symbols(self) -> tuple[VisitSymbol, ...]:
        return (self.symbol,)

    def to_string(self) -> str:
        return self.symbol.name


@dataclass(frozen=True)
class Concat(Word):
    parts: tuple[Word, ...]

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Concat requires at least one part")

    def symbols(self) -> tuple[VisitSymbol, ...]:
        return tuple(s for p in self.parts for s in p.symbols())

    def to_string(self) -> str:
        return ".".join(p.to_string() for p in self.parts)


@dataclass(frozen=True)
class Parallel(Word):
    """Parallel side-channel branches (e.g. O_sph || O_eng reading frozen state)."""

    branches: tuple[Word, ...]

    def __post_init__(self) -> None:
        if len(self.branches) < 2:
            raise ValueError("Parallel requires at least two branches")

    def symbols(self) -> tuple[VisitSymbol, ...]:
        return tuple(s for b in self.branches for s in b.symbols())

    def to_string(self) -> str:
        return "(" + " || ".join(b.to_string() for b in self.branches) + ")"


@dataclass(frozen=True)
class Power(Word):
    word: Word
    count: int

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("Power exponent must be non-negative")

    def symbols(self) -> tuple[VisitSymbol, ...]:
        return self.word.symbols() * self.count

    def to_string(self) -> str:
        inner = self.word.to_string()
        if isinstance(self.word, (Concat, Power)):
            return f"({inner})^{self.count}"
        return f"{inner}^{self.count}"


_TOKEN_RE = re.compile(r"\s*(\|\||[A-Za-z_][A-Za-z0-9_]*|\d+|[().^])")


def parse_word(expression: str, symbols: Mapping[str, VisitSymbol]) -> Word:
    """Parse LSA words with '.', '^', '()', and parallel observer taps '||'."""
    tokens: list[str] = []
    pos = 0
    while pos < len(expression):
        m = _TOKEN_RE.match(expression, pos)
        if m is None:
            raise ValueError(f"Invalid LSA syntax at offset {pos}: {expression[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise ValueError("Empty LSA schedule expression")

    idx = 0

    def parse_parallel() -> Word:
        nonlocal idx
        branches = [parse_sequence()]
        while idx < len(tokens) and tokens[idx] == "||":
            idx += 1
            branches.append(parse_sequence())
        return branches[0] if len(branches) == 1 else Parallel(tuple(branches))

    def parse_sequence() -> Word:
        nonlocal idx
        parts: list[Word] = []
        while idx < len(tokens) and tokens[idx] not in (")", "||"):
            if tokens[idx] == ".":
                idx += 1
                continue
            parts.append(parse_term())
        if not parts:
            raise ValueError("Empty LSA sequence")
        return parts[0] if len(parts) == 1 else Concat(tuple(parts))

    def parse_term() -> Word:
        nonlocal idx
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            val = parse_parallel()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError("Unclosed '(' in LSA expression")
            idx += 1
        else:
            if tok not in symbols:
                raise ValueError(f"Unknown LSA visit symbol: {tok!r}")
            val = SymbolWord(symbols[tok])
            idx += 1
        if idx < len(tokens) and tokens[idx] == "^":
            idx += 1
            if idx >= len(tokens) or not tokens[idx].isdigit():
                raise ValueError("LSA exponent must be a non-negative integer")
            val = Power(val, int(tokens[idx]))
            idx += 1
        return val

    parsed = parse_parallel()
    if idx != len(tokens):
        raise ValueError(f"Unexpected trailing LSA token: {tokens[idx]!r}")
    return parsed


@dataclass(frozen=True)
class LSAInstance:
    """Canonical 8-tuple Loop Schedule Algebra architectural specification."""

    name: str
    category: str  # frozen_observer_arm | upstream_comparator | prospective_proposal
    states: frozenset[str]
    modules: Mapping[str, str]
    symbols: Mapping[str, VisitSymbol]
    schedule_expr: str
    input_rule: str
    gradient_mask: str
    supervision_rule: str
    carry_policy: str
    update_law_rho: str
    modifies_base_state: bool
    source_pin: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def word(self) -> Word:
        return parse_word(self.schedule_expr, self.symbols)

    def expand(self) -> tuple[ExpandedVisit, ...]:
        return self.word.expand()

    def to_dict(self) -> dict[str, Any]:
        visits = self.expand()
        return {
            "name": self.name,
            "category": self.category,
            "S_states": sorted(self.states),
            "Phi_modules": dict(self.modules),
            "w_schedule": self.schedule_expr,
            "w_canonical": self.word.to_string(),
            "expanded_visit_count": len(visits),
            "model_visit_count": sum(1 for v in visits if not v.symbol.is_observer),
            "observer_visit_count": sum(1 for v in visits if v.symbol.is_observer),
            "input": self.input_rule,
            "g_gradient_mask": self.gradient_mask,
            "sigma_supervision": self.supervision_rule,
            "pi_carry": self.carry_policy,
            "rho_update_law": self.update_law_rho,
            "modifies_base_state": self.modifies_base_state,
            "source_pin": self.source_pin,
        }


def verify_passive_non_interference(instance: LSAInstance) -> dict[str, Any]:
    """Formal dataflow proof that passive observer taps cannot mutate model registers.

    Checks:
      1. Every symbol referenced in w is declared and registers belong to S.
      2. For every observer symbol O, writes(O) is disjoint from reads(M) and writes(M)
         of every non-observer model symbol M.
      3. No model symbol executes AFTER an observer writes a register read by any model symbol.
      4. Frozen observer arms must carry gradient_mask == 'frozen (empty set)'.
    """
    visits = instance.expand()
    model_reads: set[str] = set()
    model_writes: set[str] = set()
    observer_writes: set[str] = set()
    undeclared_regs: set[str] = set()

    for v in visits:
        for reg in v.symbol.reads | v.symbol.writes:
            if reg not in instance.states:
                undeclared_regs.add(reg)
        if v.symbol.is_observer:
            observer_writes |= set(v.symbol.writes)
        else:
            model_reads |= set(v.symbol.reads)
            model_writes |= set(v.symbol.writes)

    write_read_overlap = sorted(observer_writes & model_reads)
    write_write_overlap = sorted(observer_writes & model_writes)
    is_frozen_grad = instance.gradient_mask.startswith("frozen")
    passive_non_interfering = (
        not undeclared_regs
        and not write_read_overlap
        and not write_write_overlap
        and (not instance.modifies_base_state)
        and is_frozen_grad
    )

    return {
        "instance_name": instance.name,
        "category": instance.category,
        "undeclared_registers": sorted(undeclared_regs),
        "observer_writes_intersect_model_reads": write_read_overlap,
        "observer_writes_intersect_model_writes": write_write_overlap,
        "gradient_mask_frozen": is_frozen_grad,
        "modifies_base_state_declared": instance.modifies_base_state,
        "passive_non_interfering_verified": passive_non_interfering,
        "model_visits": sum(1 for v in visits if not v.symbol.is_observer),
        "observer_visits": sum(1 for v in visits if v.symbol.is_observer),
    }


def _nanbeige_core_symbols() -> dict[str, VisitSymbol]:
    return {
        "E_in": VisitSymbol(
            "E_in", "embed_tokens", frozenset({"x"}), frozenset({"h"}), False,
            "Token embedding lookup (166144 x 3072)",
        ),
        "L_22": VisitSymbol(
            "L_22", "layers_0_21", frozenset({"h", "kv"}), frozenset({"h", "kv"}), False,
            "22 sequential NanbeigeDecoderLayer passes (GQA 48Q/8KV + SwiGLU + Pre-RMSNorm)",
        ),
        "N": VisitSymbol(
            "N", "final_rmsnorm", frozenset({"h"}), frozenset({"h", "h_exit"}), False,
            "Shared RMSNorm applied at end of every loop (skip_loop_final_norm=false)",
        ),
        "H_lm": VisitSymbol(
            "H_lm", "lm_head", frozenset({"h"}), frozenset({"logits"}), False,
            "Untied linear LM head (3072 -> 166144)",
        ),
        "O_base": VisitSymbol(
            "O_base", "arm_a_observer", frozenset({"h", "h_exit", "logits"}), frozenset({"obs_a"}), True,
            "Read-only terminal confidence + native Euclidean readout observer",
        ),
        "O_sph": VisitSymbol(
            "O_sph", "arm_b_spherical_observer", frozenset({"h", "h_exit"}), frozenset({"obs_u", "obs_r"}), True,
            "Read-only polar decomposition u=h/||h||, r=||h|| + GL_d-transported metric sphere",
        ),
        "O_eng": VisitSymbol(
            "O_eng", "arm_c_energy_observer", frozenset({"h", "h_exit", "logits"}), frozenset({"obs_E"}), True,
            "Read-only symbolic constraint-consistency & cross-visit compatibility energy",
        ),
        "O_coda": VisitSymbol(
            "O_coda", "arm_d_meta_coda_observer",
            frozenset({"obs_a", "obs_u", "obs_r", "obs_E", "logits"}), frozenset({"obs_coda"}), True,
            "Read-only BPD meta-coda partial-chart observer with UNKNOWN abstention",
        ),
    }


def build_canonical_lsa_catalog() -> dict[str, LSAInstance]:
    """Return full LSA catalog: 4 frozen arms, 5 upstream comparators, 5 prospective proposals."""
    nb_syms = _nanbeige_core_symbols()
    nb_mods = {
        "embed_tokens": "Embedding(166144, 3072) [510.39M]",
        "layers_0_21": "22x NanbeigeDecoderLayer (Pre-RMSNorm, GQA 48Q/8KV hd=128 RoPE 120M, SwiGLU 10752) [3.149B]",
        "final_rmsnorm": "NanbeigeRMSNorm(3072, eps=1e-5) [3,072]",
        "lm_head": "Linear(3072, 166144, bias=False) [510.39M]",
    }
    nb_pin = "Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d"

    catalog: dict[str, LSAInstance] = {}

    # --- Four Frozen-Weight Experimental Arms ---
    catalog["arm_a_native_two_pass"] = LSAInstance(
        name="arm_a_native_two_pass",
        category="frozen_observer_arm",
        states=frozenset({"x", "h", "h_exit", "kv", "logits", "obs_a"}),
        modules={**nb_mods, "arm_a_observer": "Passive terminal confidence + Euclidean exit observer (0 trainable params)"},
        symbols=nb_syms,
        schedule_expr="E_in.(L_22.N)^2.H_lm.O_base",
        input_rule="h_0 = E_in(x); no re-injection into loop 2",
        gradient_mask="frozen (empty set)",
        supervision_rule="none (read-only evaluation; terminal logits & readout-blind cal stats)",
        carry_policy="per_loop KV cache (44 logical slots = 22 layers x 2 loops)",
        update_law_rho="Euclidean Pre-RMSNorm residual inside L_22; RMSNorm N at each loop exit",
        modifies_base_state=False,
        source_pin=nb_pin,
    )

    catalog["arm_b_spherical_observer"] = LSAInstance(
        name="arm_b_spherical_observer",
        category="frozen_observer_arm",
        states=frozenset({"x", "h", "h_exit", "kv", "logits", "obs_u", "obs_r"}),
        modules={**nb_mods, "arm_b_spherical_observer": "Passive polar (u, r) + GL_d metric-transported sphere observer (0 trainable params)"},
        symbols=nb_syms,
        schedule_expr="E_in.(L_22.N)^2.H_lm.O_sph",
        input_rule="h_0 = E_in(x); frozen forward pass identical bit-for-bit to Arm A",
        gradient_mask="frozen (empty set)",
        supervision_rule="none (read-only coordinate reparameterization h_v = r_v * u_v; r_v retained separately)",
        carry_policy="per_loop KV cache (44 logical slots) + read-only visit trace capture",
        update_law_rho="Base state stays Euclidean Pre-RMSNorm; observer maps h_v -> (u_v in S^{d-1}, r_v > 0) passively",
        modifies_base_state=False,
        source_pin=nb_pin,
    )

    catalog["arm_c_energy_observer"] = LSAInstance(
        name="arm_c_energy_observer",
        category="frozen_observer_arm",
        states=frozenset({"x", "h", "h_exit", "kv", "logits", "obs_E"}),
        modules={**nb_mods, "arm_c_energy_observer": "Passive 3-term constraint-consistency energy observer (0 trainable params, 0 grad steps)"},
        symbols=nb_syms,
        schedule_expr="E_in.(L_22.N)^2.H_lm.O_eng",
        input_rule="h_0 = E_in(x); frozen forward pass identical bit-for-bit to Arm A",
        gradient_mask="frozen (empty set)",
        supervision_rule="none (read-only symbolic constraint violation + transition compat + rewrite gauge energy)",
        carry_policy="per_loop KV cache (44 logical slots) + read-only visit trace capture",
        update_law_rho="Base state stays Euclidean Pre-RMSNorm; zero inner gradient descent steps (distinct from EBR)",
        modifies_base_state=False,
        source_pin=nb_pin,
    )

    catalog["arm_d_combined_meta_coda"] = LSAInstance(
        name="arm_d_combined_meta_coda",
        category="frozen_observer_arm",
        states=frozenset({"x", "h", "h_exit", "kv", "logits", "obs_a", "obs_u", "obs_r", "obs_E", "obs_coda"}),
        modules={
            **nb_mods,
            "arm_a_observer": "Passive terminal confidence observer",
            "arm_b_spherical_observer": "Passive polar (u, r) + GL_d-transported sphere observer",
            "arm_c_energy_observer": "Passive constraint-consistency energy observer",
            "arm_d_meta_coda_observer": "Passive partial-chart BPD meta-coda combiner + UNKNOWN abstention gate (0 trainable params)",
        },
        symbols=nb_syms,
        schedule_expr="E_in.(L_22.N)^2.H_lm.(O_base || O_sph || O_eng).O_coda",
        input_rule="h_0 = E_in(x); frozen forward pass identical bit-for-bit to Arm A",
        gradient_mask="frozen (empty set)",
        supervision_rule="none (read-only partial chart emitting {RESOLVE, PRESERVE_VALID, REINFORCE_WRONG, REGRESS, UNKNOWN})",
        carry_policy="per_loop KV cache (44 logical slots) + read-only visit trace capture",
        update_law_rho="Base state stays Euclidean Pre-RMSNorm; read-only combination of terminal conf, sphere+radius, and energy",
        modifies_base_state=False,
        source_pin=nb_pin,
    )

    # --- Upstream Recurrent Comparators ---
    dory1_syms = {
        "E_in": VisitSymbol("E_in", "embed_unit", frozenset({"x"}), frozenset({"u"}), False),
        "I_16": VisitSymbol("I_16", "input_16", frozenset({"u", "kv"}), frozenset({"u", "u_in", "kv"}), False),
        "R_40": VisitSymbol("R_40", "recurrent_40", frozenset({"u", "u_in", "kv"}), frozenset({"u", "kv"}), False),
        "O_16": VisitSymbol("O_16", "output_16", frozenset({"u", "kv"}), frozenset({"u", "kv"}), False),
        "H_sz": VisitSymbol("H_sz", "lm_head_sz", frozenset({"u"}), frozenset({"logits"}), False),
    }
    catalog["upstream_dory_1_0_4b"] = LSAInstance(
        name="upstream_dory_1_0_4b",
        category="upstream_comparator",
        states=frozenset({"x", "u", "u_in", "kv", "logits"}),
        modules={
            "embed_unit": "Unit-norm Embedding(131072, 2560)",
            "input_16": "16 nGPT sublayers (8 SWA/Full Attn + g_proj + 8 SwiGLU MLP)",
            "recurrent_40": "40 shared nGPT sublayers (20 Attn + 20 MLP, ngpt_alpha_init=0.05)",
            "output_16": "16 nGPT sublayers (8 Attn + 8 MLP)",
            "lm_head_sz": "Unit-norm LM head scaled by sz(131072)",
        },
        symbols=dory1_syms,
        schedule_expr="E_in.I_16.(R_40)^2.O_16.H_sz",
        input_rule="u_0 = justnorm(E_in(x)); u_in re-injected into every recurrent loop",
        gradient_mask="full pretraining (6T tokens NVFP4->BF16) + SFT + RLVR; elastic R in {1..4} at inference",
        supervision_rule="next-token CE + RLVR difficulty-aware loop curriculum",
        carry_policy="config per_loop KV cache; supports last_loop KV cache (constant 1-loop memory)",
        update_law_rho="Intrinsic nGPT hypersphere: u <- justnorm(u + |alpha| * (justnorm(block(u)) - u)); unit-norm weights",
        modifies_base_state=True,
        source_pin="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd388a9b348890ae1e00dacc5eb4d0c750d; arXiv:2611.03998v1",
    )

    dory2_syms = {
        "E_in": VisitSymbol("E_in", "embed", frozenset({"x"}), frozenset({"s"}), False),
        "I_14": VisitSymbol("I_14", "input_14", frozenset({"s", "kv_gdp"}), frozenset({"s", "h_in", "kv_gdp"}), False),
        "C_cond": VisitSymbol("C_cond", "loop_cond_mlp", frozenset({"tau_kappa"}), frozenset({"c_i"}), False),
        "R_24": VisitSymbol("R_24", "recurrent_24", frozenset({"s", "h_in", "c_i", "kv_gdp"}), frozenset({"r_i", "kv_gdp"}), False),
        "Delta": VisitSymbol("Delta", "adaptive_delta_gate", frozenset({"s", "r_i", "h_in", "c_i"}), frozenset({"s"}), False),
        "O_14": VisitSymbol("O_14", "output_14", frozenset({"s", "c_i", "kv_gdp"}), frozenset({"s", "kv_gdp"}), False),
        "H_lm": VisitSymbol("H_lm", "lm_head", frozenset({"s"}), frozenset({"logits"}), False),
    }
    catalog["upstream_dory_2_0_4b"] = LSAInstance(
        name="upstream_dory_2_0_4b",
        category="upstream_comparator",
        states=frozenset({"x", "s", "h_in", "r_i", "tau_kappa", "c_i", "kv_gdp", "logits"}),
        modules={
            "embed": "Embedding(131072, 3072)",
            "input_14": "14 hybrid GDP/FullAttn/MLP(relu2) sublayers",
            "loop_cond_mlp": "Sinusoidal (tau_i=i/k, kappa=k/4) -> 256-d loop conditioner",
            "recurrent_24": "24 shared conditioned GDP/FullAttn/MLP sublayers (rank-256 loop adapters)",
            "adaptive_delta_gate": "Token-channel + loop exit gate beta_i",
            "output_14": "14 conditioned hybrid GDP/FullAttn/MLP sublayers",
            "lm_head": "Linear(3072, 131072)",
        },
        symbols=dory2_syms,
        schedule_expr="E_in.I_14.(C_cond.R_24.Delta)^4.O_14.H_lm",
        input_rule="h_in = I_14(E_in(x)); tilde_s_i = s_{i-1} + h_in with loop-conditioned entry modulation",
        gradient_mask="delayed mixed-depth pretraining (3.5T 1-loop + 3.5T mixed k in {1..4}, 10% 1-loop rank override) + depth distillation",
        supervision_rule="next-token CE + depth distillation (k=4 teaches k=1) + GRPO RLVR",
        carry_policy="last_loop KV cache (3 full-attn layers in R_24) + fixed-size GDP state",
        update_law_rho="Non-nGPT adaptive-delta: s_i = s_{i-1} + beta_i * (r_i - s_{i-1}) with sinusoidal loop conditioning",
        modifies_base_state=True,
        source_pin="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16@d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
    )

    ebr_syms = {
        "Init": VisitSymbol("Init", "init_latent", frozenset({"x"}), frozenset({"z"}), False),
        "G_E": VisitSymbol("G_E", "scalar_energy_grad", frozenset({"z", "x"}), frozenset({"grad_E", "E_val"}), False),
        "P_sph": VisitSymbol("P_sph", "step_and_board_sphere", frozenset({"z", "grad_E"}), frozenset({"z"}), False),
        "Halt": VisitSymbol("Halt", "conv_residual_check", frozenset({"z"}), frozenset({"halted"}), False),
        "Dec": VisitSymbol("Dec", "board_head", frozenset({"z"}), frozenset({"logits"}), False),
    }
    catalog["upstream_ebr"] = LSAInstance(
        name="upstream_ebr",
        category="upstream_comparator",
        states=frozenset({"x", "z", "grad_E", "E_val", "halted", "logits"}),
        modules={
            "init_latent": "Random Gaussian / noisy solution latent board initialization",
            "scalar_energy_grad": "2-layer 2D-RoPE attention+SwiGLU ScalarEnergy E_theta(z, x) + autograd dE/dz",
            "step_and_board_sphere": "z <- sphere_rms(rms_norm(z) + sigma*eps - alpha*dE/dz)",
            "conv_residual_check": "Relative move r = mean(||z_t - z_{t-1}|| / ||z_{t-1}||) vs delta=0.25",
            "board_head": "Per-cell discrete board token decoder (algorithmic CSPs only)",
        },
        symbols=ebr_syms,
        schedule_expr="Init.((G_E.P_sph)^21.Halt)^4.Dec",
        input_rule="Additive puzzle embedding z + x inside ScalarEnergy at every microstep",
        gradient_mask="last grad_cycles=7 microsteps per segment carry second-order autograd graph (create_graph=True)",
        supervision_rule="ramped microstep CE + convergence BCE loss + forward/reverse SXM (explore_k=2)",
        carry_policy="z carried across M=4 outer segments, detached between segments",
        update_law_rho="Explicit inner gradient descent on learned scalar energy E(z,x) + whole-board unit-RMS sphere projection",
        modifies_base_state=True,
        source_pin="wwillchen/ebr@5036bda850a3db12f0db381935d1a4cbbfda9c30; arXiv:2611.08977v1",
    )

    # --- Prospective Nested-Loop Proposals (For Review Only) ---
    p1_syms = {
        "E_in": nb_syms["E_in"],
        "C_cond": VisitSymbol("C_cond", "cond_mlp_256", frozenset({"tau_kappa"}), frozenset({"c_i"}), False),
        "L_22c": VisitSymbol("L_22c", "layers_0_21_plus_rank64_adapt", frozenset({"h", "c_i", "kv"}), frozenset({"r_i", "kv"}), False),
        "N": VisitSymbol("N", "final_rmsnorm", frozenset({"r_i"}), frozenset({"r_i"}), False),
        "Delta": VisitSymbol("Delta", "adaptive_delta_exit", frozenset({"h", "r_i", "c_i"}), frozenset({"h"}), False),
        "MCoda": VisitSymbol("MCoda", "meta_coda_2l", frozenset({"h"}), frozenset({"h_coda"}), False),
        "H_lm": VisitSymbol("H_lm", "lm_head", frozenset({"h_coda"}), frozenset({"logits"}), False),
    }
    catalog["proposal_P1_loop_conditioned_coda"] = LSAInstance(
        name="proposal_P1_loop_conditioned_coda",
        category="prospective_proposal",
        states=frozenset({"x", "h", "r_i", "tau_kappa", "c_i", "kv", "h_coda", "logits"}),
        modules={
            **nb_mods,
            "cond_mlp_256": "Sinusoidal (tau_i, kappa) -> 256-d loop conditioner (zero-init)",
            "layers_0_21_plus_rank64_adapt": "Frozen L_22 + per-layer rank-64 loop-conditioned adapters",
            "adaptive_delta_exit": "Adaptive-delta gate beta_i (identity at init for K=2)",
            "meta_coda_2l": "2-layer BPD meta-coda readout/calibration block",
        },
        symbols=p1_syms,
        schedule_expr="E_in.(C_cond.L_22c.N.Delta)^4.MCoda.H_lm",
        input_rule="h_0 = E_in(x); step-0 exact equivalence with frozen Nanbeige at K=2",
        gradient_mask="adapters + conditioner + exit gate + meta-coda only (Stage 1); L_22 frozen",
        supervision_rule="task CE + Stagecraft symbolic consistency + rewrite invariance regularizer",
        carry_policy="last_loop KV cache option when K > 2",
        update_law_rho="Euclidean L_22 + Dory-2.0-style adaptive-delta loop update",
        modifies_base_state=True,
        source_pin="PROPOSAL_FOR_REVIEW_ONLY",
    )

    p3_syms = {
        "E_in": nb_syms["E_in"],
        "L_22": nb_syms["L_22"],
        "N": nb_syms["N"],
        "Enc_z": VisitSymbol("Enc_z", "coda_z_encoder", frozenset({"h_exit"}), frozenset({"z", "h_ctx"}), False),
        "G_E": VisitSymbol("G_E", "bottleneck_energy_2l", frozenset({"z", "h_ctx"}), frozenset({"grad_E"}), False),
        "P_sph": VisitSymbol("P_sph", "step_and_sphere", frozenset({"z", "grad_E"}), frozenset({"z"}), False),
        "Dec_z": VisitSymbol("Dec_z", "zero_init_coda_decoder", frozenset({"z", "h"}), frozenset({"h"}), False),
        "H_lm": nb_syms["H_lm"],
    }
    catalog["proposal_P3_ebr_coda_refiner"] = LSAInstance(
        name="proposal_P3_ebr_coda_refiner",
        category="prospective_proposal",
        states=frozenset({"x", "h", "h_exit", "h_ctx", "kv", "z", "grad_E", "logits"}),
        modules={
            **nb_mods,
            "coda_z_encoder": "Linear(2*3072 -> 256) bottleneck projection",
            "bottleneck_energy_2l": "2-layer 256-d scalar energy transformer E_phi(z; h_ctx)",
            "step_and_sphere": "Inner gradient descent step + RMS sphere projection",
            "zero_init_coda_decoder": "Zero-init residual projection from z -> h",
        },
        symbols=p3_syms,
        schedule_expr="E_in.(L_22.N)^2.Enc_z.((G_E.P_sph)^8)^2.Dec_z.H_lm",
        input_rule="Frozen Nanbeige 2-loop exits initialize bottleneck latent z_0 and stopgrad context h_ctx",
        gradient_mask="Enc_z + bottleneck_energy_2l + Dec_z with grad_cycles=4 second-order backprop; L_22 frozen",
        supervision_rule="microstep CE + convergence loss + SXM negative-mode exploration",
        carry_policy="z carried across M=2 segments (detached between segments); base KV cache frozen",
        update_law_rho="Outer frozen Euclidean Nanbeige + inner EBR gradient descent on compressed 256-d bottleneck",
        modifies_base_state=True,
        source_pin="PROPOSAL_FOR_REVIEW_ONLY",
    )

    p4_syms = {
        "E_in": nb_syms["E_in"],
        "L_22": nb_syms["L_22"],
        "N": nb_syms["N"],
        "Obs_SE": VisitSymbol("Obs_SE", "sphere_energy_encoder", frozenset({"h", "h_exit"}), frozenset({"se_feat"}), False),
        "M_coda": VisitSymbol("M_coda", "outer_coda_512", frozenset({"z_H", "se_feat"}), frozenset({"z_H", "abstain"}), False),
        "Bridge": VisitSymbol("Bridge", "zero_init_hl_bridge", frozenset({"h", "z_H"}), frozenset({"h"}), False),
        "H_lm": nb_syms["H_lm"],
    }
    catalog["proposal_P4_dual_timescale_meta_coda"] = LSAInstance(
        name="proposal_P4_dual_timescale_meta_coda",
        category="prospective_proposal",
        states=frozenset({"x", "h", "h_exit", "kv", "se_feat", "z_H", "abstain", "logits"}),
        modules={
            **nb_mods,
            "sphere_energy_encoder": "Metric-transported spherical + radial + constraint-energy encoder",
            "outer_coda_512": "2-layer 512-d outer H-timescale meta-coda + UNKNOWN abstention head",
            "zero_init_hl_bridge": "Zero-init rank-64 gated cross-timescale feedback z_H -> h_L",
        },
        symbols=p4_syms,
        schedule_expr="E_in.((L_22.N)^2.Obs_SE.M_coda.Bridge)^2.H_lm",
        input_rule="Inner Nanbeige L_22 runs 2 loops per outer meta-coda cycle; z_H0 = 0; Bridge zero-init",
        gradient_mask="Obs_SE + M_coda + Bridge on final outer cycle only; L_22 frozen",
        supervision_rule="task CE + transition supervision + rewrite calibration + abstention loss",
        carry_policy="z_H carried across K_outer=2 cycles; inner KV cache reset/last_loop per outer cycle",
        update_law_rho="Dual-timescale: inner Euclidean Pre-RMSNorm L_22 wrapped by outer adaptive-delta meta-coda",
        modifies_base_state=True,
        source_pin="PROPOSAL_FOR_REVIEW_ONLY",
    )

    return catalog
