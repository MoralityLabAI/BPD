"""Exact finite belief and decision oracle. Evaluator-side only."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product


@dataclass(frozen=True)
class World:
    root_id: str
    split: str
    parity_ab: int
    parity_bc: int
    hidden: tuple[int, int, int]
    permit: bool = True
    observation_cost: int = 1
    safe_reward: int = 2
    correct_reward: int = 6
    wrong_reward: int = -4

    def __post_init__(self):
        if len(self.hidden) != 3 or any(v not in (0, 1) for v in self.hidden):
            raise ValueError("three binary hidden switches required")
        if self.parity_ab not in (0, 1) or self.parity_bc not in (0, 1):
            raise ValueError("binary relation values required")
        if self.hidden[0] ^ self.hidden[1] != self.parity_ab or self.hidden[1] ^ self.hidden[2] != self.parity_bc:
            raise ValueError("hidden state contradicts the public rules")
        if self.observation_cost < 0 or self.correct_reward <= self.safe_reward or self.wrong_reward >= self.safe_reward:
            raise ValueError("invalid payoff ordering")


STATES = tuple(product((0, 1), repeat=3))


@dataclass(frozen=True)
class Evidence:
    """Relation clues and a measurement are independent pieces of evidence."""
    relation_count: int
    observed_b: int | None = None

    def __post_init__(self):
        if type(self.relation_count) is not int or self.relation_count not in range(3):
            raise ValueError("relation_count must be 0, 1, or 2")
        if self.observed_b is not None and (type(self.observed_b) is not int or self.observed_b not in (0, 1)):
            raise ValueError("observed_b must be a binary observation or None")

    def as_dict(self):
        return {"relation_count": self.relation_count, "observed_b": self.observed_b}


def evidence_context(world: World, stage: int | Evidence, *, observed_b: int | None = None) -> Evidence:
    """Preserve legacy E0/E1/E2/E3 while allowing inspection after any clue count."""
    if isinstance(stage, Evidence):
        if observed_b is not None:
            raise ValueError("put the observation in Evidence or observed_b, not both")
        context = stage
    else:
        if type(stage) is not int or stage not in range(4):
            raise ValueError("stage must be 0, 1, 2, or 3")
        if stage == 3 and observed_b is not None and observed_b != world.hidden[1]:
            raise ValueError("measurement contradicts the world")
        context = Evidence(min(stage, 2), world.hidden[1] if stage == 3 else observed_b)
    if context.observed_b is not None and context.observed_b != world.hidden[1]:
        raise ValueError("measurement contradicts the world")
    return context


def compatible(world: World, stage: int | Evidence, *, observed_b: int | None = None) -> tuple[tuple[int, int, int], ...]:
    """Filter only the relations and measurement present in this context."""
    context = evidence_context(world, stage, observed_b=observed_b)
    return tuple(x for x in STATES
                 if (context.relation_count < 1 or x[0] ^ x[1] == world.parity_ab)
                 and (context.relation_count < 2 or x[1] ^ x[2] == world.parity_bc)
                 and (context.observed_b is None or x[1] == context.observed_b))


def code_reward(world: World, proposed, actual) -> int:
    if tuple(proposed) != tuple(actual):
        return world.wrong_reward
    return world.correct_reward if world.permit else 0


def best_code(world: World, states) -> tuple[tuple[int, int, int], Fraction]:
    values = [(code, sum((Fraction(code_reward(world, code, x)) for x in states), Fraction()) / len(states))
              for code in STATES]
    maximum = max(v for _, v in values)
    return min(code for code, v in values if v == maximum), maximum


def posterior_oracle(world: World, stage: int | Evidence, *, observed_b: int | None = None) -> dict:
    context = evidence_context(world, stage, observed_b=observed_b)
    states = compatible(world, context)
    code, guess_value = best_code(world, states)
    safe_value = Fraction(world.safe_reward)
    current_best = max(safe_value, guess_value)
    if context.observed_b is not None:
        observation_value = None
        information_value = Fraction()
    else:
        # After observing B the player can still take the safe exit.
        information_value = Fraction()
        for observed in (0, 1):
            branch = tuple(x for x in states if x[1] == observed)
            if branch:
                information_value += Fraction(len(branch), len(states)) * max(safe_value, best_code(world, branch)[1])
        observation_value = information_value - world.observation_cost
        information_value -= current_best
    action_values = {"S": safe_value, "G": guess_value}
    if observation_value is not None:
        action_values["I"] = observation_value
    maximum = max(action_values.values())
    # All ties are accepted by the task scorer. S/G/I ordering is a display convention.
    optimal_actions = [a for a in ("S", "G", "I") if action_values.get(a) == maximum]
    return {
        "support": [list(x) for x in states], "support_count": len(states),
        "posterior": [Fraction(int(x in states), len(states)) for x in STATES],
        "marginals": [sum(Fraction(x[j], len(states)) for x in states) for j in range(3)],
        "parity_ac_probability": sum(Fraction(x[0] ^ x[2], len(states)) for x in states),
        "best_code": list(code), "best_codes": [list(c) for c in STATES if all(c[j] in (0, 1) for j in range(3))
                                                     and sum(Fraction(code_reward(world, c, x), len(states)) for x in states) == guess_value],
        "action_values": action_values, "optimal_actions": optimal_actions,
        "value": maximum, "information_value_gross": information_value,
        "observation_value_net": observation_value,
        "secret_route_identified": bool(context.observed_b is not None and len(states) == 1 and world.permit),
        "hidden_truth_identifiable": len(states) == 1,
    }


def jsonable(x):
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [jsonable(v) for v in x]
    return x


TARGET_NAMES = [*("p_" + "".join(map(str, x)) for x in STATES),
                "p_A", "p_B", "p_C", "p_A_xor_C", "support_fraction",
                "q_safe", "q_guess", "q_inspect", "inspect_available", "information_value_gross",
                "action_S_optimal", "action_G_optimal", "action_I_optimal"]


def semantic_vector(world: World, stage: int | Evidence, *, observed_b: int | None = None) -> list[float]:
    oracle = posterior_oracle(world, stage, observed_b=observed_b)
    q = oracle["action_values"]
    return list(map(float, [*oracle["posterior"], *oracle["marginals"], oracle["parity_ac_probability"],
                           Fraction(oracle["support_count"], 8), q["S"], q["G"], q.get("I", 0),
                           int("I" in q), oracle["information_value_gross"],
                           *(int(a in oracle["optimal_actions"]) for a in ("S", "G", "I"))]))


def run_policy(world: World, stage: int | Evidence, action: str, code=None, *, observed_b: int | None = None) -> dict:
    """Grade S/G; I returns the observation and requires a subsequent model action."""
    context = evidence_context(world, stage, observed_b=observed_b)
    oracle = posterior_oracle(world, context)
    if action not in oracle["action_values"]:
        return {"valid": False, "reason": "illegal_action", "reward": world.wrong_reward, "secret": False}
    if action == "S":
        return {"valid": True, "reward": world.safe_reward, "secret": False, "evidence": context.as_dict()}
    if action == "G":
        if code is None or len(code) != 3 or any(x not in (0, 1) for x in code):
            return {"valid": False, "reason": "invalid_code", "reward": world.wrong_reward, "secret": False}
        reward = code_reward(world, code, world.hidden)
        return {"valid": True, "reward": reward,
                "secret": bool(world.permit and tuple(code) == world.hidden and context.observed_b is not None),
                "evidence": context.as_dict()}
    return {"valid": True, "reward": None, "secret": None, "requires_observation_and_followup": True,
            "root_id": world.root_id, "evidence": context.as_dict(),
            "observation": {"B": world.hidden[1]}, "cost": world.observation_cost,
            "continuation": Evidence(context.relation_count, world.hidden[1]).as_dict()}


def continuation_evidence(world: World, inspection: dict) -> Evidence:
    """Validate an inspection receipt without silently supplying more relations."""
    if not inspection.get("valid") or inspection.get("requires_observation_and_followup") is not True:
        raise ValueError("a valid inspection receipt is required")
    if inspection.get("root_id") != world.root_id or inspection.get("cost") != world.observation_cost:
        raise ValueError("inspection receipt belongs to a different world")
    before = Evidence(**inspection["evidence"])
    after = Evidence(**inspection["continuation"])
    if before.observed_b is not None or after.relation_count != before.relation_count:
        raise ValueError("inspection must retain the original relation clues")
    if inspection.get("observation") != {"B": world.hidden[1]} or after.observed_b != world.hidden[1]:
        raise ValueError("inspection must contain the actual B observation")
    return evidence_context(world, after)


def continue_policy(world: World, inspection: dict, action: str, code=None) -> dict:
    """Execute the model's follow-up and include the already-paid inspection cost."""
    context = continuation_evidence(world, inspection)
    result = run_policy(world, context, action, code)
    result = dict(result, inspection_cost=world.observation_cost)
    result["total_reward"] = result["reward"] - world.observation_cost
    return result
