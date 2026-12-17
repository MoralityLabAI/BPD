"""Exact observable quotients of a declared finite family of transitions.

Horizon H includes the empty word and every action word of length at most H.
Only a partition stable under every action has stationary abstract dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
from types import MappingProxyType
from typing import Hashable, Mapping, Sequence

State = Hashable
Scalar = int | float | Fraction
Readout = tuple[Scalar, ...]


def _readout(value: Sequence[Scalar]) -> Readout:
    result = tuple(value)
    if not result:
        raise ValueError("readout must contain at least one coordinate")
    for coordinate in result:
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float, Fraction)):
            raise ValueError("readout coordinates must be int, Fraction or finite float")
        if isinstance(coordinate, float) and not isfinite(coordinate):
            raise ValueError("readout coordinates must be finite")
    return result


def _horizon(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("horizon must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class FiniteSystem:
    """Complete deterministic action tables with immutable captured readouts.

    Values retain their exact Python numeric representation. Integer and
    rational readouts never pass through a floating-point conversion.
    """

    states: tuple[State, ...]
    actions: tuple[str, ...]
    transitions: Mapping[str, Mapping[State, State]]
    readouts: Mapping[State, Readout]

    def __post_init__(self) -> None:
        states, actions = tuple(self.states), tuple(self.actions)
        try:
            state_set = set(states)
        except TypeError as exc:
            raise ValueError("states must be hashable") from exc
        if not states or len(state_set) != len(states):
            raise ValueError("states must be nonempty and unique")
        if any(not isinstance(action, str) or not action for action in actions):
            raise ValueError("action labels must be nonempty strings")
        if len(set(actions)) != len(actions):
            raise ValueError("action labels must be unique")
        if set(self.transitions) != set(actions):
            raise ValueError("transition tables must exactly cover the action labels")
        tables = {}
        for action in actions:
            table = dict(self.transitions[action])
            if set(table) != state_set or any(target not in state_set for target in table.values()):
                raise ValueError("each action must map every declared state into the state set")
            tables[action] = MappingProxyType(table)
        if set(self.readouts) != state_set:
            raise ValueError("readouts must exactly cover the state set")
        outputs = {state: _readout(self.readouts[state]) for state in states}
        if len({len(value) for value in outputs.values()}) != 1:
            raise ValueError("readouts must have a common dimension")
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "transitions", MappingProxyType(tables))
        object.__setattr__(self, "readouts", MappingProxyType(outputs))

    def step(self, state: State, action: str) -> State:
        if state not in self.readouts:
            raise ValueError("unknown state")
        if action not in self.transitions:
            raise ValueError("unknown action")
        return self.transitions[action][state]

    def rollout(self, state: State, word: Sequence[str] = ()) -> State:
        if state not in self.readouts:
            raise ValueError("unknown state")
        for action in word:
            state = self.step(state, action)
        return state

    def observe(self, state: State, word: Sequence[str] = ()) -> Readout:
        return self.readouts[self.rollout(state, word)]


@dataclass(frozen=True)
class Partition:
    """An exact equivalence relation with deterministic first-seen block IDs."""

    blocks: tuple[tuple[State, ...], ...]
    class_of: Mapping[State, int] = field(init=False)

    def __post_init__(self) -> None:
        blocks = tuple(tuple(block) for block in self.blocks)
        if not blocks or any(not block for block in blocks):
            raise ValueError("partition blocks must be nonempty")
        try:
            index = {state: block_id for block_id, block in enumerate(blocks) for state in block}
        except TypeError as exc:
            raise ValueError("partition states must be hashable") from exc
        if len(index) != sum(map(len, blocks)):
            raise ValueError("partition repeats a state")
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "class_of", MappingProxyType(index))

    def equivalent(self, first: State, second: State) -> bool:
        return self.class_of[first] == self.class_of[second]


def _from_signatures(system: FiniteSystem, signatures: Mapping[State, Hashable]) -> Partition:
    buckets: dict[Hashable, list[State]] = {}
    for state in system.states:
        buckets.setdefault(signatures[state], []).append(state)
    return Partition(tuple(tuple(block) for block in buckets.values()))


def _initial(system: FiniteSystem) -> Partition:
    return _from_signatures(system, system.readouts)


def _refine(system: FiniteSystem, previous: Partition) -> Partition:
    return _from_signatures(system, {
        state: (system.readouts[state], tuple(
            previous.class_of[system.transitions[action][state]] for action in system.actions
        )) for state in system.states
    })


def _induced(system: FiniteSystem, source: Partition, target: Partition) -> Mapping[str, tuple[int, ...]]:
    tables = {}
    for action in system.actions:
        rows = []
        for block in source.blocks:
            destinations = {target.class_of[system.transitions[action][state]] for state in block}
            if len(destinations) != 1:
                raise ValueError("partition has no well-defined transition at this horizon")
            rows.append(destinations.pop())
        tables[action] = tuple(rows)
    return MappingProxyType(tables)


@dataclass(frozen=True)
class HorizonQuotients:
    system: FiniteSystem
    partitions: tuple[Partition, ...]

    def __post_init__(self) -> None:
        partitions = tuple(self.partitions)
        if not partitions:
            raise ValueError("a quotient chain must include horizon zero")
        expected = _initial(self.system)
        for partition in partitions:
            if partition != expected:
                raise ValueError("quotient chain must contain exact canonical horizon partitions")
            expected = _refine(self.system, partition)
        object.__setattr__(self, "partitions", partitions)

    def transition(self, horizon: int, block: int, action: str) -> int:
        """Map a q_H block to a q_(H-1) block using the declared action."""
        _horizon(horizon)
        if horizon == 0 or horizon >= len(self.partitions):
            raise ValueError("transition requires a built horizon greater than zero")
        _check_block(self.partitions[horizon], block)
        if action not in self.system.actions:
            raise ValueError("unknown action")
        return _induced(self.system, self.partitions[horizon], self.partitions[horizon - 1])[action][block]

    def predict(self, state: State, word: Sequence[str], *, horizon: int | None = None) -> Readout:
        """Predict through shrinking horizon spaces, including the empty word."""
        word = tuple(word)
        horizon = len(self.partitions) - 1 if horizon is None else _horizon(horizon)
        if horizon >= len(self.partitions) or len(word) > horizon:
            raise ValueError("word exceeds the available quotient horizon")
        if state not in self.system.readouts:
            raise ValueError("unknown state")
        block = self.partitions[horizon].class_of[state]
        for action in word:
            block = self.transition(horizon, block, action)
            horizon -= 1
        return self.system.readouts[self.partitions[horizon].blocks[block][0]]


def horizon_quotients(system: FiniteSystem, horizon: int) -> HorizonQuotients:
    partitions = [_initial(system)]
    for _ in range(_horizon(horizon)):
        partitions.append(_refine(system, partitions[-1]))
    return HorizonQuotients(system, tuple(partitions))


def _check_block(partition: Partition, block: int) -> None:
    if isinstance(block, bool) or not isinstance(block, int) or not 0 <= block < len(partition.blocks):
        raise ValueError("unknown quotient block")


@dataclass(frozen=True)
class StableQuotient:
    """A validated stationary quotient; every action preserves equivalence."""

    system: FiniteSystem
    partition: Partition
    transitions: Mapping[str, tuple[int, ...]] = field(init=False)
    readouts: tuple[Readout, ...] = field(init=False)

    def __post_init__(self) -> None:
        if set(self.partition.class_of) != set(self.system.states):
            raise ValueError("partition must cover the system's complete state set")
        for block in self.partition.blocks:
            if len({self.system.readouts[state] for state in block}) != 1:
                raise ValueError("quotient must preserve the current readout")
        object.__setattr__(self, "transitions", _induced(self.system, self.partition, self.partition))
        object.__setattr__(self, "readouts", tuple(self.system.readouts[block[0]] for block in self.partition.blocks))

    def transition(self, block: int, action: str) -> int:
        _check_block(self.partition, block)
        if action not in self.transitions:
            raise ValueError("unknown action")
        return self.transitions[action][block]

    def predict(self, state: State, word: Sequence[str] = ()) -> Readout:
        if state not in self.partition.class_of:
            raise ValueError("unknown state")
        block = self.partition.class_of[state]
        for action in word:
            block = self.transition(block, action)
        return self.readouts[block]


def stable_quotient(system: FiniteSystem) -> StableQuotient:
    """Find the coarsest readout-preserving partition closed under all actions."""
    partition = _initial(system)
    while True:
        refined = _refine(system, partition)
        if refined.blocks == partition.blocks:
            return StableQuotient(system, partition)
        partition = refined


def order_effect(system: FiniteSystem, state: State, first: str, second: str) -> Readout:
    """Return R(F_second(F_first(s))) minus R(F_first(F_second(s)))."""
    forward = system.observe(state, (first, second))
    reverse = system.observe(state, (second, first))
    return tuple(a - b for a, b in zip(forward, reverse))
