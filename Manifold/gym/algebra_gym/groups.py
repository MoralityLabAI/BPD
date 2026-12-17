"""Finite groups with exact integer oracles and supplied faithful coordinates.

The coordinates and ``compose_coords`` are mathematical side information.
Learners consuming them belong to the supplied-coordinate track.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class FiniteGroup:
    family: str
    parameter: int
    name: str
    order: int
    dim: int
    coords: np.ndarray
    table: np.ndarray
    identity: int
    inverse: np.ndarray

    def _element(self, value: int) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("Group elements must be integers.")
        value = int(value)
        if not 0 <= value < self.order:
            raise ValueError(f"Element {value} lies outside {self.name}.")
        return value

    def multiply(self, a: int, b: int) -> int:
        """Return the ordered product a * b using exact integer arithmetic."""
        return int(self.table[self._element(a), self._element(b)])

    def fold(self, sequence: Iterable[int], initial: int | None = None) -> int:
        state = self.identity if initial is None else self._element(initial)
        for value in sequence:
            state = self.multiply(state, value)
        return state

    def compose_coords(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Supplied algebraic oracle, supporting broadcast batch dimensions."""
        u, v = np.asarray(u), np.asarray(v)
        if u.ndim == 0 or v.ndim == 0 or u.shape[-1] != self.dim or v.shape[-1] != self.dim:
            raise ValueError(f"Coordinates must end in dimension {self.dim}.")
        if self.family == "cyclic":
            return np.stack((u[..., 0] * v[..., 0] - u[..., 1] * v[..., 1],
                             u[..., 0] * v[..., 1] + u[..., 1] * v[..., 0]), axis=-1)
        if self.family == "xor":
            return u * v
        product = u.reshape(u.shape[:-1] + (2, 2)) @ v.reshape(v.shape[:-1] + (2, 2))
        return product.reshape(product.shape[:-2] + (4,))

    def decode(self, coordinates: np.ndarray) -> np.ndarray:
        """Nearest supplied coordinate, with the lowest-ID deterministic tie rule."""
        x = np.asarray(coordinates)
        if x.ndim == 0 or x.shape[-1] != self.dim or not np.isfinite(x).all():
            raise ValueError("Invalid coordinates for decoding.")
        return np.square(x[..., None, :] - self.coords).sum(axis=-1).argmin(axis=-1)


def make_group(family: str, parameter: int) -> FiniteGroup:
    """Construct C_parameter, XOR on parameter bits, or D_parameter.

    Dihedral IDs are r + parameter*s, representing R(2*pi*r/parameter) S**s.
    Products follow (r,s)*(t,u) = (r + (-1)**s*t, s xor u).
    """
    if isinstance(parameter, bool) or not isinstance(parameter, (int, np.integer)):
        raise ValueError("parameter must be an integer")
    parameter = int(parameter)
    if family == "cyclic":
        if not 2 <= parameter <= 4096:
            raise ValueError("Cyclic order must lie between 2 and 4096.")
        order = parameter
        ids = np.arange(order, dtype=np.int64)
        angle = ids * (2.0 * np.pi / order)
        coords = np.stack((np.cos(angle), np.sin(angle)), axis=1)
        table = (ids[:, None] + ids[None, :]) % order
        inverse = (-ids) % order
        name = f"C{parameter}"
    elif family == "xor":
        if not 1 <= parameter <= 10:
            raise ValueError("XOR width must lie between 1 and 10 bits.")
        order = 2 ** parameter
        ids = np.arange(order, dtype=np.int64)
        coords = (1 - 2 * ((ids[:, None] >> np.arange(parameter)) & 1)).astype(np.float64)
        table = ids[:, None] ^ ids[None, :]
        inverse = ids.copy()
        name = f"XOR{parameter}"
    elif family == "dihedral":
        if not 3 <= parameter <= 2048:
            raise ValueError("Dihedral rotation order must lie between 3 and 2048.")
        order = 2 * parameter
        ids = np.arange(order, dtype=np.int64)
        r, s = ids % parameter, ids // parameter
        angle = r * (2.0 * np.pi / parameter)
        c, t, sign = np.cos(angle), np.sin(angle), 1 - 2 * s
        coords = np.stack((c, -t * sign, t, c * sign), axis=1)
        out_r = (r[:, None] + sign[:, None] * r[None, :]) % parameter
        out_s = s[:, None] ^ s[None, :]
        table = out_r + parameter * out_s
        inverse = ((-sign * r) % parameter) + parameter * s
        name = f"D{parameter}"
    else:
        raise ValueError(f"Unknown group family: {family}")
    coords = np.asarray(coords, dtype=np.float64)
    table = np.asarray(table, dtype=np.int64)
    inverse = np.asarray(inverse, dtype=np.int64)
    for array in (coords, table, inverse):
        array.flags.writeable = False
    return FiniteGroup(family, parameter, name, order, coords.shape[1], coords, table, 0, inverse)
