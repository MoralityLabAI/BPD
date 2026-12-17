"""Strict local Aleph direct-A checkpoint contract. No network or torch import."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

WIDTH, VOCAB, HEADS, KV_HEADS = 2048, 49152, 16, 4
VISITS = (0, *range(1, 11), *range(1, 11), 11, 12, 13)
PARAMETERS = 999_352_320
SOURCE = "7017ba397f8f4ab04581fb4023a23094f35fcb09"
KNOWN_100M_SHA = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def geometry(width=WIDTH, vocab=VOCAB, heads=HEADS, kv=KV_HEADS,
             core_ff=8960, shell_ff=8192, blocks=14, core_start=1, core_end=11):
    if width % heads or heads % kv:
        raise ValueError("invalid GQA geometry")
    result = {"embed.weight": (vocab, width), "norm.weight": (width,)}
    for b in range(blocks):
        ff = core_ff if core_start <= b < core_end else shell_ff
        for name, shape in {
            "n1": (width,), "n2": (width,), "q": (width, width),
            "kp": (kv * (width // heads), width), "v": (kv * (width // heads), width),
            "o": (width, width), "up": (ff, width), "gate": (ff, width),
            "down": (width, ff),
        }.items():
            result[f"blocks.{b}.{name}.weight"] = shape
    return result


PROJECTION_KEYS = {
    "q_o": ("blocks.1.q.weight", "blocks.1.o.weight"),
    "k_v": ("blocks.1.kp.weight", "blocks.1.v.weight"),
    "core_gate_up": ("blocks.1.gate.weight", "blocks.1.up.weight"),
    "core_down": ("blocks.1.down.weight",),
    "shell_gate_up": ("blocks.0.gate.weight", "blocks.0.up.weight"),
    "shell_down": ("blocks.0.down.weight",),
    "lm_head": ("embed.weight",),
}


def verified_path(path, expected):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
        raise ValueError("explicit trusted SHA-256 required")
    path = Path(path).resolve(strict=True)
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ) or h.hexdigest() != expected.lower():
        raise ValueError("checkpoint changed or SHA-256 mismatch")
    return path


def validate(reader, shapes=None):
    shapes = geometry() if shapes is None else shapes
    if set(reader.keys()) != set(shapes):
        raise ValueError("checkpoint key set differs from registered native export")
    for key, expected in shapes.items():
        s = reader.get_slice(key)
        if tuple(s.get_shape()) != expected or s.get_dtype() != "F32":
            raise ValueError(f"checkpoint geometry/dtype mismatch: {key}")


def open_checkpoint(path, sha, framework="np"):
    from safetensors import safe_open
    return safe_open(str(verified_path(path, sha)), framework=framework, device="cpu")


def pack_projection(reader, key, seed, chunk=128):
    import numpy as np
    from .q4_projection import pack, GROUP
    sl = reader.get_slice(key)
    m, k = sl.get_shape()
    if k % GROUP:
        raise ValueError("projection input width must be group aligned")
    codes = np.empty((m, k // 2), dtype=np.uint8)
    scales = np.empty((m, k // GROUP), dtype=np.float16)
    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        codes[start:end], scales[start:end] = pack(sl[start:end])
    x = np.random.default_rng(seed).standard_normal(k, dtype=np.float32)
    return codes, scales, x
