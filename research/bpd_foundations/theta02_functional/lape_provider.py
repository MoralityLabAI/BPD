"""Offline LAPE conditioning provider for Theta-200M (published store + PR #326 Qwen3-0.6B ridge bridge)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .hardware import (
    DEFAULT_LAPE_BRIDGE,
    DEFAULT_QWEN_CHECKPOINT,
    DEFAULT_THETA_CHECKPOINT,
    sha256_file,
)

LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)


def layer_string(key: str, shape: tuple[int, ...]) -> str:
    return f"name: {key}, shape: {tuple(shape)}"


def _unit_np(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class OfflineLAPEProvider:
    """Resolves 512-D LAPE embeddings offline via Theta's published store or translated Qwen3-0.6B."""

    def __init__(
        self,
        theta_dir: Path = DEFAULT_THETA_CHECKPOINT,
        qwen_dir: Path = DEFAULT_QWEN_CHECKPOINT,
        bridge_path: Path = DEFAULT_LAPE_BRIDGE,
        cache_dir: Path | None = None,
    ) -> None:
        self.theta_dir = Path(theta_dir)
        self.qwen_dir = Path(qwen_dir)
        self.bridge_path = Path(bridge_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._store_index: dict[str, int] | None = None
        self._store_embeddings: torch.Tensor | None = None
        self._qwen_model = None
        self._qwen_tokenizer = None
        self._bridge: dict[str, np.ndarray] | None = None
        self._mem_cache: dict[str, torch.Tensor] = {}

    def _load_published_store(self) -> None:
        if self._store_index is not None:
            return
        from safetensors.torch import load_file

        prep = self.theta_dir / "preprocessing"
        rows = json.loads((prep / "lape_index.json").read_text(encoding="utf-8"))
        self._store_index = {text: idx for idx, text in enumerate(rows)}
        self._store_embeddings = load_file(str(prep / "lape.safetensors"))["embeddings"]

    def _load_qwen_and_bridge(self) -> None:
        if self._qwen_model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._qwen_tokenizer = AutoTokenizer.from_pretrained(
            str(self.qwen_dir),
            local_files_only=True,
            trust_remote_code=False,
            padding_side="left",
        )
        self._qwen_model = (
            AutoModel.from_pretrained(
                str(self.qwen_dir),
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .eval()
            .requires_grad_(False)
        )
        with np.load(self.bridge_path, allow_pickle=False) as b:
            self._bridge = {
                "coef": b["coef"].astype(np.float32),
                "bias": b["bias"].astype(np.float32),
                "mean": b["mean"].astype(np.float32),
            }

    def unload_qwen(self) -> None:
        self._qwen_model = None
        self._qwen_tokenizer = None

    def _encode_qwen_translated(self, strings: list[str], use_bridge: bool = True) -> dict[str, torch.Tensor]:
        self._load_qwen_and_bridge()
        assert self._qwen_tokenizer is not None and self._qwen_model is not None and self._bridge is not None
        prompts = [LAYER_PROMPT + s for s in strings]
        toks = self._qwen_tokenizer(prompts, padding=True, return_tensors="pt", truncation=False)
        with torch.inference_mode():
            hidden = self._qwen_model(**toks, use_cache=False).last_hidden_state[:, -1].float()
            prefix = F.normalize(hidden[:, :512].cpu(), dim=1).numpy()
        if use_bridge:
            translated = _unit_np(prefix @ self._bridge["coef"] + self._bridge["bias"]).astype(np.float32)
            out_arr = translated
        else:
            out_arr = prefix.astype(np.float32)
        return {s: torch.from_numpy(out_arr[i].copy()) for i, s in enumerate(strings)}

    def resolve_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        mode: str = "auto",
        seed: int = 0,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Resolve LAPE dict for all floating non-empty tensors in `state_dict`.

        Modes:
          - `auto`: exact published store lookup when present, else translated Qwen3-0.6B ridge bridge.
          - `translated`: always use translated Qwen3-0.6B ridge bridge.
          - `raw_qwen06`: raw unbridged Qwen3-0.6B prefix (diagnostic control).
          - `wrong_metadata`: deterministic unrelated layer strings from published store (negative control).
          - `shuffled_key`: deterministic cyclic/seeded permutation of resolved LAPE vectors across keys.
        """
        self._load_published_store()
        assert self._store_index is not None and self._store_embeddings is not None

        items = [
            (k, tuple(v.shape), layer_string(k, tuple(v.shape)))
            for k, v in state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        cache_key = hashlib.sha256(
            json.dumps({"mode": mode, "seed": seed, "items": items}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        cache_file = (self.cache_dir / f"lape_{mode}_{cache_key}.pt") if self.cache_dir else None
        if cache_file is not None and cache_file.is_file():
            payload = torch.load(cache_file, map_location="cpu", weights_only=False)
            return payload["lape"], payload["audit"]

        resolved: dict[str, torch.Tensor] = {}
        published_hits: list[str] = []
        translated_hits: list[str] = []

        if mode == "wrong_metadata":
            rng = np.random.default_rng(seed + 7701)
            n_store = self._store_embeddings.shape[0]
            picks = rng.integers(0, n_store, size=len(items))
            for (k, _, _), idx in zip(items, picks):
                vec = self._store_embeddings[int(idx)].float().clone()
                resolved[k] = vec / vec.norm().clamp_min(1e-12)
            audit = {
                "mode": mode,
                "n_keys": len(items),
                "published_exact_hits": 0,
                "translated_hits": 0,
                "wrong_store_indices": [int(x) for x in picks],
            }
        else:
            missing_strings: list[tuple[str, str]] = []
            for k, _, ls in items:
                if mode in ("auto", "shuffled_key") and ls in self._store_index:
                    vec = self._store_embeddings[self._store_index[ls]].float().clone()
                    resolved[k] = vec / vec.norm().clamp_min(1e-12)
                    published_hits.append(k)
                elif (mode, ls) in self._mem_cache:
                    resolved[k] = self._mem_cache[(mode, ls)].clone()
                    translated_hits.append(k)
                else:
                    missing_strings.append((k, ls))

            if missing_strings:
                unique_ls = sorted({ls for _, ls in missing_strings})
                use_bridge = mode != "raw_qwen06"
                vecs = self._encode_qwen_translated(unique_ls, use_bridge=use_bridge)
                for ls, vec in vecs.items():
                    self._mem_cache[(mode, ls)] = vec.clone()
                for k, ls in missing_strings:
                    resolved[k] = vecs[ls].clone()
                    translated_hits.append(k)

            if mode == "shuffled_key" and len(items) > 1:
                keys = [k for k, _, _ in items]
                rng = np.random.default_rng(seed + 9901)
                perm = np.arange(len(keys))
                # Guarantee derangement so no key keeps its own LAPE
                for _ in range(32):
                    cand = rng.permutation(len(keys))
                    if not np.any(cand == perm):
                        perm = cand
                        break
                else:
                    perm = np.roll(perm, 1)
                orig = dict(resolved)
                for idx, k in enumerate(keys):
                    resolved[k] = orig[keys[int(perm[idx])]].clone()

            audit = {
                "mode": mode,
                "n_keys": len(items),
                "published_exact_hits": len(published_hits),
                "translated_hits": len(translated_hits),
                "bridge_sha256": sha256_file(self.bridge_path) if self.bridge_path.is_file() else None,
            }

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"lape": resolved, "audit": audit}, cache_file)
        return resolved, audit
