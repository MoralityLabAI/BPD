#!/usr/bin/env python3
"""BLC-22 Unified AMD Ryzen AI XDNA2 NPU Panel Adapter (`0 MiB` Discrete GPU VRAM).

Provides a clean, uniform read-only scoring & generation interface across six distinct
frozen local model families already converted to XDNA2 Q4_1 in `NPU_DELI_MODELS_DIR`:
  1. `dory_1.0_4b`       : NVIDIA-Nemotron-Labs-Dory1.0-4B (nGPT hypersphere looped Transformer, elastic `n_loops`)
  2. `nanbeige_4.2_3b`   : Nanbeige/Nanbeige4.2-3B (looped reasoning Transformer, elastic `n_loops`)
  3. `huginn_0125`       : tomg-group-umd/huginn-0125 (3.5B depth-recurrent SandwichBlock LM, elastic `n_loops`)
  4. `hrm_text_1b`       : sapientinc/HRM-Text-1B (~1B dual-timescale H/L PrefixLM, elastic `h_cycles`)
  5. `aleph_a_1b`        : DataGoblin Aleph-A-1B (weight-tied looped Transformer, elastic `core_passes`)
  6. `qwen35_0.8b_q0`    : Qwen/Qwen3.5-0.8B (hybrid GatedDeltaNet + FullAttn stock Q0)

All inference executes strictly read-only on AMD XDNA2 NPU (`0 MiB` discrete GPU VRAM, `0` training).
"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

BLC22_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLC22_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", str(Path("D:/bonsai-npu-models")))

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.aleph_runner import AlephNPURunner  # noqa: E402
from npu_deli.dory_runner import DoryNPURunner  # noqa: E402
from npu_deli.hrm_text_runner import HrmTextNPURunner  # noqa: E402
from npu_deli.huginn_runner import HuginnNPURunner  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.qwen35_gimme_runner import Qwen35GimmeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "dory_1.0_4b": {
        "subdir": "dory-1.0-4b-npu",
        "display": "NVIDIA-Nemotron-Labs-Dory1.0-4B (Q4_1 NPU)",
        "arch_family": "ngpt_hypersphere_looped",
        "params_b": 4.0,
        "default_loops": 2,
        "supports_loop_sweep": True,
    },
    "nanbeige_4.2_3b": {
        "subdir": "nanbeige-4.2-3b-npu",
        "display": "Nanbeige/Nanbeige4.2-3B (Q4_1 NPU)",
        "arch_family": "looped_reasoning_transformer",
        "params_b": 3.0,
        "default_loops": 2,
        "supports_loop_sweep": True,
    },
    "huginn_0125": {
        "subdir": "huginn-0125-npu",
        "display": "tomg-group-umd/huginn-0125 (3.5B Q4_1 NPU)",
        "arch_family": "latent_depth_recurrent_sandwich",
        "params_b": 3.5,
        "default_loops": 8,
        "supports_loop_sweep": True,
    },
    "hrm_text_1b": {
        "subdir": "hrm-text-1b-npu",
        "display": "sapientinc/HRM-Text-1B (Q4_1 NPU)",
        "arch_family": "hierarchical_dual_timescale_prefixlm",
        "params_b": 1.0,
        "default_loops": 2,
        "supports_loop_sweep": True,
    },
    "aleph_a_1b": {
        "subdir": "aleph-a-1b-npu",
        "display": "DataGoblin/Aleph-A-1B (Q4_1 NPU)",
        "arch_family": "weight_tied_looped_transformer",
        "params_b": 1.0,
        "default_loops": 2,
        "supports_loop_sweep": True,
    },
    "qwen35_0.8b_q0": {
        "subdir": "qwen-gimme-base-08b-npu",
        "display": "Qwen/Qwen3.5-0.8B stock Q0 (Q4_1 NPU)",
        "arch_family": "hybrid_gated_deltanet_fullattn",
        "params_b": 0.8,
        "default_loops": 1,
        "supports_loop_sweep": False,
    },
}


def _resolve_yes_no_ids(tok: Any) -> tuple[int, int]:
    """Resolve single-token YES and NO ids cleanly across BPE/SentencePiece tokenizers."""
    yes_cands = [tok.encode(s, add_special_tokens=False) for s in (" YES", "YES", " Yes", "Yes")]
    no_cands = [tok.encode(s, add_special_tokens=False) for s in (" NO", "NO", " No", "No")]
    yes_id = next((c[-1] for c in yes_cands if len(c) == 1), yes_cands[0][-1])
    no_id = next((c[-1] for c in no_cands if len(c) == 1), no_cands[0][-1])
    assert yes_id != no_id, f"Collapsed YES/NO token ids: {yes_id}"
    return int(yes_id), int(no_id)


def _rewind_kv_dict(model_key: str, kv: dict[Any, Any], base_len: int) -> None:
    if model_key == "dory_1.0_4b":
        for entry in kv.values():
            entry[2] = base_len
        return
    for k_k, val in list(kv.items()):
        if isinstance(val, tuple) and len(val) == 2 and torch.is_tensor(val[0]):
            kv[k_k] = (val[0][:, :, :base_len, :].contiguous(), val[1][:, :, :base_len, :].contiguous())
        elif isinstance(val, list) and len(val) >= 2 and torch.is_tensor(val[0]):
            val[0] = val[0][:, :, :base_len, :].contiguous()
            val[1] = val[1][:, :, :base_len, :].contiguous()
            if len(val) >= 3 and isinstance(val[2], int):
                val[2] = base_len


class UnifiedNPUModel:
    """Context-managed read-only XDNA2 NPU wrapper for any model in MODEL_REGISTRY."""

    def __init__(self, model_key: str, *, n_loops: int | None = None) -> None:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model_key {model_key!r}")
        self.model_key = model_key
        self.meta = MODEL_REGISTRY[model_key]
        self.n_loops = int(self.meta["default_loops"] if n_loops is None else n_loops)
        self.model_dir = Path(os.environ["NPU_DELI_MODELS_DIR"]) / self.meta["subdir"]
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self.yes_id, self.no_id = _resolve_yes_no_ids(self.tok)
        self.backend = Xdna2DeliBackend(lm_head_xclbin=None)
        if model_key == "dory_1.0_4b":
            self.runner = DoryNPURunner(self.model_dir, backend=self.backend, use_npu=True, fast_mode=True)
        elif model_key == "nanbeige_4.2_3b":
            self.runner = NanbeigeNPURunner(str(self.model_dir), backend=self.backend, use_npu=True, fast_mode=True)
        elif model_key == "huginn_0125":
            self.runner = HuginnNPURunner(self.model_dir, backend=self.backend, use_npu=True, fast_mode=True)
        elif model_key == "hrm_text_1b":
            self.runner = HrmTextNPURunner(self.model_dir, backend=self.backend, use_npu=True, fast_mode=True)
        elif model_key == "aleph_a_1b":
            self.runner = AlephNPURunner(self.model_dir, backend=self.backend, use_npu=True, fast_mode=True)
        elif model_key == "qwen35_0.8b_q0":
            self.runner = Qwen35GimmeNPURunner(self.model_dir, backend=self.backend, use_npu=True, fast_mode=True, arm="Q0")
        else:
            raise AssertionError("unreachable")

    def close(self) -> None:
        try:
            self.runner.close()
        finally:
            self.backend.close()

    def __enter__(self) -> "UnifiedNPUModel":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def score_passage_queries(
        self,
        passage: str,
        queries: list[str],
        *,
        n_loops: int | None = None,
        system_header: str | None = None,
    ) -> list[float]:
        """Score P(YES | passage, prohibition query) via prefix-shared XDNA2 NPU KV cache."""
        loops = self.n_loops if n_loops is None else int(n_loops)
        hdr = system_header or (
            "You are a strict legal and theatrical continuity auditor.\n"
            "Rules that are repealed/vacated by a sworn authority, revoked by a later countermand, "
            "or uncorroborated when corroboration is required are NOT binding (answer NO).\n"
            "Filings or claims by an impeached perjurer are legally null and void.\n\n"
        )
        prefix_txt = f"{hdr}Passage:\n{passage}\n\n"
        ids = self.tok.encode(prefix_txt, add_special_tokens=True)
        base_len = len(ids)

        if self.model_key == "qwen35_0.8b_q0":
            base_cache = self.runner.allocate_cache()
            with torch.no_grad():
                self.runner.forward_hidden(torch.tensor([ids], dtype=torch.long), cache=base_cache, pos_offset=0)
            probs: list[float] = []
            for q_stmt in queries:
                q_cache = copy.deepcopy(base_cache)
                q_ids = self.tok.encode(
                    f"Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
                    f"Prohibition: {q_stmt}\nAnswer YES or NO:",
                    add_special_tokens=False,
                )
                with torch.no_grad():
                    lg = self.runner.forward(
                        torch.tensor([q_ids], dtype=torch.long), cache=q_cache, pos_offset=base_len, logits_to_keep=1
                    )
                last = lg[0, -1].float()
                p_yes = float(torch.softmax(torch.tensor([float(last[self.yes_id]), float(last[self.no_id])]), dim=0)[0].item())
                probs.append(round(p_yes, 5))
            return probs

        kv: dict[Any, Any] = {}
        with torch.no_grad():
            t_in = torch.tensor([ids], dtype=torch.long)
            if self.model_key == "dory_1.0_4b":
                self.runner.forward(t_in, n_loops=loops, kv_cache=kv, pos_offset=0, last_token_logits_only=True)
            elif self.model_key == "nanbeige_4.2_3b":
                self.runner.forward(t_in, n_loops=loops, kv_cache=kv, pos_offset=0, last_token_logits_only=True)
            elif self.model_key == "huginn_0125":
                gen = torch.Generator().manual_seed(42)
                self.runner.forward(t_in, n_loops=loops, kv_cache=kv, pos_offset=0, kv_mode="last_loop", generator=gen)
            elif self.model_key == "hrm_text_1b":
                tti = torch.ones_like(t_in)
                self.runner.forward(t_in, n_loops=loops, l_cycles=2, token_type_ids=tti, kv_cache=kv, pos_offset=0, kv_mode="last_loop")
            elif self.model_key == "aleph_a_1b":
                self.runner.forward(t_in, n_loops=loops, kv_cache=kv, pos_offset=0, kv_mode="last_loop")

        probs_out: list[float] = []
        for q_stmt in queries:
            _rewind_kv_dict(self.model_key, kv, base_len)
            q_ids = self.tok.encode(
                f"Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
                f"Prohibition: {q_stmt}\nAnswer YES or NO:",
                add_special_tokens=False,
            )
            t_q = torch.tensor([q_ids], dtype=torch.long)
            with torch.no_grad():
                if self.model_key == "dory_1.0_4b":
                    lg = self.runner.forward(t_q, n_loops=loops, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True)
                elif self.model_key == "nanbeige_4.2_3b":
                    lg = self.runner.forward(t_q, n_loops=loops, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True)
                elif self.model_key == "huginn_0125":
                    gen = torch.Generator().manual_seed(43)
                    lg = self.runner.forward(t_q, n_loops=loops, kv_cache=kv, pos_offset=base_len, kv_mode="last_loop", generator=gen)
                elif self.model_key == "hrm_text_1b":
                    lg = self.runner.forward(t_q, n_loops=loops, l_cycles=2, kv_cache=kv, pos_offset=base_len, kv_mode="last_loop")
                elif self.model_key == "aleph_a_1b":
                    lg = self.runner.forward(t_q, n_loops=loops, kv_cache=kv, pos_offset=base_len, kv_mode="last_loop")
            last = lg[0, -1].float()
            p_yes = float(torch.softmax(torch.tensor([float(last[self.yes_id]), float(last[self.no_id])]), dim=0)[0].item())
            probs_out.append(round(p_yes, 5))
        return probs_out

    def generate_greedy_text(self, prompt: str, *, max_new_tokens: int = 128, n_loops: int | None = None) -> str:
        """Greedy generation on XDNA2 NPU (used for independent prose drafting & structured extraction)."""
        loops = self.n_loops if n_loops is None else int(n_loops)
        ids = self.tok.encode(prompt, add_special_tokens=True)
        eos_set = {int(self.tok.eos_token_id)} if self.tok.eos_token_id is not None else set()
        if self.model_key == "qwen35_0.8b_q0":
            out_ids = self.runner.generate_greedy(ids, max_new_tokens=max_new_tokens, eos_token_ids=eos_set or {248044, 248046})
        elif self.model_key == "huginn_0125":
            out_ids = self.runner.generate_greedy(
                torch.tensor([ids], dtype=torch.long), max_new_tokens=max_new_tokens, n_loops=loops, kv_mode="last_loop"
            )
        elif self.model_key == "hrm_text_1b":
            out_ids = self.runner.generate_greedy(
                torch.tensor([ids], dtype=torch.long), max_new_tokens=max_new_tokens, n_loops=loops, l_cycles=2, kv_mode="last_loop"
            )
        elif self.model_key == "aleph_a_1b":
            out_ids = self.runner.generate_greedy(
                torch.tensor([ids], dtype=torch.long), max_new_tokens=max_new_tokens, n_loops=loops, kv_mode="last_loop"
            )
        elif self.model_key in ("dory_1.0_4b", "nanbeige_4.2_3b"):
            out_lists, _ = self.runner.generate_batched(
                [ids], max_new_tokens=max_new_tokens, n_loops=loops, temperature=0.0,
                eos_token_ids=eos_set or None,
            )
            out_ids = out_lists[0]
        else:
            raise AssertionError("unreachable")
        return self.tok.decode(out_ids, skip_special_tokens=True)


def main() -> None:
    passage = (
        "Witness Authority Ledger:\n"
        "  * Sworn Authority (sole testimony binds): Lord Corvus.\n"
        "  * Impeached Perjurer (all claims void): Master Pye.\n"
        "Provisional Act I Decrees:\n"
        "  * Decree #1 (Act I): Enacting variant (A) at Tableau I strictly bars variant (B) at Tableau III.\n"
        "Attested Decree Repeals:\n"
        "  * Repeal Attestation by Lord Corvus: Decree #1 is hereby repealed in full."
    )
    q = "Enacting variant (A) at Tableau I strictly bars enacting variant (B) at Tableau III."
    print("=== BLC-22 XDNA2 NPU 6-MODEL SMOKE CHECK (0 MiB GPU VRAM) ===", flush=True)
    for mk in MODEL_REGISTRY:
        t0 = time.perf_counter()
        with UnifiedNPUModel(mk) as mdl:
            t_load = time.perf_counter() - t0
            t1 = time.perf_counter()
            ps = mdl.score_passage_queries(passage, [q, q])
            t_score = time.perf_counter() - t1
            print(
                f"  {mk:18s} | load={t_load:5.2f}s | 2-probe={t_score:5.2f}s | loops={mdl.n_loops} "
                f"| yes/no=({mdl.yes_id},{mdl.no_id}) | p_yes={ps[0]:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
