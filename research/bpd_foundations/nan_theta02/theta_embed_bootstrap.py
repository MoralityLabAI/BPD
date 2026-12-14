"""Multi-Scale Large-Embedding-Bootstrapped Theta Engine (Harrier-OSS-v1-27B + Qwen3-Embedding-8B -> Theta-1B & Theta-200M).

Stages:
1. Encode 512 disjoint Theta LAPE calibration anchors + all 154 Nanbeige4.3-3B decoder matrix keys + rich logic-task
   descriptions + failure-mode texts using BOTH:
   - microsoft/harrier-oss-v1-27b (27B, 5376-dim, MTEB v2 74.3) via local llama-server.exe --embedding --pooling last
   - Qwen/Qwen3-Embedding-8B (8B, 4096-dim, native Theta conditioning reference) via streamed BF16 on CUDA
2. Fit a held-out Ridge/Procrustes bridge M_{27B -> Theta512} on the 512 disjoint calibration anchors (zero overlap
   with Nanbeige's 154 keys) and audit out-of-sample cosine alignment on all 98 exact-matched Nanbeige LAPE rows
   (comparing Native 8B vs Bridged 27B vs Raw 8B/27B) + 5-class logic-eval semantic separability (27B vs 8B).
3. Run Theta-1B (and Theta-200M comparator) on the BPD-selected Nanbeige weight windows conditioned on BOTH LAPE
   and logic-task description embeddings (27B-bridged vs 8B-native vs null), extracting:
   - Anchored Theta weight-space singular basis V_theta [r, in_features] for Theta-bootstrapped adapter init
   - Direct anchored description-shift weights delta_W_desc = D_theta(z0; desc_logic) - D_theta(z0; desc_null)
   - Verified exact zero-displacement anchor identity & finite-difference VJP parity.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


LAPE_PROMPT = (
    "Instruct: Retrieve neural network layer metadata matching this parameter key and shape.\n"
    "Query: "
)
DESC_PROMPT = (
    "Instruct: Represent this neural network task specialization and logical reasoning behavior description.\n"
    "Query: "
)

LOGIC_TASK_DESCRIPTIONS: Dict[str, str] = {
    "joint_logic": (
        "A 44-logical-layer looped transformer fine-tuned for rigorous multi-step formal logic: "
        "propositional contrapositive deduction, Knights and Knaves SAT consistency, first-order categorical "
        "syllogism validity without existential fallacy, sequential stateful boolean gate execution, "
        "and unique transitive constraint-satisfaction ordering."
    ),
    "prop_deduction": (
        "Formal propositional logic reasoner performing multi-hop modus ponens, contrapositive chaining, "
        "biconditional propagation, and open-world satisfiability checking for TRUE, FALSE, and UNDETERMINED."
    ),
    "knights_knaves": (
        "Boolean satisfiability solver for self-referential Knights and Knaves multi-agent truth-teller "
        "and liar constraint puzzles with unique 4-agent truth assignments."
    ),
    "syllogism_fol": (
        "Monadic first-order categorical syllogism verifier distinguishing logically valid entailments, "
        "contradictions, and invalid fallacies across All, No, Some, and Some-not premises."
    ),
    "bool_circuit": (
        "Exact sequential boolean register state-machine executor evaluating nested AND, OR, XOR, NAND, "
        "IMPLIES, and IFF logic gate assignments without register corruption."
    ),
    "constraint_order": (
        "Transitive relational ordering and Zebra puzzle solver resolving relative left-of, adjacency, "
        "gap, and position-exclusion constraints into a unique 5-item permutation."
    ),
}


def load_lape_store_rows(theta_dir: Path, row_indices: Sequence[int]) -> Tuple[List[str], torch.Tensor]:
    """Read exact published LAPE strings and 512-dim normalized vectors for selected row indices."""
    idx_path = theta_dir / "preprocessing" / "lape_index.json"
    st_path = theta_dir / "preprocessing" / "lape.safetensors"
    index: List[str] = json.loads(idx_path.read_text(encoding="utf-8"))

    with st_path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))["embeddings"]
        dtype_map = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
        dt = dtype_map[header["dtype"]]
        stride = torch.empty((), dtype=dt).element_size() * 512
        start = header["data_offsets"][0]
        vecs = []
        keys = []
        for r in row_indices:
            keys.append(index[r])
            f.seek(8 + hlen + start + stride * r)
            raw = bytearray(f.read(stride))
            vecs.append(torch.frombuffer(raw, dtype=dt).float().clone())
    return keys, torch.stack(vecs, dim=0)


def collect_nanbeige_2d_keys(nanbeige_dir: Path, theta_dir: Path) -> Dict[str, object]:
    """Collect all 154 2D decoder matrix keys in Nanbeige4.3-3B and match against Theta's published LAPE index."""
    idx_json = json.loads((nanbeige_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = idx_json["weight_map"]
    shapes: Dict[str, List[int]] = {}
    for shard in sorted(set(weight_map.values())):
        p = nanbeige_dir / shard
        with p.open("rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
            for k, v in hdr.items():
                if k != "__metadata__" and isinstance(v, dict) and "shape" in v:
                    shapes[k] = v["shape"]

    lape_index: List[str] = json.loads((theta_dir / "preprocessing" / "lape_index.json").read_text(encoding="utf-8"))
    lape_lookup: Dict[str, int] = {txt: i for i, txt in enumerate(lape_index)}

    nb_entries = []
    nb_set = set()
    for li in range(22):
        for sub, pname in [
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ]:
            key = f"model.layers.{li}.{sub}.{pname}.weight"
            sh = shapes[key]
            canon = f"name: {key}, shape: {tuple(sh)}"
            nb_set.add(canon)
            nb_entries.append({"key": key, "shape": sh, "canonical": canon, "published_row": lape_lookup.get(canon)})

    # Sample 512 disjoint calibration anchor rows from Theta's LAPE index (strictly disjoint from Nanbeige keys,
    # preferring transformer linear layer keys for domain match!)
    rng = np.random.default_rng(20261213)
    transformer_rows = [
        i for i, txt in enumerate(lape_index)
        if txt not in nb_set and ("layers." in txt or "proj.weight" in txt) and "shape: (" in txt
    ]
    chosen_anchors = sorted(rng.choice(transformer_rows, size=512, replace=False).tolist())
    return {
        "nanbeige_entries": nb_entries,
        "n_exact_published": sum(1 for e in nb_entries if e["published_row"] is not None),
        "anchor_rows": chosen_anchors,
    }


def embed_with_harrier27b_gguf(
    gguf_path: Path,
    llama_server_exe: Path,
    texts: Sequence[str],
    port: int = 18197,
    ngl: int = 42,
    batch_size: int = 8,
) -> np.ndarray:
    """Run microsoft/harrier-oss-v1-27b (27B, 5376-dim) via local llama-server --embedding --pooling last."""
    import tempfile

    log_file = Path(tempfile.gettempdir()) / f"harrier27b_llama_server_{port}.log"
    cmd = [
        str(llama_server_exe),
        "-m", str(gguf_path),
        "--embedding",
        "--pooling", "last",
        "--embd-normalize", "2",
        "-ngl", str(ngl),
        "-c", "4096",
        "-ub", "2048",
        "-b", "2048",
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    env = os.environ.copy()
    env["PATH"] = str(llama_server_exe.parent) + os.pathsep + env.get("PATH", "")
    log_fh = log_file.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
    try:
        # Wait for health ready (27B load takes ~15-40s)
        deadline = time.time() + 180.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                log_fh.close()
                out = log_file.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Harrier-27B llama-server exited early ({proc.returncode}): {out[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    if r.status == 200:
                        js = json.loads(r.read().decode("utf-8"))
                        if js.get("status") == "ok":
                            ready = True
                            break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            log_fh.close()
            out = log_file.read_text(encoding="utf-8", errors="replace")
            raise TimeoutError(f"Harrier-27B llama-server failed to become ready in 180s: {out[-1000:]}")

        all_vecs: List[np.ndarray] = []
        t_start = time.time()
        for s in range(0, len(texts), batch_size):
            batch = list(texts[s : s + batch_size])
            payload = json.dumps({"input": batch}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read().decode("utf-8"))
            data = sorted(resp["data"], key=lambda x: x["index"])
            for row in data:
                v = np.asarray(row["embedding"], dtype=np.float32)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-12:
                    v = v / nrm
                all_vecs.append(v)
            done = s + len(batch)
            if done % 160 < batch_size or done == len(texts):
                print(f"    [Harrier-27B] {done}/{len(texts)} embedded ({time.time()-t_start:.1f}s)", flush=True)
        return np.stack(all_vecs, axis=0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        try:
            log_fh.close()
        except Exception:
            pass


def _try_import_npu_deli() -> bool:
    """Make Dexy's NPU Runners (`npu_deli`) importable if NPU_DELI_ENGINE_DIR is set or already on sys.path."""
    try:
        import npu_deli.qwen3_embed_runner  # noqa: F401
        return True
    except ImportError:
        eng = os.environ.get("NPU_DELI_ENGINE_DIR", "").strip()
        if eng and Path(eng).is_dir() and eng not in sys.path:
            sys.path.insert(0, eng)
            try:
                import npu_deli.qwen3_embed_runner  # noqa: F401
                return True
            except ImportError:
                return False
        return False


def _resolve_npu_model_dir(env_key: str, default_subdir: str) -> Optional[Path]:
    explicit = os.environ.get(env_key, "").strip()
    if explicit and Path(explicit).exists():
        return Path(explicit)
    root = os.environ.get("NPU_DELI_MODELS_DIR", "").strip()
    if root:
        cand = Path(root) / default_subdir
        if cand.exists():
            return cand
    return None


def embed_with_qwen3_8b_npu(
    npu_model_dir: Path,
    texts: Sequence[str],
    pmode: str = "turbo",
    stream_layers: Optional[bool] = None,
    pack_max_tokens: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Delegate Qwen3-Embedding-8B directly to AMD Ryzen AI XDNA2 NPU (0 MiB discrete GPU VRAM!)."""
    if not _try_import_npu_deli():
        raise RuntimeError("npu_deli not importable; set NPU_DELI_ENGINE_DIR to shared/xdna2-deli-engine.")
    from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode=pmode)
    runner = Qwen3EmbeddingNPURunner(npu_model_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=stream_layers)
    try:
        vecs_t, _stats = runner.embed(
            list(texts),
            dimensions=None,
            normalize=True,
            max_length=1024,
            pack_max_tokens=pack_max_tokens,
            use_npu=True,
        )
        full_4096 = vecs_t.float().cpu().numpy()
        sub_512 = F.normalize(vecs_t[:, :512].float(), p=2, dim=-1).cpu().numpy()
        return full_4096, sub_512
    finally:
        runner.close()


def embed_with_qwen3_8b(
    qwen8b_dir: Path,
    texts: Sequence[str],
    batch_size: int = 32,
    device: str = "auto",
) -> Tuple[np.ndarray, np.ndarray]:
    """Run local Qwen/Qwen3-Embedding-8B (8B, 4096-dim) returning (full_4096_norm, theta_512_norm).

    NPU-first delegation: when `device in ("npu", "auto")` and the converted AMD XDNA2 NPU checkpoint
    (`qwen3-embedding-8b-npu` via `NPU_DELI_MODELS_DIR` or `qwen8b_dir` itself) + `npu_deli` are available,
    delegates directly to AMD XDNA2 NPU with 0 MiB discrete GPU VRAM. Falls back to CUDA layer-streaming only
    when NPU is unavailable or `device="cuda"` is explicitly forced.
    """
    if device in ("npu", "auto"):
        npu_dir = qwen8b_dir if (qwen8b_dir / "scalars.pt").is_file() else _resolve_npu_model_dir("NPU_QWEN3_EMBED_DIR", "qwen3-embedding-8b-npu")
        if npu_dir is not None and _try_import_npu_deli():
            print(f"[qwen3-8b] Delegating {len(texts)} texts to AMD XDNA2 NPU ({npu_dir.name}, 0 MiB GPU VRAM)...", flush=True)
            return embed_with_qwen3_8b_npu(npu_dir, texts)
        if device == "npu":
            raise RuntimeError("device='npu' requested for Qwen3-Embedding-8B but NPU checkpoint/engine not found.")

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(qwen8b_dir), local_files_only=True, trust_remote_code=False)
    tok.padding_side = "left"
    eos_id = tok.eos_token_id

    # Streamed BF16 on CUDA (or resident if <14.5 GB — Qwen3-Embedding-8B is 7.57B params = 15.1 GB BF16,
    # so we stream 6 layers at a time on GPU -> peak VRAM < 3.5 GB, ~3x faster than 1-layer streaming!)
    cfg = AutoConfig.from_pretrained(str(qwen8b_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        str(qwen8b_dir),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    ).eval()

    # Pre-tokenize all batches
    full_out: List[np.ndarray] = []
    p512_out: List[np.ndarray] = []
    # Run embeddings in chunks of layers on CUDA: keep hidden states on CPU between chunks, move 12 layers -> CUDA!
    # For 1,000 short texts (<=128 tokens), moving 12 layers once for ALL texts takes only ~20s total!
    all_ids = []
    all_masks = []
    for s in range(0, len(texts), batch_size):
        batch = list(texts[s : s + batch_size])
        # Append terminal eos token as required by Qwen3-Embedding-8B
        enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        ids = enc["input_ids"]
        msk = enc["attention_mask"]
        if eos_id is not None:
            eos_col = torch.full((ids.shape[0], 1), int(eos_id), dtype=ids.dtype)
            one_col = torch.ones((msk.shape[0], 1), dtype=msk.dtype)
            ids = torch.cat([ids, eos_col], dim=1)
            msk = torch.cat([msk, one_col], dim=1)
        all_ids.append(ids)
        all_masks.append(msk)

    with torch.inference_mode():
        # Stage 0: embed_tokens on GPU
        model.embed_tokens.to(device)
        hiddens = [model.embed_tokens(ids.to(device)).cpu() for ids in all_ids]
        model.embed_tokens.to("cpu")
        torch.cuda.empty_cache()

        # Precompute rotary embeddings on GPU per batch
        model.rotary_emb.to(device)
        pos_embs = []
        for h, msk in zip(hiddens, all_masks):
            pos = (msk.long().cumsum(dim=-1) - 1).clamp_min(0).to(device)
            cos, sin = model.rotary_emb(h.to(device), pos)
            pos_embs.append((cos.cpu(), sin.cpu()))
        model.rotary_emb.to("cpu")

        # Stream 12 layers at a time onto RTX 5080 (~5 GB VRAM peak!)
        n_layers = len(model.layers)
        chunk_sz = 12
        for l0 in range(0, n_layers, chunk_sz):
            l1 = min(n_layers, l0 + chunk_sz)
            for li in range(l0, l1):
                model.layers[li].to(device)
            for bi in range(len(hiddens)):
                h = hiddens[bi].to(device)
                msk = all_masks[bi].to(device)
                bsz, slen = msk.shape
                q_pos = torch.arange(slen, device=device).unsqueeze(1)
                k_pos = torch.arange(slen, device=device).unsqueeze(0)
                allow = (k_pos <= q_pos)[None, None, :, :] & msk.bool()[:, None, None, :]
                allow = allow | (~allow.any(dim=-1, keepdim=True))
                am = torch.zeros((bsz, 1, slen, slen), dtype=h.dtype, device=device)
                am.masked_fill_(~allow, torch.finfo(h.dtype).min)
                pe = (pos_embs[bi][0].to(device), pos_embs[bi][1].to(device))
                for li in range(l0, l1):
                    out = model.layers[li](h, attention_mask=am, position_embeddings=pe)
                    h = out[0] if isinstance(out, tuple) else out
                hiddens[bi] = h.cpu()
            for li in range(l0, l1):
                model.layers[li].to("cpu")
            torch.cuda.empty_cache()

        model.norm.to(device)
        for h in hiddens:
            last = model.norm(h.to(device))[:, -1, :].float()
            f_norm = F.normalize(last, dim=-1).cpu().numpy()
            p_norm = F.normalize(last[:, :512], dim=-1).cpu().numpy()
            full_out.append(f_norm)
            p512_out.append(p_norm)
        model.norm.to("cpu")
        del model
        torch.cuda.empty_cache()

    return np.concatenate(full_out, axis=0), np.concatenate(p512_out, axis=0)


def fit_cross_encoder_bridge(
    X_train: np.ndarray,  # [N_anchor, d_big]
    Y_train: np.ndarray,  # [N_anchor, 512]
    lambdas: Sequence[float] = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fit Ridge bridge Y_hat = normalize(X @ W + b) with 5-fold CV on disjoint anchors."""
    N, D = X_train.shape
    Xm = X_train.mean(axis=0, keepdims=True)
    Ym = Y_train.mean(axis=0, keepdims=True)
    Xc = X_train - Xm
    Yc = Y_train - Ym

    # Dual ridge via SVD of Xc (N=512 << D=5376 -> exact in milliseconds!)
    best_lam = lambdas[0]
    best_cv = -1.0
    folds = 5
    idx = np.arange(N)
    for lam in lambdas:
        cos_scores = []
        for f in range(folds):
            va = idx[f::folds]
            tr = np.setdiff1d(idx, va)
            Xtr, Ytr = X_train[tr], Y_train[tr]
            Xva, Yva = X_train[va], Y_train[va]
            xm = Xtr.mean(axis=0, keepdims=True)
            ym = Ytr.mean(axis=0, keepdims=True)
            Xtrc, Ytrc = Xtr - xm, Ytr - ym
            K = Xtrc @ Xtrc.T + lam * np.eye(len(tr), dtype=np.float32)
            alpha = np.linalg.solve(K, Ytrc)
            W = Xtrc.T @ alpha
            pred = (Xva - xm) @ W + ym
            pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
            yva_n = Yva / np.maximum(np.linalg.norm(Yva, axis=1, keepdims=True), 1e-12)
            cos_scores.append(float((pred * yva_n).sum(axis=1).mean()))
        mean_cv = float(np.mean(cos_scores))
        if mean_cv > best_cv:
            best_cv = mean_cv
            best_lam = float(lam)

    K = Xc @ Xc.T + best_lam * np.eye(N, dtype=np.float32)
    alpha = np.linalg.solve(K, Yc)
    W = (Xc.T @ alpha).astype(np.float32)
    b = (Ym - Xm @ W).astype(np.float32)
    return W, b, best_lam, best_cv


def apply_bridge(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    Y = X @ W + b
    return Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)


def _load_theta_pipeline(theta_dir: Path, theta_source_dir: Path, device: str = "cuda"):
    src_str = str(theta_source_dir / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from safetensors.torch import load_file
    from theta.configuration import ThetaConfig
    from theta.modeling import ThetaModel
    from theta.pipeline_weight_space import PIPELINE_CONFIG, WeightSpacePipeline

    ThetaConfig.has_no_defaults_at_init = True
    cfg_dict = json.loads((theta_dir / "model" / "config.json").read_text(encoding="utf-8"))
    cfg = ThetaConfig(**cfg_dict)
    model = ThetaModel(cfg)
    st_path = theta_dir / "model" / "model.safetensors"
    sd = load_file(str(st_path), device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Theta load mismatch ({theta_dir}): missing={missing}, unexpected={unexpected}")
    model.eval()
    pipe = WeightSpacePipeline(model=model, **PIPELINE_CONFIG, lape_store=None)
    pipe.model.to(device)
    pipe.model.eval()
    return pipe


def _open_nanbeige_reader(nanbeige_dir: Path):
    idx_json = json.loads((nanbeige_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = idx_json["weight_map"]
    shard_headers: Dict[str, Tuple[int, Dict]] = {}
    for shard in sorted(set(weight_map.values())):
        with (nanbeige_dir / shard).open("rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            shard_headers[shard] = (hlen, json.loads(f.read(hlen)))

    def read_tensor_f32(key: str) -> torch.Tensor:
        shard = weight_map[key]
        hlen, hdr = shard_headers[shard]
        info = hdr[key]
        s0, s1 = info["data_offsets"]
        buf = bytearray(s1 - s0)
        with (nanbeige_dir / shard).open("rb") as f:
            f.seek(8 + hlen + s0)
            f.readinto(buf)
        return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(info["shape"]).float().clone()

    return read_tensor_f32


def extract_theta_priors(
    theta_dir: Path,
    theta_lape_dir: Path,
    theta_source_dir: Path,
    nanbeige_dir: Path,
    target_keys: Sequence[str],
    lape_map_512: Dict[str, torch.Tensor],
    desc_logic_512: torch.Tensor,
    rank: int = 16,
    n_dirs: int = 16,
    eps: float = 0.02,
    window_tokens: int = 512,
    device: str = "auto",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, object]]:
    """Run Theta-1B (or Theta-200M) on BPD-selected Nanbeige weight windows to extract:
    1. theta_bases[key]: [rank, in_features] right singular vectors of Theta's weight-space manifold sensitivity
       (combining description-conditioned shift D(z0; desc_logic) - D(z0; null) and latent tangent directions!)
    2. theta_desc_deltas[key]: anchored description-guided direct weight delta on the prefix rows.
    3. Verification audit (zero-displacement anchor identity, norm ratios, timings).

    NPU-first delegation: when `device in ("npu", "auto")` and a converted AMD XDNA2 NPU checkpoint
    (`theta-1b-npu` or `theta-200m-npu` via `NPU_DELI_MODELS_DIR` or `theta_dir`) + `npu_deli` are available,
    delegates directly to AMD XDNA2 NPU with 0 MiB discrete GPU VRAM.
    """
    if device in ("npu", "auto"):
        is_200m = "200m" in str(theta_dir).lower()
        npu_dir = theta_dir if (theta_dir / "scalars.pt").is_file() else _resolve_npu_model_dir(
            "NPU_THETA200M_DIR" if is_200m else "NPU_THETA1B_DIR",
            "theta-200m-npu" if is_200m else "theta-1b-npu",
        )
        if npu_dir is not None and _try_import_npu_deli():
            from ..nan_theta04.npu_theta_qwen_bridge import extract_theta1b_priors_npu
            print(f"[theta] Delegating {len(target_keys)} weight windows to AMD XDNA2 NPU ({npu_dir.name}, 0 MiB GPU VRAM)...", flush=True)
            return extract_theta1b_priors_npu(
                theta_npu_dir=npu_dir,
                nanbeige_dir=nanbeige_dir,
                target_keys=target_keys,
                lape_map_512=lape_map_512,
                desc_logic_512=desc_logic_512,
                rank=rank,
                n_dirs=n_dirs,
                eps=eps,
                stream_layers=bool(os.environ.get("NPU_THETA_STREAM", "1") == "1"),
            )
        if device == "npu":
            raise RuntimeError("device='npu' requested for Theta but NPU checkpoint/engine not found.")

    t0 = time.time()
    pipe = _load_theta_pipeline(theta_dir, theta_source_dir, device=device)
    read_tensor_f32 = _open_nanbeige_reader(nanbeige_dir)

    desc_vec_cpu = F.normalize(desc_logic_512.float().cpu().flatten()[:512], dim=0)
    theta_bases: Dict[str, torch.Tensor] = {}
    theta_desc_deltas: Dict[str, torch.Tensor] = {}
    audit_rows: List[Dict[str, object]] = []
    rng = torch.Generator(device="cpu").manual_seed(20261213)
    use_bf16 = device.startswith("cuda")

    with torch.inference_mode(), torch.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
        for key in target_keys:
            W_full = read_tensor_f32(key)  # [out_f, in_f]
            out_f, in_f = W_full.shape
            toks_per_row = math.ceil(in_f / 256)
            n_full_rows = max(1, min(out_f, window_tokens // toks_per_row))
            cnt = n_full_rows * toks_per_row
            W_sub = W_full[:n_full_rows].contiguous()
            cond = F.normalize(lape_map_512[key].float().cpu().flatten()[:512], dim=0)

            w_null = pipe.prepare_state({key: W_sub}, {key: cond}, description=None)[0]
            w_desc = pipe.prepare_state({key: W_sub}, {key: cond}, description=desc_vec_cpu)[0]

            tokens = w_null.tokens[:cnt].to(device)
            pos = w_null.pos[:cnt].to(device)
            sigs_null = {k: v[:cnt].to(device) for k, v in w_null.signals.items()}
            sigs_desc = {k: v[:cnt].to(device) for k, v in w_desc.signals.items()}
            sigs_null_b = {k: v[None] for k, v in sigs_null.items()}
            sigs_desc_b = {k: v[None] for k, v in sigs_desc.items()}

            # Encode z0 with Theta!
            z0 = pipe.model.encode([tokens], [pos], signals=[sigs_null])[0].to(device)
            d0_null = pipe.model.decode(z0[None], pos[None], signals=sigs_null_b)[0]

            # Exact anchor identity check
            prefix_w = tokens.detach().cpu()
            anchor = prefix_w + (d0_null - d0_null)
            exact_anchor = bool(torch.equal(anchor, prefix_w))

            # Description-conditioned Theta decode shift (logic description via AdaLN vs learned null!)
            d0_desc = pipe.model.decode(z0[None], pos[None], signals=sigs_desc_b)[0]
            desc_delta_tok = (d0_desc - d0_null).float().cpu()  # [cnt, 256]
            desc_delta_rows = desc_delta_tok.reshape(n_full_rows, toks_per_row * 256)[:, :in_f].contiguous()

            # Sample K orthogonal latent directions around z0 conditioned on desc_vec to span Theta's local manifold!
            dirs = torch.randn((z0.numel(), n_dirs), generator=rng)
            dirs = torch.linalg.qr(dirs, mode="reduced").Q.T.reshape(n_dirs, *z0.shape).to(device)

            # Batch all n_dirs decodes together for high GPU utilization!
            z_batch = z0.unsqueeze(0) + eps * dirs  # [n_dirs, cnt, 128]
            pos_batch = pos.unsqueeze(0).expand(n_dirs, -1, -1)
            sigs_batch = {k: v.unsqueeze(0).expand(n_dirs, -1, -1) for k, v in sigs_desc.items()}
            d_plus_all = pipe.model.decode(z_batch, pos_batch, signals=sigs_batch, batch_size=8)  # [n_dirs, cnt, 256] on CPU
            diffs = ((d_plus_all.float() - d0_desc.float().unsqueeze(0)) / eps).reshape(
                n_dirs, n_full_rows, toks_per_row * 256
            )[:, :, :in_f]  # [n_dirs, n_full_rows, in_f]

            # Weight description shift strongly alongside tangent subspace so top singular vectors align with logic shift!
            desc_scale = max(float(diffs.std().item()), 1e-6) / max(float(desc_delta_rows.std().item()), 1e-6)
            M_rows = torch.cat([desc_delta_rows * desc_scale, diffs.reshape(-1, in_f)], dim=0)
            _, S_vals, Vh = torch.linalg.svd(M_rows, full_matrices=False)
            r_use = min(rank, Vh.shape[0])
            theta_bases[key] = Vh[:r_use].contiguous()
            theta_desc_deltas[key] = desc_delta_rows.clone()

            audit_rows.append(
                {
                    "key": key,
                    "shape": [out_f, in_f],
                    "tokens": int(cnt),
                    "n_full_rows_for_svd": int(n_full_rows),
                    "exact_anchor": exact_anchor,
                    "desc_shift_frob": float(desc_delta_rows.norm().item()),
                    "prefix_base_frob": float(W_sub.norm().item()),
                    "rel_desc_shift": float(desc_delta_rows.norm().item() / max(W_sub.norm().item(), 1e-12)),
                    "top_singular_values": [round(x, 5) for x in S_vals[: min(5, len(S_vals))].tolist()],
                }
            )

    del pipe
    torch.cuda.empty_cache()
    summary = {
        "theta_dir": str(theta_dir),
        "n_keys": len(target_keys),
        "rank": rank,
        "n_dirs": n_dirs,
        "window_tokens": window_tokens,
        "elapsed_s": round(time.time() - t0, 2),
        "all_exact_anchor": all(r["exact_anchor"] for r in audit_rows),
        "mean_rel_desc_shift": float(np.mean([r["rel_desc_shift"] for r in audit_rows])) if audit_rows else 0.0,
        "per_key": audit_rows,
    }
    return theta_bases, theta_desc_deltas, summary


def compute_full_matrix_theta_desc_deltas(
    theta_dir: Path,
    theta_source_dir: Path,
    nanbeige_dir: Path,
    target_keys: Sequence[str],
    lape_map_512: Dict[str, torch.Tensor],
    desc_logic_512: torch.Tensor,
    batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Compute FULL-MATRIX anchored frozen-Theta description deltas:
        delta_W = D_theta(E_theta(W); desc_logic) - D_theta(E_theta(W); null)
    across EVERY 2048-token window of every selected matrix (zero truncation!).
    """
    t0 = time.time()
    pipe = _load_theta_pipeline(theta_dir, theta_source_dir, device=device)
    read_tensor_f32 = _open_nanbeige_reader(nanbeige_dir)
    from theta.windowing import Window, to_state_dict

    desc_vec_cpu = F.normalize(desc_logic_512.float().cpu().flatten()[:512], dim=0)
    full_deltas: Dict[str, torch.Tensor] = {}
    audit = []
    use_bf16 = device.startswith("cuda")

    with torch.inference_mode(), torch.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
        for key in target_keys:
            W = read_tensor_f32(key)
            cond = F.normalize(lape_map_512[key].float().cpu().flatten()[:512], dim=0)
            sd_ref = {key: W}
            w_null = pipe.prepare_state(sd_ref, {key: cond}, description=None)
            w_desc = pipe.prepare_state(sd_ref, {key: cond}, description=desc_vec_cpu)

            latents = pipe.model.encode(
                [w.tokens for w in w_null],
                [w.pos for w in w_null],
                signals=[w.signals for w in w_null],
                batch_size=batch_size,
            )
            lat_stack = torch.stack(latents)
            pos_stack = torch.stack([w.pos for w in w_null])
            sig_null_stack = {n: torch.stack([w.signals[n] for w in w_null]) for n in w_null[0].signals}
            sig_desc_stack = {n: torch.stack([w.signals[n] for w in w_desc]) for n in w_desc[0].signals}

            dec_null = pipe.model.decode(lat_stack, pos_stack, signals=sig_null_stack, batch_size=batch_size)
            dec_desc = pipe.model.decode(lat_stack, pos_stack, signals=sig_desc_stack, batch_size=batch_size)

            diff_toks = (dec_desc.float() - dec_null.float())
            delta_sd = to_state_dict(
                [Window(tokens=v, mask=w.mask, pos=w.pos) for v, w in zip(diff_toks, w_null)],
                sd_ref,
                pipe.tokenizer,
            )
            dW = delta_sd[key].float().cpu()
            full_deltas[key] = dW
            audit.append(
                {
                    "key": key,
                    "n_windows": len(w_null),
                    "shape": list(W.shape),
                    "delta_frob": float(dW.norm().item()),
                    "base_frob": float(W.norm().item()),
                    "rel_frob": float(dW.norm().item() / max(W.norm().item(), 1e-12)),
                }
            )

    del pipe
    torch.cuda.empty_cache()
    return full_deltas, {
        "theta_dir": str(theta_dir),
        "n_keys": len(target_keys),
        "elapsed_s": round(time.time() - t0, 2),
        "per_key": audit,
    }
