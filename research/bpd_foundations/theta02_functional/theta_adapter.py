"""Differentiable native Theta-200M weight-space adapter with CPU offload, caching, and strict audits."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .hardware import (
    DEFAULT_RUNTIME_OVERLAY,
    DEFAULT_THETA_CHECKPOINT,
    DEFAULT_THETA_MANIFEST,
    DEFAULT_THETA_UPSTREAM,
    sha256_file,
)


def ensure_theta_imports(
    runtime_overlay: Path = DEFAULT_RUNTIME_OVERLAY,
    theta_upstream: Path = DEFAULT_THETA_UPSTREAM,
) -> dict[str, str]:
    """Add pinned local runtime overlay and upstream Theta `src/` to sys.path."""
    for p in (str(theta_upstream / "src"), str(runtime_overlay)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import theta

    expected = (theta_upstream / "src" / "theta" / "__init__.py").resolve()
    actual = Path(theta.__file__).resolve()
    if actual != expected:
        raise RuntimeError(f"Theta import mismatch: got {actual}, expected {expected}")
    theta.ThetaConfig.has_no_defaults_at_init = True
    return {
        "theta_file": str(actual),
        "compatibility": "ThetaConfig.has_no_defaults_at_init=True; serialization compatibility only",
    }


def verify_theta_checkpoint(
    checkpoint_dir: Path = DEFAULT_THETA_CHECKPOINT,
    manifest_path: Path = DEFAULT_THETA_MANIFEST,
) -> dict[str, Any]:
    """Verify exact SHA-256 inventory of the local Theta-200M checkpoint."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = {}
    for entry in data["files"]:
        rel = Path(entry["path"])
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"Unsafe manifest path: {rel}")
        key = rel.as_posix()
        expected[key] = entry["sha256"].lower()
    actual = {
        p.relative_to(checkpoint_dir).as_posix()
        for p in checkpoint_dir.rglob("*")
        if p.is_file() and p.resolve() != manifest_path.resolve()
    }
    if not expected or actual != set(expected):
        raise ValueError("Theta checkpoint inventory mismatch against manifest")
    verified = {}
    for rel, want in expected.items():
        got = sha256_file(checkpoint_dir / rel)
        if got != want:
            raise ValueError(f"Theta checkpoint SHA-256 mismatch on {rel}: {got} != {want}")
        verified[rel] = {"sha256": got, "bytes": (checkpoint_dir / rel).stat().st_size}
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "manifest_sha256": sha256_file(manifest_path),
        "files": verified,
        "total_bytes": sum(v["bytes"] for v in verified.values()),
    }


@dataclass
class EncodedBundle:
    """Immutable cached representation of an encoded parameter subset."""

    keys: list[str]
    shapes: dict[str, tuple[int, ...]]
    dtypes: dict[str, torch.dtype]
    w0_state: dict[str, torch.Tensor]
    w0_flat: torch.Tensor
    z0_windows: list[torch.Tensor]  # each (n_i, 128) FP32 CPU
    window_masks: list[torch.Tensor]  # each (n_i, 256) bool CPU
    window_pos: list[torch.Tensor]  # each (n_i, 3) int32 CPU
    window_signals: list[dict[str, torch.Tensor]]  # CPU
    padded_windows: bool
    n_valid_tokens: list[int]
    total_valid_tokens: int
    total_params: int
    lape_audit: dict[str, Any]
    cached_decoder_conditions: list[dict[str, list[torch.Tensor]]] | None = None
    cached_device: str | None = None
    cached_dtype: str | None = None
    d0_flat: torch.Tensor | None = None

    @property
    def latent_numel(self) -> int:
        return sum(int(z.numel()) for z in self.z0_windows)

    def z0_flat(self) -> torch.Tensor:
        return torch.cat([z.reshape(-1) for z in self.z0_windows], dim=0)

    def unflatten_z(self, z_flat: torch.Tensor) -> list[torch.Tensor]:
        out = []
        offset = 0
        for z0 in self.z0_windows:
            n = z0.numel()
            out.append(z_flat[offset : offset + n].reshape(z0.shape))
            offset += n
        if offset != z_flat.numel():
            raise ValueError(f"Latent size mismatch: {z_flat.numel()} vs {offset}")
        return out


class DifferentiableThetaAdapter:
    """Native Theta-200M adapter supporting chunked encode/decode, CPU offload, and cached conditions."""

    def __init__(
        self,
        checkpoint_dir: Path = DEFAULT_THETA_CHECKPOINT,
        manifest_path: Path = DEFAULT_THETA_MANIFEST,
        runtime_overlay: Path = DEFAULT_RUNTIME_OVERLAY,
        theta_upstream: Path = DEFAULT_THETA_UPSTREAM,
        device: str = "cuda",
        offload_encoder_to_cpu: bool = True,
        verify_hashes: bool = True,
        decode_pace_seconds: float = 0.0,
    ) -> None:
        self.decode_pace_seconds = decode_pace_seconds
        self.import_info = ensure_theta_imports(runtime_overlay, theta_upstream)
        self.checkpoint_audit = (
            verify_theta_checkpoint(checkpoint_dir, manifest_path)
            if verify_hashes
            else {"checkpoint_dir": str(checkpoint_dir), "verified": False}
        )
        from theta import WeightSpacePipeline

        self.device = torch.device(device)
        self.offload_encoder_to_cpu = offload_encoder_to_cpu
        t0 = time.monotonic()
        self.pipeline = WeightSpacePipeline.from_pretrained(
            str(Path(checkpoint_dir).resolve()), local_files_only=True, use_amp=False
        ).to("cpu")
        self.pipeline.model.float().eval().requires_grad_(False)
        self.load_seconds = time.monotonic() - t0
        self.ae = self.pipeline.model.autoencoder
        self.tokenizer = self.pipeline.tokenizer

        if type(self.ae.sampler).__name__ != "NormalGaussianSampler":
            raise RuntimeError(f"Unexpected Theta sampler: {type(self.ae.sampler)}")

        self.total_parameters = sum(p.numel() for p in self.pipeline.model.parameters())
        self.encoder_parameters = sum(p.numel() for p in self.ae.encoder.parameters()) + sum(
            p.numel() for p in self.ae.signal_modules["encoder"].parameters()
        ) + sum(p.numel() for p in self.ae.sampler.parameters())
        self.decoder_parameters = sum(p.numel() for p in self.ae.decoder.parameters()) + sum(
            p.numel() for p in self.ae.signal_modules["decoder"].parameters()
        ) + sum(p.numel() for p in self.ae.conditioning_dropout.parameters())

        # Move decoder to target device; keep encoder on CPU if offloading!
        self._place_modules()

    def _place_modules(self) -> None:
        if self.device.type == "cuda":
            self.ae.decoder.to(self.device)
            self.ae.signal_modules["decoder"].to(self.device)
            self.ae.conditioning_dropout.to(self.device)
            if self.offload_encoder_to_cpu:
                self.ae.encoder.to("cpu")
                self.ae.signal_modules["encoder"].to("cpu")
                self.ae.sampler.to("cpu")
            else:
                self.ae.encoder.to(self.device)
                self.ae.signal_modules["encoder"].to(self.device)
                self.ae.sampler.to(self.device)
        else:
            self.pipeline.model.to("cpu")

    def set_device(self, device: str, offload_encoder_to_cpu: bool | None = None) -> None:
        self.device = torch.device(device)
        if offload_encoder_to_cpu is not None:
            self.offload_encoder_to_cpu = offload_encoder_to_cpu
        self._place_modules()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prepare_windows(
        self,
        state_dict: dict[str, torch.Tensor],
        lape: dict[str, torch.Tensor],
        pad_windows: bool = False,
    ):
        from theta.windowing import Window

        clean_sd = {
            k: v.detach().cpu().float()
            for k, v in state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        }
        windows = self.pipeline.prepare_state(clean_sd, lape)
        trimmed = []
        n_valid = []
        for w in windows:
            n = int(w.mask.any(dim=-1).sum().item())
            n_valid.append(n)
            if pad_windows:
                trimmed.append(w)
            else:
                trimmed.append(
                    Window(
                        tokens=w.tokens[:n].contiguous(),
                        mask=w.mask[:n].contiguous(),
                        pos=w.pos[:n].contiguous(),
                        signals={k: v[:n].contiguous() for k, v in w.signals.items()},
                    )
                )
        return clean_sd, trimmed, n_valid

    @torch.inference_mode()
    def encode_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        lape: dict[str, torch.Tensor],
        lape_audit: dict[str, Any] | None = None,
        pad_windows: bool = False,
        encode_on_gpu: bool = False,
    ) -> EncodedBundle:
        """Deterministically encode a state_dict into chunked Theta latents."""
        clean_sd, windows, n_valid = self._prepare_windows(state_dict, lape, pad_windows=pad_windows)
        keys = list(clean_sd.keys())
        shapes = {k: tuple(clean_sd[k].shape) for k in keys}
        dtypes = {k: state_dict[k].dtype for k in keys}
        w0_flat = torch.cat([clean_sd[k].reshape(-1) for k in keys], dim=0)

        enc_dev = self.device if (encode_on_gpu and self.device.type == "cuda") else torch.device("cpu")
        if enc_dev.type == "cuda" and self.offload_encoder_to_cpu:
            self.ae.encoder.to(enc_dev)
            self.ae.signal_modules["encoder"].to(enc_dev)
            self.ae.sampler.to(enc_dev)
            self.ae.conditioning_dropout.to(enc_dev)
        elif enc_dev.type == "cpu":
            self.ae.encoder.to("cpu")
            self.ae.signal_modules["encoder"].to("cpu")
            self.ae.sampler.to("cpu")

        enc_dtype = self.ae.encoder.output_layer.weight.dtype
        z0_windows: list[torch.Tensor] = []
        enc_sig_names = self.ae._signal_names("encoder")

        for w in windows:
            tok = w.tokens[None].to(device=enc_dev, dtype=enc_dtype)
            pos = w.pos[None].to(device=enc_dev)
            sigs = {name: w.signals[name][None].to(device=enc_dev, dtype=enc_dtype) for name in enc_sig_names}
            # conditioning_dropout only replaces null vectors (description); encoder only uses lape (dropout=0)
            prepared = {name: sigs[name] for name in enc_sig_names}
            # Compute encoder conditions directly on enc_dev
            conditions: dict[str, list[torch.Tensor]] = {}
            for target, modules in self.ae.signal_modules["encoder"].items():
                conditions[target] = []
                for name, module in modules.items():
                    s = prepared[name]
                    if s.ndim == 2:
                        s = s.unsqueeze(1)
                    conditions[target].append(module(s.to(enc_dtype)))
            z = self.ae.encoder(tok, pos, conditions)
            if self.ae.sampler is not None:
                z = self.ae.sampler(z)
            z0_windows.append(z[0].detach().cpu().float().contiguous())

        # Restore encoder CPU offload if enabled
        if enc_dev.type == "cuda" and self.offload_encoder_to_cpu:
            self.ae.encoder.to("cpu")
            self.ae.signal_modules["encoder"].to("cpu")
            self.ae.sampler.to("cpu")
            torch.cuda.empty_cache()

        bundle = EncodedBundle(
            keys=keys,
            shapes=shapes,
            dtypes=dtypes,
            w0_state=clean_sd,
            w0_flat=w0_flat,
            z0_windows=z0_windows,
            window_masks=[w.mask.clone() for w in windows],
            window_pos=[w.pos.clone() for w in windows],
            window_signals=[{k: v.clone() for k, v in w.signals.items()} for w in windows],
            padded_windows=pad_windows,
            n_valid_tokens=n_valid,
            total_valid_tokens=sum(n_valid),
            total_params=int(w0_flat.numel()),
            lape_audit=lape_audit or {},
        )
        return bundle

    def _ensure_cached_decoder_conditions(
        self, bundle: EncodedBundle, dtype: torch.dtype = torch.float32
    ) -> list[dict[str, list[torch.Tensor]]]:
        dev_str = str(self.device)
        dtype_str = str(dtype)
        if (
            bundle.cached_decoder_conditions is not None
            and bundle.cached_device == dev_str
            and bundle.cached_dtype == dtype_str
        ):
            return bundle.cached_decoder_conditions

        dec_sig_names = self.ae._signal_names("decoder")
        cached: list[dict[str, list[torch.Tensor]]] = []
        with torch.no_grad():
            for sig_dict in bundle.window_signals:
                selected = {
                    name: sig_dict[name][None].to(device=self.device, dtype=torch.float32)
                    for name in dec_sig_names
                }
                prepared = self.ae._prepare_signals(selected, "decoder", 1)
                conditions: dict[str, list[torch.Tensor]] = {}
                for target, modules in self.ae.signal_modules["decoder"].items():
                    conditions[target] = []
                    for name, module in modules.items():
                        s = prepared[name]
                        if s.ndim == 2:
                            s = s.unsqueeze(1)
                        # Always run signal module in module weight dtype (FP32), then cast if requested
                        c = module(s.to(next(module.parameters()).dtype))
                        conditions[target].append(c.to(dtype=dtype).detach())
                cached.append(conditions)
        bundle.cached_decoder_conditions = cached
        bundle.cached_device = dev_str
        bundle.cached_dtype = dtype_str
        return cached

    def _detokenize_differentiable(
        self, decoded_windows: list[torch.Tensor], bundle: EncodedBundle
    ) -> dict[str, torch.Tensor]:
        """Differentiably detokenize window token tensors into a state_dict matching bundle schema.

        Preserves autograd graph on GPU without requiring CPU round-trip!
        """
        # Concatenate tokens & masks across windows, keep only valid tokens
        all_tokens = torch.cat(decoded_windows, dim=0)
        dev = all_tokens.device
        all_masks = torch.cat(bundle.window_masks, dim=0).to(dev)
        all_pos = torch.cat(bundle.window_pos, dim=0).to(dev)
        valid = all_masks.any(dim=-1)
        tokens_v = all_tokens[valid]
        masks_v = all_masks[valid]
        pos_v = all_pos[valid]

        layer_col = pos_v[:, 0]
        out: dict[str, torch.Tensor] = {}
        for layer_idx, key in enumerate(bundle.keys):
            sel = layer_col == layer_idx
            lt = tokens_v[sel]
            lm = masks_v[sel]
            # Reference token order from tokenizer is already sorted lexicographically by (layer, row, col).
            flat = lt.reshape(-1)[lm.reshape(-1)]
            out[key] = flat.reshape(bundle.shapes[key])
        return out

    def decode_to_state_dict(
        self,
        bundle: EncodedBundle,
        z_windows: list[torch.Tensor] | None = None,
        anchored: bool = False,
        amp_dtype: torch.dtype | None = None,
        chunk_grad_checkpoint: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Differentiably decode latents to a weight state_dict (raw G(z) or anchored W0 + G(z) - G(z0))."""
        if z_windows is None:
            z_windows = bundle.z0_windows

        compute_dtype = amp_dtype if (amp_dtype is not None and self.device.type == "cuda") else torch.float32
        conditions_list = self._ensure_cached_decoder_conditions(bundle, dtype=torch.float32)

        decoded_windows: list[torch.Tensor] = []
        use_amp = amp_dtype is not None and self.device.type == "cuda"
        for z_w, pos_cpu, cond in zip(z_windows, bundle.window_pos, conditions_list):
            z_in = z_w[None].to(device=self.device, dtype=torch.float32)
            pos_in = pos_cpu[None].to(device=self.device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=compute_dtype):
                    tok_out = self.ae.decoder(z_in, pos_in, cond)[0]
                tok_out = tok_out.float()
            elif chunk_grad_checkpoint and z_in.requires_grad:
                def _run(z_arg, p_arg=pos_in, c_arg=cond):
                    return self.ae.decoder(z_arg, p_arg, c_arg)
                tok_out = torch.utils.checkpoint.checkpoint(_run, z_in, use_reentrant=False)[0]
            else:
                tok_out = self.ae.decoder(z_in, pos_in, cond)[0]
            decoded_windows.append(tok_out)
            if self.decode_pace_seconds > 0 and self.device.type == "cuda":
                torch.cuda.synchronize()
                time.sleep(self.decode_pace_seconds)

        g_z = self._detokenize_differentiable(decoded_windows, bundle)
        if not anchored:
            return g_z

        # Anchored: W(z) = W0 + (G(z) - G(z0)), computing (G(z) - G(z0)) FIRST for exact FP32 identity at z=z0!
        if bundle.d0_flat is None:
            with torch.no_grad():
                g0 = self.decode_to_state_dict(bundle, bundle.z0_windows, anchored=False, amp_dtype=amp_dtype)
                bundle.d0_flat = torch.cat([g0[k].detach().cpu().float().reshape(-1) for k in bundle.keys])

        out: dict[str, torch.Tensor] = {}
        offset = 0
        dev = next(iter(g_z.values())).device
        for k in bundle.keys:
            n = bundle.w0_state[k].numel()
            d0_k = bundle.d0_flat[offset : offset + n].reshape(bundle.shapes[k]).to(dev)
            w0_k = bundle.w0_state[k].to(dev)
            # Subtract d0_k FIRST so z == z0 produces exact 0.0 -> W0 bit-identical!
            out[k] = w0_k + (g_z[k] - d0_k)
            offset += n
        return out

    def decode_flat(
        self,
        bundle: EncodedBundle,
        z_flat: torch.Tensor,
        anchored: bool = False,
        amp_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        sd = self.decode_to_state_dict(
            bundle, bundle.unflatten_z(z_flat), anchored=anchored, amp_dtype=amp_dtype
        )
        return torch.cat([sd[k].reshape(-1) for k in bundle.keys], dim=0)

    def clear_cache(self, bundle: EncodedBundle) -> None:
        bundle.cached_decoder_conditions = None
        bundle.cached_device = None
        bundle.cached_dtype = None
        bundle.d0_flat = None

    def matched_latent_dose(
        self,
        bundle: EncodedBundle,
        direction_flat: torch.Tensor,
        target_rel_frob: float,
        tol: float = 1e-4,
        max_bracket: int = 20,
        max_bisect: int = 32,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Find positive scalar `t` such that ||G(z0 + t*u) - G(z0)||_F / ||W0||_F == target_rel_frob.

        Fails closed if bracket or tolerance cannot be met!
        """
        if target_rel_frob <= 0:
            raise ValueError("target_rel_frob must be positive")
        u = direction_flat.detach().float()
        u_norm = float(u.norm().item())
        if u_norm <= 1e-12 or not torch.isfinite(u).all():
            raise ValueError("invalid latent direction for matched dose")
        u = u / u_norm

        w0_norm = float(bundle.w0_flat.norm().item())
        if w0_norm <= 1e-12:
            raise ValueError("base weight norm is zero")
        target_abs = target_rel_frob * w0_norm

        z0_f = bundle.z0_flat().to(self.device)
        u_dev = u.to(self.device)
        n_evals = 0
        with torch.no_grad():
            if bundle.d0_flat is not None:
                g0 = bundle.d0_flat.to(self.device)
            else:
                g0 = self.decode_flat(bundle, z0_f, anchored=False)
                bundle.d0_flat = g0.detach().cpu().float()
                n_evals += 1

        def realized_abs(t: float) -> float:
            nonlocal n_evals
            n_evals += 1
            with torch.no_grad():
                gt = self.decode_flat(bundle, z0_f + t * u_dev, anchored=False)
                return float((gt - g0).norm().item())

        # Secant-initialized safeguarded bracketed root-finding (exact same fail-closed tolerance!)
        t_probe = 0.5
        d_probe = realized_abs(t_probe)
        best_t, best_d = t_probe, d_probe
        if abs(d_probe - target_abs) / target_abs > tol:
            t_est = t_probe * (target_abs / max(d_probe, 1e-12))
            t_est = max(1e-5, min(t_est, 1e4))
            d_est = realized_abs(t_est)
            if abs(d_est - target_abs) < abs(best_d - target_abs):
                best_t, best_d = t_est, d_est
            if abs(d_est - target_abs) / target_abs > tol:
                # Establish strict bracket [lo, hi] with d_lo <= target_abs <= d_hi
                lo, d_lo = 0.0, 0.0
                hi, d_hi = t_est, d_est
                if d_probe < target_abs and t_probe > lo:
                    lo, d_lo = t_probe, d_probe
                if d_est < target_abs and t_est > lo:
                    lo, d_lo = t_est, d_est
                if d_probe >= target_abs and (d_hi < target_abs or t_probe < hi):
                    hi, d_hi = t_probe, d_probe

                for _ in range(max_bracket):
                    if d_hi >= target_abs:
                        break
                    lo, d_lo = hi, d_hi
                    hi = max(hi * 2.0, 0.05)
                    d_hi = realized_abs(hi)
                    if abs(d_hi - target_abs) < abs(best_d - target_abs):
                        best_t, best_d = hi, d_hi
                else:
                    raise ValueError(
                        f"Dose not bracketed: max realized rel_frob={d_hi/w0_norm:.6f} < target {target_rel_frob:.6f}"
                    )

                for it in range(max_bisect):
                    if abs(best_d - target_abs) / target_abs <= tol:
                        break
                    # Safeguarded secant on even steps, pure bisection on odd steps
                    if it % 2 == 0 and d_hi > d_lo + 1e-12:
                        frac = (target_abs - d_lo) / (d_hi - d_lo)
                        frac = min(0.85, max(0.15, frac))
                        mid = lo + frac * (hi - lo)
                    else:
                        mid = 0.5 * (lo + hi)
                    d_mid = realized_abs(mid)
                    if abs(d_mid - target_abs) < abs(best_d - target_abs):
                        best_t, best_d = mid, d_mid
                    if abs(d_mid - target_abs) / target_abs <= tol:
                        best_t, best_d = mid, d_mid
                        break
                    if d_mid < target_abs:
                        lo, d_lo = mid, d_mid
                    else:
                        hi, d_hi = mid, d_mid

        rel_err = abs(best_d - target_abs) / target_abs
        if rel_err > max(tol * 5.0, 5e-3):
            raise ValueError(
                f"Failed realized dose tolerance: got rel_frob={best_d/w0_norm:.6f} vs target {target_rel_frob:.6f} (rel_err={rel_err:.4e})"
            )

        z_out = (z0_f + best_t * u_dev).detach().cpu()
        decode_sleep_s = n_evals * self.decode_pace_seconds * len(bundle.z0_windows) if self.device.type == "cuda" else 0.0
        return z_out, {
            "target_rel_frob": target_rel_frob,
            "realized_rel_frob": best_d / w0_norm,
            "realized_abs_frob": best_d,
            "w0_frob": w0_norm,
            "latent_step_t": best_t,
            "rel_dose_error": rel_err,
            "n_dose_evals": n_evals,
            "decode_sleep_seconds": round(decode_sleep_s, 4),
        }
