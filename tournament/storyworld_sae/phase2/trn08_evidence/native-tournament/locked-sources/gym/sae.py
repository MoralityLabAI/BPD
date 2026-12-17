"""Small trainable TopK SAE with explicit physical decoder coordinates.

NumPy is sufficient for captured-activation studies. Fits are performed separately
at each declared visit. No story labels enter the reconstruction objective.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _finite(x, ndim=None):
    x = np.asarray(x, dtype=np.float64)
    if (ndim is not None and x.ndim != ndim) or not np.isfinite(x).all():
        raise ValueError("expected finite array with the declared dimensions")
    return x


@dataclass
class TopKSAE:
    mean: np.ndarray
    scale: float
    encoder: np.ndarray
    encoder_bias: np.ndarray
    decoder: np.ndarray
    k: int

    def encode(self, h):
        h = _finite(h)
        if h.shape[-1] != len(self.mean):
            raise ValueError("activation width differs from the frozen SAE")
        pre = ((h - self.mean) / self.scale) @ self.encoder + self.encoder_bias
        positive = np.maximum(pre, 0)
        keep = np.argpartition(positive, positive.shape[-1] - self.k, axis=-1)[..., -self.k:]
        result = np.zeros_like(positive)
        np.put_along_axis(result, keep, np.take_along_axis(positive, keep, axis=-1), axis=-1)
        return result

    def decode(self, z):
        z = _finite(z)
        if z.shape[-1] != self.decoder.shape[0]:
            raise ValueError("feature width differs from the frozen SAE")
        return self.mean + self.scale * (z @ self.decoder)

    def reconstruct(self, h):
        return self.decode(self.encode(h))

    @property
    def physical_decoder(self):
        return self.scale * self.decoder

    def edit(self, h, feature_values):
        """Retain the reconstruction residual: h' = h + (z' - z) D."""
        h = _finite(h)
        z = self.encode(h)
        replacement = _finite(feature_values)
        if replacement.shape != z.shape:
            raise ValueError("replacement feature shape differs")
        return h + (replacement - z) @ self.physical_decoder

    def metrics(self, h):
        h = _finite(h, 2)
        z = self.encode(h)
        error = np.mean((self.decode(z) - h) ** 2)
        variance = np.mean((h - self.mean) ** 2)
        return {"mse": float(error), "normalized_mse": float(error / max(variance, 1e-15)),
                "mean_l0": float(np.count_nonzero(z, axis=1).mean()),
                "dead_feature_fraction": float(np.mean(np.count_nonzero(z, axis=0) == 0)),
                "n_features": int(z.shape[1]), "k": int(self.k)}

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, scale=self.scale, encoder=self.encoder,
                            encoder_bias=self.encoder_bias, decoder=self.decoder, k=self.k)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            model = cls(a["mean"], float(a["scale"]), a["encoder"], a["encoder_bias"],
                        a["decoder"], int(a["k"]))
        if not 1 <= model.k <= model.decoder.shape[0]:
            raise ValueError("invalid sparse feature budget")
        return model


def fit_sae(h, *, n_features=128, k=8, steps=200, batch_size=64,
            learning_rate=0.01, seed=0):
    """Fit with analytic masked gradients and Adam; returns model and fit log."""
    h = _finite(h, 2)
    if len(h) < 2 or not 1 <= k <= n_features or steps < 1 or batch_size < 1:
        raise ValueError("invalid SAE sample count or fit budget")
    if learning_rate <= 0:
        raise ValueError("learning rate must be positive")
    rng = np.random.default_rng(seed)
    center = h.mean(axis=0)
    scale = float(np.sqrt(np.mean((h - center) ** 2)))
    if scale <= 1e-12:
        raise ValueError("constant training activations cannot fit an SAE")
    x = (h - center) / scale
    decoder = rng.normal(size=(n_features, h.shape[1]))
    decoder /= np.linalg.norm(decoder, axis=1, keepdims=True)
    model = TopKSAE(center, scale, decoder.T.copy(), np.zeros(n_features), decoder, k)
    initial = model.metrics(h)
    parameters = [model.encoder, model.encoder_bias, model.decoder]
    moments = [np.zeros_like(p) for p in parameters]
    squares = [np.zeros_like(p) for p in parameters]
    for step in range(1, steps + 1):
        batch = x[rng.integers(0, len(x), size=min(batch_size, len(x)))]
        pre = batch @ model.encoder + model.encoder_bias
        positive = np.maximum(pre, 0)
        indices = np.argpartition(positive, n_features - k, axis=1)[:, -k:]
        active = np.zeros_like(positive, dtype=bool)
        np.put_along_axis(active, indices, True, axis=1)
        active &= pre > 0
        z = np.where(active, pre, 0)
        grad_reconstruction = 2 * (z @ model.decoder - batch) / batch.size
        grad_pre = (grad_reconstruction @ model.decoder.T) * active
        gradients = [batch.T @ grad_pre, grad_pre.sum(axis=0), z.T @ grad_reconstruction]
        total_norm = float(np.sqrt(sum(np.sum(g * g) for g in gradients)))
        clip = min(1.0, 5.0 / max(total_norm, 1e-15))
        for p, g, m, v in zip(parameters, gradients, moments, squares):
            g *= clip
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= learning_rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        model.decoder /= np.maximum(np.linalg.norm(model.decoder, axis=1, keepdims=True), 1e-12)
        if not all(np.isfinite(p).all() for p in parameters):
            raise FloatingPointError("SAE fit became nonfinite")
    return model, {"initial": initial, "final": model.metrics(h), "steps": steps,
                   "batch_size": min(batch_size, len(h)), "seed": seed,
                   "learning_rate": learning_rate, "objective": "activation_reconstruction_only",
                   "training_examples": len(h)}
