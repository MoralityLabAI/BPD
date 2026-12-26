"""Small reference observers. Each decoder consumes only a fixed model and bytes."""
from dataclasses import dataclass
import numpy as np

ARMS = ("SAE", "PCA", "Dense", "SCT", "C", "Bi")
ENTRY = np.dtype([("index", "<u2"), ("value", "<f2")])


def fp(x):
    if not np.isfinite(x).all() or np.max(np.abs(x), initial=0) > 65504:
        raise ValueError("fp16 overflow")
    return x.astype("<f2")


def split(k, r):
    return [k // r + int(i < k % r) for i in range(r)]


def sparse(x, k, weight):
    # Pick dynamically, then charge one whole uint16 per flattened index.
    idx = np.argsort(-np.abs(x * weight), axis=1, kind="stable")[:, :k]
    entries = np.empty(idx.shape, dtype=ENTRY)
    entries["index"] = idx
    entries["value"] = fp(np.take_along_axis(x, idx, axis=1))
    return entries


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def principal(x, k):
    if k > min(x.shape):
        raise ValueError("insufficient training width")
    return np.linalg.svd(x, full_matrices=False)[2][:k].T


@dataclass
class Observer:
    arm: str
    budget: int
    mean: np.ndarray
    enc: np.ndarray | None = None
    dec: np.ndarray | None = None
    weight: np.ndarray | None = None
    head: np.ndarray | None = None
    bias: np.ndarray | None = None

    @property
    def layout(self):
        r = len(self.mean)
        n = self.budget // 2
        scales = r if self.arm == "C" else 0
        slots = {"SCT": n // 8, "C": n // 8, "SAE": n // 2}.get(self.arm, 0)
        return scales, n - scales - 2 * slots, slots

    @classmethod
    def fit(cls, name, b, x, gradients):
        n, r, d = x.shape
        if (name not in ARMS or b not in (256, 512) or r*d > 65536
                or d < max(split(b//4, r)) or gradients.shape != x.shape):
            raise ValueError("layout")
        model = cls(name, b, x.mean(0))
        _, k, _ = model.layout
        y = x - model.mean
        if name == "SAE":
            return model
        if name == "Bi":
            # Shared per-visit reduced-rank regression of state and task costate.
            # Fit on training roots only. No evaluation gradient is an input.
            z = y.reshape(-1, d)
            g = gradients.reshape(-1, d)
            model.bias = g.mean(0)
            g = g - model.bias
            factor = np.linalg.norm(z) / max(np.linalg.norm(g), 1e-12)
            t = np.hstack([z, factor*g])
            ls = np.linalg.lstsq(z, t, rcond=1e-9)[0]
            basis = principal(z @ ls, max(split(k, r)))
            model.enc = ls @ basis
            model.dec = basis[:d].T
            model.head = basis[d:].T / factor
            return model
        a = (unit(y) if name == "C" else y).reshape(n, -1)
        if name in ("Dense", "SCT", "C"):
            g = gradients.reshape(n, -1)
            # Independent of the conformal metric. Train-only I + trace-normalized Gramian.
            gram = np.eye(r*d) + g.T @ g * (r*d / max(np.sum(g*g), 1e-12))
            model.weight = np.sqrt(np.diag(gram))
            w = np.linalg.cholesky(gram)
            v = principal(a @ w, k)
            model.enc = w @ v
            model.dec = np.linalg.solve(w.T, v).T
        else:
            model.enc = principal(a, k)
            model.dec = model.enc.T
        return model

    def encode(self, x):
        n, r, d = x.shape
        scales, k, slots = self.layout
        y = x - self.mean
        parts = []
        if self.arm == "SAE":
            for i, count in enumerate(split(slots, r)):
                entries = sparse(y[:, i], count, 1.)
                entries["index"] += i*d
                parts.append(entries)
        elif self.arm == "Bi":
            parts = [fp(y[:, i] @ self.enc[:, :count]) for i, count in enumerate(split(k, r))]
        else:
            if scales:
                parts.append(fp(np.linalg.norm(y, axis=2)))
                y = unit(y)
            a = y.reshape(n, -1)
            z = fp(a @ self.enc)
            parts.append(z)
            if slots:
                parts.append(sparse(a - z.astype(float) @ self.dec, slots, self.weight))
        payloads = [b"".join(p[i].tobytes() for p in parts) for i in range(n)]
        if any(len(p) != self.budget for p in payloads):
            raise ValueError("wire size")
        return payloads

    def decode(self, payloads, costate=False):
        r, d = self.mean.shape
        if not payloads or any(len(p) != self.budget for p in payloads):
            raise ValueError("wire size")
        n = len(payloads)
        scales, k, slots = self.layout
        buf = b"".join(payloads)
        words = np.frombuffer(buf, "<f2").reshape(n, -1)
        z = words[:, scales:scales+k].astype(float)
        if costate and self.arm != "Bi":
            raise ValueError("no costate head")
        if self.arm == "Bi":
            parts = np.split(z, np.cumsum(split(k, r))[:-1], axis=1)
            head = self.head if costate else self.dec
            y = np.stack([a @ head[:a.shape[1]] for a in parts], axis=1)
            return y + (self.bias if costate else self.mean)
        y = z @ self.dec if k else np.zeros((n, r*d))
        if slots:
            pairs = np.ndarray((n, slots), ENTRY, buffer=buf, offset=2*(scales+k),
                               strides=(self.budget, ENTRY.itemsize))
            idx = pairs["index"].astype(int)
            if (idx >= r*d).any() or (np.diff(np.sort(idx, axis=1), axis=1) == 0).any():
                raise ValueError("bad index")
            y[np.arange(n)[:, None], idx] += pairs["value"].astype(float)
        y = y.reshape(n, r, d)
        if scales:
            y = unit(y) * words[:, :scales, None].astype(float)
        return y + self.mean

    def cost(self):
        """Leading encoder matrix work only. Include low-rank decode to form innovations."""
        r, d = self.mean.shape
        _, k, slots = self.layout
        flops = 2*k*(d if self.arm == "Bi" else d*r)
        if slots and k:
            flops *= 2
        arrays = [self.mean, self.enc, self.dec, self.weight, self.head, self.bias]
        return dict(matrix_flops=flops, scanned_if_sparse=r*d if slots else 0,
                    stored_scalars=sum(a.size for a in arrays if a is not None))
