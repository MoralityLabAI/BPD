"""JESTA native engineering smoke: CPU, random-init, no downloads.
No model-performance benchmark or confirmation data.
"""
import copy
import json
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class State:
    h: torch.Tensor
    w: torch.Tensor
    keys: list
    features: list
    residuals: list
    surprise: torch.Tensor


class Jesta(nn.Module):
    def __init__(self, obs=8, act=3, latent=16, width=48, rank=8,
                 heads=4, horizons=3, cache=8):
        super().__init__()
        assert width % heads == 0 and rank <= latent
        self.width, self.latent, self.rank = width, latent, rank
        self.heads, self.horizons, self.cache = heads, horizons, cache
        self.encoder = nn.Sequential(nn.Linear(obs, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(),
                                     nn.Linear(width, latent))
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.drive = nn.Linear(latent + act, width)
        self.decay = nn.Linear(latent + act, width)
        self.skip = nn.Linear(latent, width)
        self.norm = nn.LayerNorm(width)
        self.base = nn.Linear(width, latent)
        self.fast_features = nn.Linear(width, rank)
        self.qk = nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(heads * latent, latent, bias=False)
        self.ff = nn.Sequential(nn.Linear(latent, 2 * width, bias=False),
                                nn.SiLU(), nn.Linear(2 * width, latent, bias=False))
        self.future = nn.Linear(width, horizons * latent)
        self.utility = nn.Sequential(nn.Linear(width + 2, width // 2),
                                     nn.SiLU(), nn.Linear(width // 2, 1))

    def initial(self, batch):
        p = next(self.encoder.parameters())
        return State(p.new_zeros(batch, self.width),
                     p.new_zeros(batch, self.rank, self.latent),
                     [], [], [], p.new_zeros(batch, 1))

    def score(self, x, u, s):
        z = self.encoder(x)
        inp = torch.cat((z, u), dim=-1)
        a = torch.sigmoid(self.decay(inp))
        h = a * s.h + (1 - a) * torch.tanh(self.drive(inp))
        c = self.norm(h + self.skip(z))
        f = torch.tanh(self.fast_features(c))
        b = self.base(c)
        fast = torch.einsum("br,brd->bd", f, s.w)
        key = self.qk(c).reshape(len(x), self.heads, -1)
        score = self.utility(torch.cat((c.detach(), s.surprise,
                       s.w.flatten(1).norm(dim=1, keepdim=True)), dim=-1)).squeeze(-1)
        return h, f, b, b + fast, key, score, self.future(c).reshape(
            len(x), self.horizons, self.latent), z

    def correction(self, q, s, audit=False):
        k = torch.stack(s.keys, dim=2)
        f = torch.stack(s.features, dim=1)
        r = torch.stack(s.residuals, dim=1)
        weights = (torch.einsum("bhd,bhnd->bhn", q, k) /
                   q.shape[-1] ** .5).softmax(dim=-1)
        rbar = torch.einsum("bhn,bnd->bhd", weights, r)
        fbar = torch.einsum("bhn,bnr->bhr", weights, f)
        residual = rbar - torch.einsum("bhr,brd->bhd", fbar, s.w)
        if audit:
            direct = r - torch.einsum("bnr,brd->bnd", f, s.w)
            torch.testing.assert_close(residual, torch.einsum(
                "bhn,bnd->bhd", weights, direct), atol=2e-6, rtol=1e-5)
        d = self.mix(residual.flatten(1))
        return d + .1 * self.ff(d)

    def forecast(self, x, u, s, route=True, audit=False):
        # Route can be a callable of pretarget utility. No target argument.
        h, f, b, p, key, score, future, z = self.score(x, u, s)
        chosen = bool(route(score.detach())) if callable(route) else bool(route)
        active = chosen and bool(s.keys)
        d = self.correction(key, s, audit) if active else torch.zeros_like(p)
        return dict(h=h, f=f, b=b, p=p, key=key, utility=score,
                    future=future, z=z, pred=p + .5 * d, active=active)

    def observe(self, s, out, next_x):
        # EMA target and mutable state are detached. First-order TTT.
        with torch.no_grad():
            z = self.target(next_x)
            e = z - out["p"].detach()
            f = out["f"].detach()
            delta = .35 * f.unsqueeze(-1) * e.unsqueeze(1)
            delta = delta / (.1 + f.square().sum(-1))[:, None, None]
            norm = delta.flatten(1).norm(dim=1).clamp_min(1e-12)
            delta = delta * (.1 / norm).clamp(max=1)[:, None, None]
            w = s.w + delta
            wn = w.flatten(1).norm(dim=1).clamp_min(1e-12)
            w = w * (4 / wn).clamp(max=1)[:, None, None]
            surprise = .75 * s.surprise + .25 * e.square().mean(-1, keepdim=True)
            # Cache the nominal residual and fixed-version features, not old fast residuals.
            keys = (s.keys + [out["key"].detach()])[-self.cache:]
            fs = (s.features + [f])[-self.cache:]
            rs = (s.residuals + [z - out["b"].detach()])[-self.cache:]
            assert (w - s.w).flatten(1).norm(dim=1).max().item() <= .100002
            assert w.flatten(1).norm(dim=1).max().item() <= 4.000002
        return State(out["h"], w, keys, fs, rs, surprise), z

    @torch.no_grad()
    def ema(self, decay=.99):
        for p, q in zip(self.target.parameters(), self.encoder.parameters()):
            p.mul_(decay).add_(q, alpha=1 - decay)


def quota_route(score, left, remaining, threshold):
    if not 0 <= left <= remaining or remaining <= 0:
        raise ValueError("invalid quota")
    if score.numel() != 1:
        raise ValueError("runtime quota example is for one stream")
    return left > 0 and (left == remaining or score.item() >= threshold)


def anti_collapse(z):
    z = z.flatten(0, -2)
    centered = z - z.mean(0)
    std = (centered.square().mean(0) + 1e-4).sqrt()
    cov = centered.T @ centered / max(1, len(z) - 1)
    off = cov - torch.diag_embed(cov.diagonal())
    return F.relu(.5 - std).mean() + .02 * off.square().mean(), std.mean()


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(261214)
    torch.use_deterministic_algorithms(True)
    model = Jesta()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.002)
    losses, stds = [], []
    for _ in range(8):
        # Random synthetic sequence; train only to validate graph and state plumbing.
        x = torch.randn(8, 15, 8)
        u = torch.randn(8, 12, 3)
        s = model.initial(len(x))
        terms, zs = [], []
        for t in range(12):
            out = model.forecast(x[:, t], u[:, t], s, audit=True)
            s, z = model.observe(s, out, x[:, t+1])
            with torch.no_grad():
                future = model.target(x[:, t+1:t+4])
                e0 = (out["p"] - z).square().mean(-1)
                e1 = (out["pred"] - z).square().mean(-1)
                benefit = e0 / (e0 + .05) - e1 / (e1 + .05)
            terms.append(F.mse_loss(out["p"], z) + F.mse_loss(out["pred"], z)
                         + .5 * F.mse_loss(out["future"], future)
                         + .1 * F.mse_loss(out["utility"], benefit))
            zs.append(out["z"])
        reg, std = anti_collapse(torch.stack(zs, dim=1))
        loss = torch.stack(terms).mean() + reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad)
        assert all(p.grad is None for p in model.target.parameters())
        opt.step()
        model.ema()
        losses.append(loss.item())
        stds.append(std.item())
    checks = []
    with torch.no_grad():
        x, u = torch.randn(1, 8), torch.randn(1, 3)
        s = model.initial(1)
        out = model.forecast(x, u, s)
        assert not out["active"]
        checks.append("empty_cache")
        s1, _ = model.observe(s, out, x)
        s2, _ = model.observe(s, out, x + 1)
        torch.testing.assert_close(out["pred"], model.forecast(x, u, s)["pred"])
        assert not torch.equal(s1.w, s2.w)
        checks.append("forecast_before_observe")
        original = model.correction
        def fail(*args, **kwargs):
            raise AssertionError("attention executed while gated off")
        model.correction = fail
        assert not model.forecast(x, u, s1, route=False)["active"]
        model.correction = original
        checks.append("attention_skip")
        left, calls = 2, 0
        for t in range(8):
            out = model.forecast(x, u, s1, route=lambda score:
                                quota_route(score, left, 8-t, .0), audit=True)
            left -= int(out["active"])
            calls += int(out["active"])
            s1, _ = model.observe(s1, out, x)
        assert left == 0 and calls == 2 and len(s1.keys) == model.cache
        assert torch.linalg.matrix_rank(s1.w).max().item() <= model.rank
        checks.append("quota_cache_rank")
        large = Jesta(obs=32, act=16, latent=256, width=1280, rank=64,
                      heads=8, horizons=3, cache=64)
        x, u = torch.randn(1, 32), torch.randn(1, 16)
        s = large.initial(1)
        a = large.forecast(x, u, s)
        s, _ = large.observe(s, a, x)
        b = large.forecast(x, u, s, audit=True)
        assert b["active"] and b["pred"].shape == (1, 256)
        assert b["future"].shape == (1, 3, 256) and torch.isfinite(b["pred"]).all()
        checks.append("large_shape")
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = lambda m: sum(p.numel() for p in m.parameters())
    return dict(torch=torch.__version__, device="cpu", checks=checks,
                small_trainable=count(model), small_total=total(model),
                large_trainable=count(large), large_total=total(large),
                training_steps=8, losses=losses, online_latent_std=stds,
                caveat="Random sequence engineering smoke; no generalization or collapse claim.")


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2, sort_keys=True))
