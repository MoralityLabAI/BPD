"""THETA-03 CPU algebra/delivery fixture, no scientific roots or checkpoints."""
import json
import torch


def decode(z, basis, residual, mixing):
    """Local quadratic residual with identical PCA tangent at z=0."""
    return basis @ z + residual @ torch.tanh(mixing @ z).square()


def matched_ray(fn, direction, target, atol=1e-9):
    """Find a bracketed on-manifold dose; verify the delivered norm."""
    if not torch.isfinite(direction).all() or direction.norm() <= 1e-12:
        raise ValueError("invalid direction")
    if not (target > 0 and target < float("inf")):
        raise ValueError("invalid target dose")
    zero = torch.zeros_like(direction)
    if fn(zero).norm() > atol:
        raise ValueError("nonzero anchor")
    d = direction / direction.norm()
    def norm(t):
        n = float(fn(t * d).norm())
        if not (0 <= n < float("inf")):
            raise ValueError("nonfinite decoded dose")
        return n
    lo, hi = 0.0, 1.0
    for _ in range(20):
        if norm(hi) >= target:
            break
        hi *= 2
    else:
        raise ValueError("dose not bracketed")
    for _ in range(64):
        mid = (lo + hi) / 2
        if norm(mid) < target:
            lo = mid
        else:
            hi = mid
    z = ((lo + hi) / 2) * d
    if abs(float(fn(z).norm()) - target) > atol:
        raise ValueError("dose delivery failed")
    return z


def override_local(state, key, delta):
    if key not in state or state[key].shape != delta.shape:
        raise ValueError("unsupported target")
    return {**state, key: state[key] + delta}


def main():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(630301)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    w0 = rand(4, 4)
    state = {"core.inj_proj.weight": w0, "core.norm.weight": rand(4), "coda": rand(4, 4)}
    b = torch.linalg.qr(rand(16, 4)).Q
    u = torch.linalg.qr(rand(16, 2)).Q
    a = rand(2, 4) * 0.1
    f = lambda z: decode(z, b, u, a)
    z = torch.zeros(4, dtype=w0.dtype, requires_grad=True)
    anchor = override_local(state, "core.inj_proj.weight", f(z).reshape_as(w0))
    assert torch.equal(anchor["core.inj_proj.weight"], w0)
    j = torch.autograd.functional.jacobian(f, z)
    assert torch.equal(j, b)
    d = rand(4)
    ztest = rand(4) * 0.1
    eps = 1e-5
    j2 = torch.autograd.functional.jacobian(f, ztest)
    assert torch.allclose((f(ztest+eps*d)-f(ztest-eps*d))/(2*eps), j2@d, atol=1e-8, rtol=1e-6)
    target = 0.01 * float(w0.norm())
    for decoder in (f, lambda q: b@q):
        zz = matched_ray(decoder, d, target)
        patch = override_local(state, "core.inj_proj.weight", decoder(zz).reshape_as(w0))
        assert abs(float((patch["core.inj_proj.weight"]-w0).norm())-target) < 1e-9
        assert patch["core.norm.weight"] is state["core.norm.weight"]
        assert patch["coda"] is state["coda"]
    for bad in (torch.zeros_like(d), torch.full_like(d, float("nan"))):
        try:
            matched_ray(f, bad, target)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid direction accepted")
    assert torch.equal(state["core.inj_proj.weight"], w0)
    print(json.dumps({"status":"PASS","evidence":"engineering_only","scientific_units":0,
                      "device":"cpu","torch":torch.__version__,"checks":["anchor","tangent_parity",
                      "finite_difference","matched_ray_dose","outside_tensor_identity","invalid_direction_rejection","base_unchanged"]},sort_keys=True))


if __name__ == "__main__":
    main()
