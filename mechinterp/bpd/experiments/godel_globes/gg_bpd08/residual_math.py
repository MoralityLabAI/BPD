"""Factor fit and independently replayable accounting for a causal depthwise write."""
import math
import torch
import torch.nn.functional as F


def windows(x, k):
    if x.ndim != 2 or x.shape[0] < k or k < 1:
        raise ValueError('invalid token window')
    return torch.stack([x[i-k+1:i+1].reshape(-1) for i in range(k-1, len(x))])


def fit_factors(inputs, outputs, rank=8, ridge=1e-4):
    x = inputs.double(); y = outputs.double()
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < rank or rank < 1:
        raise ValueError('insufficient or incompatible fit data')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('nonfinite fit data')
    _, _, vh = torch.linalg.svd(y, full_matrices=False)
    u = vh[:rank].contiguous()
    gram = x @ x.T
    lam = ridge * gram.diagonal().mean()
    if not torch.isfinite(lam) or lam <= 0:
        raise ValueError('degenerate fit data')
    v = x.T @ torch.linalg.solve(gram + lam * torch.eye(len(x), device=x.device, dtype=x.dtype), y @ u.T)
    return v, u, float(lam)


def replay_conv(x, weight, output_dtype):
    # The model's unmasked, no-cache depthwise convolution and native cast.
    if x.ndim != 3 or weight.ndim != 3 or x.shape[-1] != weight.shape[0] or weight.shape[1] != 1:
        raise ValueError('invalid convolution geometry')
    k = weight.shape[-1]
    xx = x.float()
    out = F.conv1d(xx.transpose(1, 2), weight.float(), padding=k-1, groups=xx.shape[-1])[:, :, :xx.shape[1]].transpose(1, 2)
    return ((out + xx) / math.sqrt(k+1)).to(output_dtype)


def account(x, weight, observed, incoming, attention, block3, v, u):
    """Return component writes and independently recomputed cast remainders.

    No observed output or boundary is subtracted to manufacture a remainder.
    """
    ref = replay_conv(x, weight, observed.dtype)
    if not torch.equal(ref, observed):
        raise ValueError('native convolution replay mismatch')
    partial = incoming.float() + attention.float()
    reconstructed = (partial + ref.float()).to(block3.dtype)
    if not torch.equal(reconstructed, block3):
        raise ValueError('native boundary replay mismatch')
    k = weight.shape[-1]
    xx = x[0, -k:].double().reshape(-1).cpu()
    v, u = v.double().cpu(), u.double().cpu()
    if xx.numel() != v.shape[0] or v.shape[1] != u.shape[0] or u.shape[1] != x.shape[-1]:
        raise ValueError('factor geometry mismatch')
    acts = xx @ v
    components = acts[:, None] * u
    reference = ref[0, -1].double().cpu()
    residual = reference - components.sum(0)
    # bcalc comes only from captured upstream terms and independent ref.
    other = reconstructed[0, -1].double().cpu() - reference
    actual = observed[0, -1].double().cpu()
    return {'components':components, 'activations':acts, 'residual':residual,
            'other':other, 'observed':actual,
            'writer_error':float((components.sum(0)+residual-actual).abs().max()),
            'boundary_error':float((components.sum(0)+residual+other-block3[0,-1].double().cpu()).abs().max())}
