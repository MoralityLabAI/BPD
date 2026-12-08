"""Single-device unpartitioned 2D eager CPU adaptation of prime-rl v0.12.0.
Upstream: PrimeIntellect-ai/prime-rl, Apache-2.0, commit
0c846e03b025a65b3c9a62a439f547a48ecc938a, src/prime_rl/trainer/optim/muon.py
(blob 2765af2357a9413b338de5391b80ee4966d39720). Modified: no compiler,
logging, distributed, packing or AdamW branch; FP32 parameters only.
"""
import math
import torch

COEFFS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
          (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
          (2.8366, -3.0525, 1.2012))


def orthogonalize(g, epsilon=1e-8):
    G = g.unsqueeze(0)
    X = G.to(torch.bfloat16).reshape(G.size(0), -1)
    X = (X / (X.norm(dim=-1, keepdim=True) * 1.0 + epsilon)).reshape(G.shape).to(torch.bfloat16)
    tall = X.size(-2) > X.size(-1)
    for a, b, c in COEFFS:
        A = torch.bmm(X.mT, X) if tall else torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, X, B, beta=a) if tall else torch.baddbmm(X, B, X, beta=a)
    return X[0]


class PrimeCPU(torch.optim.Optimizer):
    def __init__(self, params, lr=.004, weight_decay=.01):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        for p in self.param_groups[0]['params']:
            if p.ndim != 2 or p.dtype != torch.float32 or p.device.type != 'cpu':
                raise ValueError('only CPU FP32 2D matrices')

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, wd, mu = map(torch.tensor, (group['lr'], group['weight_decay'], .95))
            for p in group['params']:
                if p.grad is None: continue
                M = self.state[p].setdefault('momentum', torch.zeros_like(p))
                G = p.grad.to(M.dtype)
                M.mul_(mu).add_(G)
                U = (M * mu + G).to(torch.bfloat16)
                U = orthogonalize(U)
                p.mul_(1 - lr * wd)
                p.sub_(U * ((.2 * math.sqrt(max(p.shape))) * lr))
