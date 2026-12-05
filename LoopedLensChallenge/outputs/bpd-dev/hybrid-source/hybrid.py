"""Fixed same-visit probability mixture for the full-sequence coda experiment."""
MIXED_VISITS = (17, 29, 41)
VOCAB = 200058


def fetch_frozen(repository, filename, revision, expected_sha256, token=None):
    import hashlib
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/{revision}/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read(2_000_001)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("unexpected frozen layer-17 readout artifact")
    return safetensors.torch.load(raw)


def translate(hidden, state, stage, visit):
    import torch

    if stage not in ("L5", "L6") or visit not in MIXED_VISITS:
        raise ValueError("expected a frozen L5/L6 readout on physical layer 17")
    x = hidden.float().reshape(1, -1)
    if x.shape != (1, 2304):
        raise ValueError("expected a 2304-wide Inkling residual")

    def tensor(key):
        return state[key].to(device=x.device)

    def affine(key, value):
        return value @ tensor(key + ".W") + tensor(key + ".b")[0]

    pass_index = (visit - 17) // 12
    feature = affine("bpd.bridge", x)
    if stage == "L6":
        offset = feature - tensor(f"bpd.square_center.{pass_index}")
        feature = torch.cat((feature, offset.square()), dim=1)
    return (x + affine(f"bpd.{stage}.{pass_index}", feature))[0].bfloat16()


def probabilities(coda_scores, bpd_scores):
    import torch

    if (coda_scores.ndim != 1 or bpd_scores.ndim != 1
            or coda_scores.numel() < VOCAB or bpd_scores.numel() < VOCAB):
        raise ValueError("expected both native score vectors")
    coda = coda_scores[:VOCAB].float()
    bpd = bpd_scores[:VOCAB].float()
    if not (torch.isfinite(coda).all().item() and torch.isfinite(bpd).all().item()):
        raise ValueError("nonfinite native text-vocabulary score")
    pc = torch.softmax(coda, dim=0, dtype=torch.float32)
    pb = torch.softmax(bpd, dim=0, dtype=torch.float32)
    return (pc + pb) * 0.5
