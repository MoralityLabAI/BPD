"""The frozen early-visit readout, independent of the replay and training code."""
EARLY = (11, 17, 23, 29, 35, 41)
LATE = (44, 45, 46, 47)
VOCAB = 200058


def fetch_frozen(repository, filename, revision, expect_sha256, token=None):
    import hashlib
    import urllib.request
    import safetensors.torch
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=90) as response:
        raw = response.read(16_000_001)
    if hashlib.sha256(raw).hexdigest() != expect_sha256:
        raise ValueError("frozen decoder weight digest mismatch")
    return safetensors.torch.load(raw)


def transform(hidden, state, arm, visit):
    """Apply one FP32 frozen residual update at its own visit."""
    import torch

    x = hidden.float().reshape(1, -1)
    if x.shape != (1, 2304) or visit not in EARLY:
        raise ValueError("expected the 2304-wide residual at a registered early visit")

    def tensor(key):
        return state[key].to(device=x.device)

    if arm.startswith("acquisition/"):
        stem = f"{visit}."
        xm, ym, basis, dual = (tensor(stem + key) for key in ("xm", "ym", "basis", "dual"))
        result = x + ((x - xm) @ basis.T) @ dual + ym
    else:
        layer = 11 if visit in (11, 23, 35) else 17
        visit_index = (visit - layer) // 12
        prefix = f"{layer}."

        def affine(key, value):
            return value @ tensor(prefix + key + ".W") + tensor(prefix + key + ".b")[0]

        feature = affine("bpd.bridge", x)
        kind = arm.rsplit(".", 1)[-1]
        correction = "bpd.L4" if kind == "L4" else f"bpd.{kind}.{visit_index}"
        if kind == "L6":
            center = tensor(prefix + f"bpd.square_center.{visit_index}")
            feature = torch.cat((feature, (feature - center).square()), dim=1)
        result = x + affine(correction, feature)
    return result[0].bfloat16()


def finite_top10(scores):
    import torch

    if scores.ndim != 1 or scores.numel() != VOCAB or not torch.isfinite(scores).all().item():
        raise ValueError("invalid early-visit full-vocabulary scores")
    return scores.float().topk(10).indices
