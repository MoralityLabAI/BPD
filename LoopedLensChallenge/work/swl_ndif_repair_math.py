"""Pure torch post-cast dose calibration for one physical residual write."""


def calibrated(pre, direction, max_natural_l2):
    import torch

    scale_low = direction.new_tensor(0.0)
    scale_high = torch.clamp(max_natural_l2, max=2.0)
    unit = direction / direction.norm().clamp(min=1e-12)

    def applied(scale):
        return pre + (scale * unit).to(pre.dtype)

    for _ in range(24):
        middle = (scale_low + scale_high) / 2
        too_small = (applied(middle).float() - pre.float()).norm() < 1.0
        scale_low = torch.where(too_small, middle, scale_low)
        scale_high = torch.where(too_small, scale_high, middle)
    small, large = applied(scale_low), applied(scale_high)
    small_error = ((small.float() - pre.float()).norm() - 1.0).abs()
    large_error = ((large.float() - pre.float()).norm() - 1.0).abs()
    return torch.where(small_error <= large_error, small, large)
