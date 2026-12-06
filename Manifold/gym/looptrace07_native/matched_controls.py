"""LT-07C: right-Gram matched output orientation controls for benign Sudoku edits."""
import torch

def matched_output_controls(delta, count=4, seed=70703):
    """Preserve singular values and input-side Gram, hence every common-input local dose.
    Controls randomize output orientation only; they are not full orientation shams.
    """
    if delta.ndim!=2 or not torch.isfinite(delta).all() or count<1:
        raise ValueError('invalid delta or count')
    a=delta.detach().double().cpu()
    u,s,vh=torch.linalg.svd(a,full_matrices=False)
    if s[0]<=0: raise ValueError('zero edit')
    # Use all numerically significant singular directions of stored FP32 rank-two edit.
    keep=s>s[0]*1e-7
    r=int(keep.sum())
    s=s[keep]; vh=vh[keep]; g=torch.Generator().manual_seed(seed)
    for _ in range(count):
        q=torch.linalg.qr(torch.randn(a.shape[0],r,generator=g,dtype=torch.float64),mode='reduced').Q
        z=((q*s)@vh).to(delta.dtype)
        gram_err=float((z.double().T@z.double()-a.T@a).norm()/(a.T@a).norm())
        sv=torch.linalg.svdvals(z.double())
        spectral_err=float((sv-torch.linalg.svdvals(a)).norm()/s.norm())
        assert gram_err<2e-6 and spectral_err<2e-6
        yield z, {'right_gram_relative_error':gram_err,'spectrum_relative_error':spectral_err,'effective_rank':r}
