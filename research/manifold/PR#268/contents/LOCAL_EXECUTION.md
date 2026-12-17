# Local follow-up, 2026-12-07

CPU only, NumPy 2.3.5, PyTorch 2.10.0+cpu. Hard container memory limit 4 GiB. The pinned gym replay matched all original nine checks (0.85 s, 97672 KiB peak process RSS). New synthetic checks 6/6 and random-init architecture checks 7/7. The latter ran in 4.46 s and used 373368 KiB peak process RSS. Local source blob 3ee681e1bafed595dcfae6d032676eb50121b00f matches local_followup.py. Each arm had a 25-second timeout. The RSS metric is process-specific, not a separately enforced process-tree cap.

The 64 stationary Gaussian systems (single seeded PRNG stream) all have positive full path arrow scores, while every scalar projection has zero arrow. A centered pulse with endpoint cancellation has intervention KL 0.625 and path arrow zero. Conditional KL loses sign. The nonnormal fixture has stable eigenvalues but transient singular-value amplification.

The 6,828,034-parameter untrained TRM uses an isolated architecture excerpt from LT-07 commit 7ee624416f8a2cf6a93a30ea56bcde94f6be5d2c. It was run with one exposed board, one site, one random direction, math SDPA, FP32, and a single coupled-state low visit for derivatives. All 84 hook visit records, including 23 active edits, are preserved in local_followup_receipt.json along with all 64 synthetic rows. Max active relative delivery error 4.596970393322408e-5; JVP finite difference relative error 0.0060537452809512615; adjoint identity relative error 2.7243910645421865e-6.

## Exact architecture excerpt replay on Linux

From the repository root:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
    timeout 25s python Manifold/gym/hcm_bpd01/gym.py
    timeout 25s python Manifold/gym/hcm_bpd01/local_followup.py synthetic
    cd Manifold/gym/hcm_bpd01
    PYTHONPATH="$PWD/local_fixture" timeout 25s python local_followup.py architecture

The local_fixture path is isolated so the local excerpt is used in the architecture arm; do not use it to load a trained checkpoint. The registered native protocol requires the real loader, exact checkpoint, and trained BPD factors.

Checkpoint and trained factors were absent locally; direct DNS resolution for Hugging Face and raw GitHub failed. Native N0 remains blocked. No behavioral outcome, power preflight, native HCM identification, or confirmation access. Paper full text was also inaccessible during this run. The newly chosen synthetic and random-init engineering cases are not scientific confirmation. No GPU/QPU use.
