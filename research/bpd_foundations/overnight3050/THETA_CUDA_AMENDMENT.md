# Theta device and parity amendment

The inherited Theta probe is extended to accept CPU or an externally admitted
CUDA device. Before loading a checkpoint, it verifies an exact local file
inventory against a SHA-256 manifest. CUDA additionally requires an inherited
lease ID that matches a live VRAMorama ledger entry in admitted state for at
least 3,072 MiB, at least 3 GiB actual free memory, and a PyTorch allocator
cap of 2 GiB. The external resource watchdog remains mandatory; a lease string
alone is not admission. The manifest has the shape
`{"files":[{"path":"model/config.json","sha256":"..."}, ...]}`.
Every file in the local checkpoint directory must be represented, except the
manifest itself if it is stored there. No files are downloaded.

Use FP32, deterministic algorithms and TF32 disabled. Load and freeze a
single Theta model on CPU, compute its latent and two fixed latent decodes,
move that same model to CUDA, then compare CPU and CUDA latent and decoded
values at atol=rtol=2e-4 before geometry. The tokenizer's structural indices
are CPU-resident in upstream Theta; decoded tensors transfer differentiably
to CPU for reconstruction. The same fixed directions, residual
initialization, h=.03/.015 central differences and reverse-mode VJP are
then used on the requested device. A mismatch fails closed and preserves a
parity receipt. Record wall time and allocator peaks.

This is an engineering amendment, not an actual model result. The code and
pure guard tests must be committed before scientific evaluation. A real
checkpoint, upstream runtime, local LAPE and independently supervised CUDA
run remain necessary to verify decoding, parity, gradients, throughput and
the geometry gate. No second major model may be loaded simultaneously.
