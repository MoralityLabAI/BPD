# Frozen residual-write factor fit

The rank-eight V/U factors are an offline fit to the first-pass layer-17
post-MLP convolution output on eight training prompts. They are not a trained
replacement for the pretrained model. The checkpoint's own residual write
remains in the clean model and the decomposition's exact reconstruction
residual is retained in the accounting. See the prospective protocol.

`fit.json`, `fit-roster.json`, the eight captured inputs/outputs, factor file,
and supervisor log preserve the fit. The factor file SHA-256 is
`817ef343a9dc02b8d843869680bff7e967b59b78e0232f68ddfcbf7435fe2a8f`.
The fit ran under the existing supervisor. A small separate arithmetic closure
check used the GPU concurrently while the fit worker was loading; its resource
usage was not separately measured, so device-wide samples include any overlap.
The factors derive from the pinned Apache-2.0 model; its license is included.
