# Residual-write compatibility probe

Before training factors or examining fresh development roots, replay the
already exposed GG-BPD-08A engineering prompt once with the local pinned
checkpoint. Capture the first execution of layer 17 (zero-based) and its
post-attention and post-MLP convolution outputs, followed by the next-pass
block-2 and completed block-3 inputs at all 24 reader calls. Require exactly
three layer and convolution calls and 24 reader calls.

Independently recompute the depthwise causal convolution, its input residual,
scale and original cast. Independently recompute the layer's residual sum and
cast. Require exact equality to the captured native convolution output and
completed block 3. Keep all failed captures, arithmetic errors, and the RAM
supervisor samples. This excluded engineering root cannot be used for fitting,
selector calibration, or development evaluation.

This establishes arithmetic compatibility only. No trained factor, causal
selection, generalization, or confirmation claim follows. If either equality
fails, retain the result and do not proceed on an assumed decomposition.
