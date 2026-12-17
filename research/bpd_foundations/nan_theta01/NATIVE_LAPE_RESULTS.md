# Native LAPE follow-up on the RTX 5080

This continuation uses the public Nanbeige tensor metadata and the previously frozen PR #326 translator. The numerical plan and exact inputs were committed before comparison in `02769bfbe8017566ab8f158de6531a3c7ecb303e` and `f76c103cd329dacfae81b523272e24c619cb9f35`. Commands and resource limits are in [the replay instructions](NATIVE_LAPE_REPLAY.md).

## Inputs and instrument checks

- The native encoder is Qwen3-Embedding-8B revision `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`. Its tokenizer renders the upstream LAPE prompt and places the attended terminal token `151643` last on all eight registered rows. Qwen sequence lengths and the paired singleton check are retained in the numerical receipt.
- Theta-200M revision `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` loaded on CPU with 216,198,784 frozen parameters and the upstream posterior-mean sampler. The local runs use upstream source `4c77ccff3332889664bd60f9fd81ff9ac7562998`.
- The original five synthetic wiring checks and reduced Nanbeige reference are separate work. The reduced Theta check on the new bounded instrumentation passed exact FP32 and BF16 weight anchoring and projected derivative checks before the pretrained test. The existing Collatz subset reported 21 passed, three skipped, and 31 subtests passed.

## Embedding results

The local 8B encoder reproduced all six exact published LAPE rows within the prospective cosine gate. Its batch-versus-solo cosine was `0.999729`, above the registered `0.999` floor. The GPU worker streamed the full 7,567,295,488-parameter encoder twice, took 41.5 seconds inside the process and 64.8 seconds with supervision. It reached 52°C, 1,454 MiB sampled device-wide usage and 1,251,674,624 bytes of peak Torch allocation. The older 0.6B encoder and frozen ridge replay ran on CPU FP32 in 8.9 seconds.

| Candidate compared with bundled LAPE | Mean cosine | Range across six matched rows |
| --- | ---: | ---: |
| Native Qwen3-Embedding-8B | 0.999747 | 0.999619–0.999822 |
| Frozen ridge-translated 0.6B | 0.875851 | 0.830714–0.909019 |
| Frozen translator fit mean | 0.818808 | 0.781872–0.855708 |
| Raw 0.6B | 0.049713 | 0.030513–0.061405 |

The ridge map improves the six small-encoder vectors over its fit mean. The two keys without oracle rows also received native and translated vectors. Translated-to-native cosine was `0.936640` for the query projection and `0.836232` for the output projection. Those two comparisons use local native vectors as their reference.

## Pretrained Theta decoder

The frozen CPU test used 8,192 physical weights in the first layer's K-projection. All four arms preserved the FP32 prefix and full BF16 tensor bit-for-bit at zero latent displacement. Across three step sizes the largest projected VJP disagreement was 0.84%. The largest successive-step change in the full finite-difference vectors was 1.48%. The run took 20.5 seconds with 1,414,373,376 bytes of peak sampled process RSS.

| LAPE condition | Two direction cosines versus native 8B | FP32 weight L2 at latent step 0.015 | Weight L2 after BF16 conversion |
| --- | --- | ---: | ---: |
| Native 8B | 1.000, 1.000 | 2.335e-4 | 1.036e-4 |
| Bundled LAPE | 0.941, 0.869 | 2.312e-4 | 9.623e-5 |
| Translated 0.6B | 0.748, 0.727 | 2.218e-4 | 8.992e-5 |
| Wrong key | 0.682, 0.716 | 3.396e-4 | 1.932e-4 |

The native and bundled vectors for this K projection had embedding cosine `0.999756`. Their directions still differed at the respective posterior-mean anchors. The translated arm showed larger direction differences. These four arms share the latent perturbations, and their delivered BF16 weight norms differ.

## Crossed conditioning diagnostic

An exploratory follow-up substituted each alternative into the encoder or decoder while holding the other stage at native 8B. The diagnostic was specified in `489ed49fa5a942cfea068d4a0a52601ef577ce01` after the initial result. All eight arms passed the derivative and zero-displacement anchor checks. The original four finite-difference arrays replayed bit-for-bit. The largest projected VJP disagreement across the crossed run was 1.28%. It took 29.9 seconds with 1,428,656,128 bytes of peak sampled RSS.

| Alternative LAPE input | Encoder only | Decoder only | Encoder and decoder |
| --- | --- | --- | --- |
| Bundled | 0.94124, 0.86823 | 0.99977, 0.99981 | 0.94128, 0.86928 |
| Translated 0.6B | 0.76259, 0.73735 | 0.97762, 0.98138 | 0.74842, 0.72742 |

Each entry is the cosine of two sampled weight directions against native 8B in both stages. The bundled and translated signals shifted the posterior mean by 6.06% and 13.65% in L2 relative to the native latent norm, respectively. In this window, the encoder swap reproduced most of the direction change observed when switching both stages. It makes embedding cosine alone an unreliable proxy for decoder tangent parity at the arm-specific anchors tested here.

## Evidence scope

The comparison covers eight metadata strings for one existing decoder. Six strings have exact published LAPE rows. The query at layer 0 and output projection at layer 21 have no exact row in the published index. The registered strings are absent from the archived translator pair inventory. The derivative results cover two sampled directions in one weight window. Task-logit effects, matched-dose comparisons and repair remain unmeasured. No fresh behavioral roots or shams were available for an EvalMath preflight. All sealed cohorts were preserved.
