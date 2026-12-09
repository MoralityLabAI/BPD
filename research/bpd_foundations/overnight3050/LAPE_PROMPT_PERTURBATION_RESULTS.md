# Fixed prompt-name perturbations

On the two already exposed additional-development classes, adding a fixed
`wrapper.` prefix to all 64 keys gave an equal-family mean original-to-new
cosine of 0.983682 for small-Qwen and 0.999152 after ridge translation.
The translated cosine to the original 8B targets changed from 0.895758 to
0.894765, a mean change of -0.000993. The unchanged fit-mean control was
0.837072, and shuffled correspondence changed from 0.835807 to 0.835511.

Replacing numeric dot-delimited components with `0` actually changed 20
of 64 names (7 Wav2Vec2, 13 CLIP). On those changed rows, equally weighting
the two classes, original-to-new cosine was 0.999356 for small-Qwen and
0.999960 after translation; translated cosine to the original targets
changed by -0.000433. Unchanged prompts reused their original vectors.
Per-family and per-tensor values are in `receipts/lape_prompt_perturbation/`.

These are small-Qwen and frozen-translator robustness observations against
the **original** stored 8B targets; the modified 8B prompts were not run,
so this does not establish teacher invariance. The two classes and prompts
were already exposed, and high shared-direction cosine can conceal changes
in relative distinctions. This is not behavioral evidence or a new gate.
Independent exact-name and PyTorch FP64 score replay agreed within 5.56e-16.
The CPU process generated 84 changed variant embeddings, used no GPU model,
and peaked at 82 C and 3,506,065,408 bytes sampled RSS.
