# Family-disjoint genuine-store translation plan

This plan is registered before inspecting paired target embeddings or fitting
a translator. The immutable Theta index may be inspected for exact canonical
key/shape membership; no target vectors or alignment scores may influence
family selection. Only published configuration metadata and locally installed
architecture implementations will be used to reconstruct model schemas.
No additional pretrained weights or protected data are needed.

In the fixed order below, obtain each official model's immutable Hugging Face
revision and configuration. Instantiate its declared architecture on the
PyTorch meta device using the pinned Transformers runtime, and match its
floating tensor key/shape strings to the exact Theta LAPE index. Exclude
canonical key/shape strings shared by multiple candidate architectures and
record all failures and counts. An eligible family has at least 32 remaining
matches. Use the first eight eligible families as fit and the next four as
development, selecting the first 32 sorted strings per family. Each family
must represent a distinct architecture. If fewer than 12 qualify, report the
shortfall and do not invent family assignments or claim a held-out result.

Candidate order: google-bert/bert-base-uncased, albert/albert-base-v2,
FacebookAI/roberta-base, distilbert/distilbert-base-uncased,
google/electra-small-discriminator, microsoft/deberta-v3-small,
openai-community/gpt2, facebook/bart-base, google-t5/t5-small,
google/vit-base-patch16-224, google/mobilebert-uncased,
facebook/convnext-tiny-224, microsoft/beit-base-patch16-224,
microsoft/swin-tiny-patch4-window7-224, facebook/wav2vec2-base,
openai/clip-vit-base-patch32.

Separately collect exact floating tensor schemas for the existing native RLT
and TRM states; no new behavioral roots are created. Record configuration,
source revisions and byte hashes, selected keys, exclusions, and an
independent audit of the public source and generated tensor schemas. Freeze
metadata before running real Qwen parity on its prescribed 16 fit prompts.
Then collect the bundled 8B targets and actual 0.6B embeddings under a
fresh admitted lease. Fit the pre-existing ridge translator and evaluate
direct, shuffled-correspondence, and mean controls by held-out family.
Use the existing preregistered gate and retain negative findings. Only a
passed alignment gate allows translated vectors to be called validated;
otherwise they and any subsequent Theta test are diagnostic only.

All runs retain the 87 C or lower hardware limit, the original VRAM and host
memory constraints, and the final-hour audit reservation. The one-major-model
rule applies throughout. The two checkpoint directories are immutable inputs,
not research outputs; generated receipts remain subject to the output cap.
