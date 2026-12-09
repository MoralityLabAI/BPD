# Qwen tokenizer guard correction

Before any model inference, the verified local Qwen3-Embedding-0.6B tokenizer
at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` was exercised on two
fixed metadata prompts. Both sequences ended with attended `<|endoftext|>`
(ID 151643), which is also the padding ID. The separately configured EOS for
conversation turns is `<|im_end|>` (ID 151645). The former guard incorrectly
required the configured conversation EOS at the final position and would have
rejected the real tokenizer.

The collector, parity and retrieval-index paths now verify the two pinned
special-token identities separately and require the final token to be the
attended `<|endoftext|>` token. They retain left-padding and 256-token checks.
Parity receipts bind both IDs and the updated collector source. This agrees
with the [official model card's last-attended-token pooling](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
and the pinned tokenizer postprocessor; it does not alter the upstream Theta
layer prompt or imply embedding compatibility. The real-tokenizer check loaded
no model weights, and no parity or architecture-heldout result is claimed.
