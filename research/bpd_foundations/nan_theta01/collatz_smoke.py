"""Single-root, matched, no-cache completion check for the public COL-02 trace."""

import json
import time

import torch

from mechinterp.bpd.experiments.collatz_3050.cases import validate_manifest

TRACE_MANIFEST = "499f7e19a87603498ac6ba48927efbb6cc9abfb104be6548de7e1ced353d36fa"
TOKENS_PER_MODE = 4


def run(model, tokenizer, device, manifest_path, budget):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    if manifest["manifest_sha256"] != TRACE_MANIFEST:
        raise ValueError("Unexpected public Collatz smoke manifest")
    case = manifest["cases"][0]
    recipient = case["recipient"]
    messages = [{"role": "system", "content": "Reply with one letter."},
                {"role": "user", "content": recipient["prompt"]}]
    result = {"evidence": "one-root completion smoke", "root_id": case["root_id"], "case_id": case["case_id"],
              "role": case["selection_role"], "manifest_sha256": TRACE_MANIFEST, "target": recipient["label"],
              "max_generated_tokens_per_mode": TOKENS_PER_MODE, "modes": {}}
    templates = set()
    for mode, enabled in (("thinking", True), ("non_thinking", False)):
        options = {"enable_thinking": enabled, "add_generation_prompt": True}
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, **options)
        if ids != tokenizer(rendered, add_special_tokens=False).input_ids or len(ids) + TOKENS_PER_MODE > 128:
            raise RuntimeError(f"Invalid tokenizer boundary or context cap for {mode}")
        if tuple(ids) in templates:
            raise RuntimeError("Thinking mode did not change the rendered input")
        templates.add(tuple(ids))
        started = time.monotonic()
        generated = []
        for _ in range(TOKENS_PER_MODE):
            inputs = torch.tensor([ids + generated], device=device)
            logits = model(inputs, use_cache=False).logits[0, -1]
            if logits.numel() != model.config.vocab_size or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid native full-vocabulary output")
            token = int(logits.argmax())
            generated.append(token)
            budget.check()
            if token == tokenizer.eos_token_id:
                break
        eos = generated[-1] == tokenizer.eos_token_id
        completion = tokenizer.decode(generated[:-1] if eos else generated, skip_special_tokens=False)
        answer = completion.strip() if not enabled else completion.partition("</think>")[2].strip()
        result["modes"][mode] = {"rendered": rendered, "prompt_token_ids": ids, "generated_token_ids": generated,
                                  "completion": completion, "eos": eos, "n_forwards": len(generated),
                                  "elapsed_seconds": time.monotonic() - started,
                                  "exact_letter": answer if eos and answer in {"A", "B"} else None,
                                  "correct": (answer == recipient["label"]) if eos else None}
    return result
