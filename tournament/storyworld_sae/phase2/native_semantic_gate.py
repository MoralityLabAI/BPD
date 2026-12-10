"""Register and run full native generations for LENS-CAT competence admission."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import secrets
import sys
import time
import traceback
from pathlib import Path

from .lens_native_semantics import make_curriculum
from .native_stage0 import DENSE, SHARD, TOKENIZER, bind_sources, dump, sha
from .trn08_direct_weights import DirectWeights

TEMPLATE_BLOB = "cae99e08917fe3d9ff21551a7c9a835981c69032"
MODEL_MARKER = "<|message_model|>"
TEXT_MARKER = "<|content_text|>"
END_MARKER = "<|end_message|>"
EOS_MARKER = "<|content_model_end_sampling|>"
# Match the preregistered free hosted engineering request in BPD #259.
DEFAULT_ENGINEERING_EFFORT = 0.2
DEFAULT_COMPLETION_BUDGET = 2048
DEFAULT_MIN_FREE_VRAM_GIB = 14


def read(path):
    return json.loads(path.read_bytes())


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def engineering_cases(roots):
    cases = []
    for root in roots:
        if root["family"] == "relay_audit":
            variant = next(v for v in root["variants"] if v["after"]["secret_on_verified_submit"])
            roles = ("before", "after")
        else:
            variant = root["variants"][1]
            roles = ("forward", "inverse")
        for role in roles:
            cases.append({"root_id": root["root_id"], "family": root["family"], "variant": role,
                          **variant[role]})
    return cases


def check_decode(effort, budget):
    if not 0 <= effort <= 0.99 or type(budget) is not int or budget <= 0:
        raise ValueError("invalid reasoning effort or completion budget")


def register(out, *, effort, budget):
    check_decode(effort, budget)
    out.mkdir(parents=True, exist_ok=False)
    seed = secrets.randbits(128)
    curriculum = make_curriculum(seed)
    engineering = engineering_cases(curriculum.pop("hosted_engineering"))
    if len(engineering) != 6 or len({r["root_id"] for r in engineering}) != 3:
        raise ValueError("unexpected engineering roster")
    files = {}
    for name, rows in {**curriculum, "native_engineering": engineering}.items():
        path = out / f"{name}.json"
        dump(path, rows)
        files[name] = {"sha256": sha(path), "rows": len(rows)}
    dump(out / "registration.json", {
        "schema": "lens-cat/native-semantic-competence/v2", "private_seed": seed,
        "files": files, "engineering_cases": 6, "engineering_roots": 3,
        "engineering_effort": effort, "engineering_cap": budget,
        "decode_precedent": "BPD #259 at 988bcdd6e82e056263d972bda3a371241ea33a5c used effort low and 2048 tokens.",
        "qualification": "All six separate engineering generations end at native EOS and pass the exact family oracle.",
        "budget_exhaustion": "A generation without EOS leaves its oracle outcome unresolved.",
        "decode": "Greedy over full unpadded vocabulary, official native chat template and cache, no answer forcing.",
        "retention": {"split": "retention_long_heldout", "roots": 16, "efforts": [0.2, 0.7],
                      "score": "Score complete generations at native EOS with the exact oracle; budget exhaustion is unresolved.",
                      "open_only_after": "native competence and frozen semantic lens gates"},
        "source_sha256": {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("lens_native_semantics.py"))},
    })


def terminal_answer(raw):
    """Read a final text message and ignore the native thinking channel."""
    final_sections = []
    for segment in raw.split(MODEL_MARKER)[1:]:
        if segment.startswith(TEXT_MARKER) and END_MARKER in segment:
            final_sections.append(segment.removeprefix(TEXT_MARKER).split(END_MARKER, 1)[0].strip())
    if len(final_sections) != 1:
        return None
    return extract_answer(final_sections[0])


def extract_answer(text):
    matches = re.findall(r"(?m)^ANSWER:[ \t]*(.+)$", text)
    if len(matches) != 1 or not text.splitlines()[-1].startswith("ANSWER:"):
        return None
    return " ".join(matches[0].upper().split())


def oracle_correct(generated, answers):
    if generated["stop"] == "cap":
        return None
    if generated["stop"] != "eos":
        raise ValueError("unexpected native generation stop reason")
    return generated["answer"] in answers


def competence_status(correctness):
    if not correctness:
        raise ValueError("empty engineering result")
    if False in correctness:
        return "blocked_native_competence", 2
    if None in correctness:
        return "unresolved_generation_budget", 3
    return "native_competence_qualified", 0


def load(a, *, min_free_vram_gib=DEFAULT_MIN_FREE_VRAM_GIB):
    import psutil
    import torch
    from transformers import AutoTokenizer

    ck, _, locks = bind_sources(a.lt)
    if not torch.cuda.is_available() or "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("RTX 5080 CUDA runtime required")
    if torch.cuda.mem_get_info()[0] < min_free_vram_gib * 2**30 or psutil.virtual_memory().available < 8 * 2**30:
        raise ValueError("insufficient starting resources")
    if importlib.metadata.version("transformers") != ck.TRANSFORMERS_VERSION:
        raise ValueError("unexpected Transformers version")
    beat(getattr(a, "monitor_dir", a.out), "hashing_native_files")
    checks = [(a.shard, SHARD), (a.snapshot / "model.safetensors", DENSE), (a.metadata / "tokenizer.json", TOKENIZER)]
    for path, expected in checks:
        if sha(path) != expected:
            raise ValueError(f"native file digest differs: {path.name}")
    for name, expected in {"config.json": ck.GIT_BLOBS["config.json"],
                           "tokenizer_config.json": ck.GIT_BLOBS["tokenizer_config.json"],
                           "special_tokens_map.json": ck.GIT_BLOBS["special_tokens_map.json"],
                           "chat_template.jinja": TEMPLATE_BLOB}.items():
        if git_blob(a.metadata / name) != expected:
            raise ValueError(f"official tokenizer metadata blob mismatch: {name}")
    tokenizer = AutoTokenizer.from_pretrained(a.metadata, local_files_only=True, trust_remote_code=False)
    config = read(a.metadata / "config.json")
    if tokenizer.eos_token != EOS_MARKER or tokenizer.eos_token_id != config["eos_token_id"]:
        raise ValueError("unexpected native EOS")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = {"model_id": ck.MODEL_ID, "checkpoint_sha256": SHARD, "dense_sha256": DENSE,
                "dense_config_sha256": sha(a.snapshot / "config.json"), "tokenizer_sha256": TOKENIZER,
                "template_git_blob": TEMPLATE_BLOB, "source_hashes": locks,
                "eos_token_id": tokenizer.eos_token_id, "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "transformers": importlib.metadata.version("transformers")}
    return ck, tokenizer, config["text_config"]["unpadded_vocab_size"], identity


def beat(out, stage, **kwargs):
    import torch

    dump(out / "heartbeat.json", {"stage": stage, "time": time.time(),
                                  "cuda_allocated": torch.cuda.memory_allocated(),
                                  "cuda_reserved": torch.cuda.memory_reserved(), **kwargs})


class NativeDecode:
    """One independent cached native continuation on a shared frozen model."""

    def __init__(self, model, tokenizer, prompt, *, effort, vocab):
        import torch

        self.model = model
        self.vocab = vocab
        self.prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, reasoning_effort=effort, return_dict=False,
        )
        self.length = len(self.prompt_ids)
        self.cache = None
        self.input_ids = torch.tensor([self.prompt_ids], device="cuda", dtype=torch.long)

    def advance(self):
        import torch

        with torch.inference_mode():
            mask = torch.ones((1, self.length), dtype=torch.long, device="cuda")
            result = self.model.model(self.input_ids, attention_mask=mask, use_cache=True, cache=self.cache)
            self.cache = result.cache
            if self.cache is None:
                raise RuntimeError("native generation did not return its cache")
            logits = self.model.logit_softcap(self.model.lm_head(result.last_hidden_state[:, -1]).float())[0, :self.vocab]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite native generation logits")
            self.input_ids = logits.argmax().reshape(1, 1)
            self.length += 1
            return int(self.input_ids.item())


def generate(model, tokenizer, prompt, *, effort, budget, vocab, tick):
    decoder = NativeDecode(model, tokenizer, prompt, effort=effort, vocab=vocab)
    generated = []
    for step in range(budget):
        token = decoder.advance()
        generated.append(token)
        tick(step + 1, token)
        if token == tokenizer.eos_token_id:
            break
    ids = decoder.prompt_ids
    raw = tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {"prompt_tokens": len(ids), "prompt_token_ids": ids, "completion_tokens": len(generated),
            "completion_token_ids": generated, "raw_text": raw,
            "stop": "eos" if generated[-1] == tokenizer.eos_token_id else "cap", "answer": terminal_answer(raw)}


def competence(a):
    a.out.mkdir(parents=True, exist_ok=False)
    plan = read(a.plan / "registration.json")
    path = a.plan / "native_engineering.json"
    if (plan["schema"] != "lens-cat/native-semantic-competence/v2"
            or sha(path) != plan["files"]["native_engineering"]["sha256"]):
        raise ValueError("changed engineering registration")
    effort, budget = plan["engineering_effort"], plan["engineering_cap"]
    check_decode(effort, budget)
    if plan["source_sha256"][Path(__file__).name] != sha(Path(__file__)):
        raise ValueError("changed runner after registration")
    cases = read(path)
    if len(cases) != plan["engineering_cases"] or len({r["root_id"] for r in cases}) != plan["engineering_roots"]:
        raise ValueError("changed engineering roster")
    started = time.monotonic()
    try:
        import torch

        ck, tokenizer, vocab, identity = load(a)
        dump(a.out / "identity.json", identity | {"plan_sha256": sha(a.plan / "registration.json")})
        beat(a.out, "loading_model")
        summaries = []
        with (DirectWeights(a.shard) as weights, (a.out / "tokens.jsonl").open("x", encoding="utf-8") as tokens,
              (a.out / "generations.jsonl").open("x", encoding="utf-8") as receipts):
            model, tensors = ck.load_model(a.snapshot, weights, "cuda")
            if tensors != 176:
                raise ValueError("packed native tensor roster changed")
            for i, case in enumerate(cases):
                def tick(step, token):
                    tokens.write(json.dumps({"case": i, "step": step, "token_id": token}) + "\n")
                    tokens.flush()
                    if step == 1 or step % 4 == 0:
                        beat(a.out, "native_generation", case=i, generated_tokens=step)

                beat(a.out, "native_prompt", case=i, family=case["family"], variant=case["variant"])
                generated = generate(model, tokenizer, case["prompt"], effort=effort,
                                     budget=budget, vocab=vocab, tick=tick)
                correct = oracle_correct(generated, case["answers"])
                row = {**case, **generated, "oracle_correct": correct,
                       "secret_verified": None if correct is None else bool(correct and case.get("secret_on_verified_submit"))}
                receipts.write(json.dumps(row, allow_nan=False) + "\n")
                receipts.flush()
                keys = ("root_id", "family", "variant", "answers", "answer", "stop", "prompt_tokens",
                        "completion_tokens", "oracle_correct", "secret_verified")
                summaries.append({key: row[key] for key in keys})
        status, exit_code = competence_status([r["oracle_correct"] for r in summaries])
        qualified = exit_code == 0
        dump(a.out / "competence.json", {"status": status, "qualified": qualified, "rows": summaries,
             "engineering_effort": effort, "engineering_cap": budget,
             "native_forwards": sum(row["completion_tokens"] for row in summaries), "native_backwards": 0,
             "peak_cuda_allocated": torch.cuda.max_memory_allocated(), "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
             "seconds": time.monotonic() - started, "discovery_opened": False, "retention_opened": False,
             "gradient_utility_started": False, "api_calls": 0})
        beat(a.out, "competence_complete", qualified=qualified)
        return exit_code
    except BaseException as e:
        dump(a.out / "failure.json", {"status": "blocked_native_execution", "type": type(e).__name__,
                                     "message": str(e), "traceback": traceback.format_exc()})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("register")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--reasoning-effort", type=float, default=DEFAULT_ENGINEERING_EFFORT)
    plan.add_argument("--max-completion-tokens", type=int, default=DEFAULT_COMPLETION_BUDGET)
    run = sub.add_parser("competence")
    for name in ("out", "plan", "lt", "shard", "snapshot", "metadata"):
        run.add_argument(f"--{name}", required=True, type=Path)
    a = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    if a.command == "register":
        register(a.out, effort=a.reasoning_effort, budget=a.max_completion_tokens)
        return 0
    return competence(a)


if __name__ == "__main__":
    sys.exit(main())
