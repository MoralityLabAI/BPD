"""Run the two journaled Boolean affine prompts from scratch on native Dory."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

from .native_semantic_gate import beat, dump, extract_answer, read, sha
from .native_trace_activations import VISITS
from .native_trace_collection import TokenJournal, training_labels

MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
REVISION = "ee517dd388a9b348890ae1e00dacc5eb4d0c750d"
WIDTH = 2560
FILE_HASHES = {
    "model.safetensors": "207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23",
    "config.json": "d2d086f5949598a043a00d70e2c28c45305bca7703682de3e4f990a7fd3279a4",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    "tokenizer_config.json": "0f5c10ba0a8ab4dbd331fd54959f4c41b9fa6807ebf0d9d1056b4676acd302f1",
    "chat_template.jinja": "a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302",
}


class DoryJournal(TokenJournal):
    def store(self, case_id, ordinal, frame, source):
        start, positions, payloads = frame
        if ordinal != self.coverage[case_id] or positions < 1 or len(payloads) != len(VISITS):
            raise ValueError("incomplete or noncontiguous Dory activation frame")
        if any(len(payload) != positions * WIDTH * 2 for payload in payloads):
            raise ValueError("incorrect Dory BF16 activation byte length")
        self.connection.executemany("INSERT INTO activations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            (case_id, ordinal, visit, start, positions, WIDTH, source, payload)
            for visit, payload in zip(VISITS, payloads, strict=True)
        ])


class DoryCapture:
    def __init__(self, model, stack):
        self.frames = {}
        self.counts = {}
        self.positions = 0
        for visit in VISITS:
            # The checkpoint counts attention and MLP separately. Transformers pairs them.
            norm = model.model.layers[visit // 2].pre_feedforward_layernorm
            handle = norm.register_forward_pre_hook(self.hook(visit))
            stack.callback(handle.remove)

    def hook(self, visit):
        import torch

        def capture(_module, args):
            count = self.counts.get(visit, 0)
            self.counts[visit] = count + 1
            if count == 0:
                state = args[0]
                if state.dtype != torch.bfloat16 or state.shape != (1, self.positions, WIDTH):
                    raise ValueError(f"unexpected Dory activation geometry at visit {visit}")
                self.frames[visit] = state[0].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()

        return capture

    def advance(self, callback, start, positions):
        self.frames.clear()
        self.counts.clear()
        self.positions = positions
        result = callback()
        if self.counts != dict.fromkeys(VISITS, 2):
            raise ValueError("Dory did not execute both traversals of every selected sublayer")
        return result, (start, positions, [self.frames[visit] for visit in VISITS])


def selected_cases(plan, registration):
    cases_path = plan / "cases.json"
    if sha(cases_path) != read(plan / "plan.json")["cases_sha256"]:
        raise ValueError("original case roster digest differs")
    selected = set(read(registration)["selected_cases"])
    cases = [case for case in read(cases_path) if case["id"] in selected and case["family"] == "boolean_affine"]
    if len(cases) != 2 or {case["variant"] for case in cases} != {"forward", "inverse"}:
        raise ValueError("expected exactly the two unfinished Boolean affine prompts")
    return cases


def score(raw, eos):
    if not raw.endswith(eos):
        raise ValueError("the decoded response omitted EOS")
    _, delimiter, visible = raw.removesuffix(eos).partition("</think>")
    if not delimiter or "<|im_start|>" in visible or "<think>" in visible or "</think>" in visible:
        return None
    return extract_answer(visible.strip())


def export(out, cases, journal, histories, prompts, tokenizer):
    rows = []
    for case in cases:
        key = case["id"]
        ids = histories[key]
        done = bool(ids and ids[-1] == tokenizer.eos_token_id)
        raw = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answer = score(raw, tokenizer.eos_token) if done else None
        rows.append({**case, "prompt_token_ids": prompts[key], "trace_token_ids": ids,
                     "trace_tokens": tokenizer.convert_ids_to_tokens(ids), "raw_generation": raw,
                     "completion_status": "native_eos" if done else "unfinished",
                     "terminal_answer": answer, "oracle_correct": answer in case["answers"] if done else None,
                     "activation_frames": journal.coverage[key], "activation_visits": VISITS,
                     "oracle_label_tokens": training_labels(tokenizer, case)})
    path = out / "traces.jsonl"
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8", newline="\n")
    temp.replace(path)
    complete = sum(row["completion_status"] == "native_eos" for row in rows)
    dump(out / "status.json", {"status": "queue_completed" if complete == len(cases) else "in_progress",
        "by_gym": {"boolean_affine": {"finished": complete, "passed": sum(row["oracle_correct"] is True for row in rows)}},
        "traces_sha256": sha(path), "retention_cases_run": 0, "api_calls": 0})


def run(args):
    import psutil
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    cases = selected_cases(args.plan, args.registration)
    with closing(sqlite3.connect(args.out / ".writer.sqlite3", timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        if not torch.cuda.is_available() or "RTX 5080" not in torch.cuda.get_device_name(0):
            raise ValueError("native Dory requires the RTX 5080")
        if torch.cuda.mem_get_info()[0] < 9 * 2**30 or psutil.virtual_memory().available < 8 * 2**30:
            raise ValueError("insufficient free memory to load native Dory BF16")
        beat(args.monitor, "hashing_dory")
        for name, digest in FILE_HASHES.items():
            path = args.template if name == "chat_template.jinja" else args.snapshot / name
            if sha(path) != digest:
                raise ValueError(f"Dory file digest differs: {name}")
        tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        tokenizer.chat_template = args.template.read_text(encoding="utf-8")
        if tokenizer.eos_token != "<|im_end|>" or tokenizer.eos_token_id is None:
            raise ValueError("unexpected Dory EOS")
        prompts = {case["id"]: tokenizer.apply_chat_template([{"role": "user", "content": case["prompt"]}],
                       add_generation_prompt=True, enable_thinking=True, tokenize=True, return_dict=False)
                   for case in cases}
        torch.set_num_threads(4)
        beat(args.monitor, "loading_dory")
        model = AutoModelForCausalLM.from_pretrained(args.snapshot, local_files_only=True,
                    dtype=torch.bfloat16, attn_implementation="eager", device_map={"": "cuda"}).eval()
        cfg = model.config
        geometry = (cfg.num_hidden_layers, cfg.n_input_layers, cfg.n_recurrent_layers,
                    cfg.n_recurrent_loops, cfg.hidden_size, cfg.recurrent_kv_cache_mode)
        if geometry != (36, 8, 20, 2, WIDTH, "per_loop") or model.device.type != "cuda":
            raise ValueError(f"unexpected native Dory geometry {geometry} or placement {model.device}")
        identity = {"model": MODEL_ID, "revision": REVISION, "source_sha256": sha(Path(__file__)),
                    "cases_sha256": sha(args.plan / "cases.json"), "selection_sha256": sha(args.registration),
                    "file_sha256": FILE_HASHES, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                    "transformers": transformers.__version__, "eos_token_id": tokenizer.eos_token_id,
                    "thinking": True, "loops": 2, "cache": "per_loop", "attention": "eager",
                    "activation_visits": list(VISITS), "capture_site": "Dory pre-MLP residual input, first traversal",
                    "capture_modules": {str(visit): f"model.layers.{visit // 2}.pre_feedforward_layernorm"
                                        for visit in VISITS},
                    "hidden_width": WIDTH, "dtype": "bfloat16", "byte_order": "little",
                    "decode": "greedy full vocabulary to native EOS"}
        identity_path = args.out / "identity.json"
        if identity_path.exists() and read(identity_path) != identity:
            raise ValueError("Dory journal identity changed")
        dump(identity_path, identity)
        with (closing(sqlite3.connect(args.out / "activations.sqlite3")) as connection,
              ExitStack() as stack, torch.inference_mode()):
            journal = DoryJournal(connection, capture=True)
            histories = journal.existing(prompts)
            if any(journal.coverage[key] != len(tokens) or tokenizer.eos_token_id in tokens[:-1]
                   for key, tokens in histories.items()):
                raise ValueError("Dory journal has an invalid terminal token or missing capture frame")
            capture = DoryCapture(model, stack)
            try:
                for case in cases:
                    key = case["id"]
                    history = histories[key]
                    if history and history[-1] == tokenizer.eos_token_id:
                        continue
                    cache = None
                    prompt = prompts[key]
                    input_ids = torch.tensor([prompt], device=model.device)
                    ordinal = 0
                    beat(args.monitor, "dory_prefill", case=key)
                    while True:
                        start = 0 if ordinal == 0 else len(prompt) + ordinal - 1
                        result, frame = capture.advance(
                            lambda: model(input_ids=input_ids, use_cache=True, cache=cache, logits_to_keep=1),
                            start, input_ids.shape[1],
                        )
                        cache = result.cache
                        logits = result.logits[0, -1]
                        if cache is None or logits.numel() != cfg.vocab_size or not torch.isfinite(logits).all():
                            raise ValueError("invalid Dory native cache or full-vocabulary logits")
                        input_ids = logits.argmax().reshape(1, 1)
                        token = int(input_ids.item())
                        if ordinal < len(history):
                            if token != history[ordinal]:
                                raise ValueError(f"Dory replay diverged for {key} at token {ordinal}")
                        else:
                            journal.append(key, history, token, frame)
                        ordinal += 1
                        if ordinal % 16 == 0 or token == tokenizer.eos_token_id:
                            beat(args.monitor, "dory_decode", case=key, cursor=ordinal, saved_tokens=len(history))
                            export(args.out, cases, journal, histories, prompts, tokenizer)
                        if token == tokenizer.eos_token_id:
                            break
                    del cache, result
            finally:
                export(args.out, cases, journal, histories, prompts, tokenizer)
        beat(args.monitor, "queue_completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "template", "plan", "registration", "out", "monitor"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())
