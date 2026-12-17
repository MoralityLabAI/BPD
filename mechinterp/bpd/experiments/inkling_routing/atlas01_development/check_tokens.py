"""Verify the frozen partitions with Thinking Machines' local Mini tokenizer."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch  # noqa: F401 - load libtorch before tml-renderers' extension
from tml_renderers.tokenizers import H200kBaseChatTokenizer


def main():
    tokenizer = H200kBaseChatTokenizer()
    encode = tokenizer.encode_ordinary
    report = {"model": "thinkingmachines/Inkling-2-Mini", "tokenizer": "H200kBaseChatTokenizer",
              "tml_renderers": version("tml-renderers"), "partitions": {}}
    seen = set()
    for name in ("calibration", "evaluation"):
        raw = Path(__file__).with_name(f"{name}.jsonl").read_bytes()
        rows = []
        for line in raw.decode().splitlines():
            task = json.loads(line)
            prompt = task["prompt"]
            keys = {task["root_id"], task["family_id"], prompt}
            if task["phase"] != "development" or keys & seen:
                raise ValueError("expected disjoint development roots, families and prompts")
            seen.update(keys)
            prompt_tokens = list(encode(prompt))
            correct, distractor = [list(encode(task[key])) for key in ("correct", "distractor")]
            if not (2 <= len(prompt_tokens) <= 192 and len(correct) == len(distractor) == 1
                    and correct != distractor and all(
                        list(encode(prompt + task[key])) == prompt_tokens + tokens
                        for key, tokens in (("correct", correct), ("distractor", distractor)))):
                raise ValueError(f"invalid contextual single-token answer for {task['root_id']}")
            rows.append({"root_id": task["root_id"], "prompt_token_ids": prompt_tokens,
                         "correct_token_id": correct[0], "distractor_token_id": distractor[0]})
        report["partitions"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "roots": rows}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
