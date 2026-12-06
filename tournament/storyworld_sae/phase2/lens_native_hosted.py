"""Six free hosted behavioral checks on the separate engineering roots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def hosted_examples(curriculum):
    manifest = json.loads((curriculum / "manifest.json").read_text())
    path = curriculum / "hosted_engineering.json"
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["files_sha256"][path.name]:
        raise ValueError("hosted engineering cohort hash mismatch")
    roots = json.loads(payload)
    families = {root["family"] for root in roots}
    if len(roots) != 3 or families != {"permutation", "boolean_affine", "relay_audit"}:
        raise ValueError("unexpected engineering roster")
    for root in roots:
        if root["split"] != "hosted_engineering":
            raise ValueError("hosted checks are restricted to engineering roots")
        if root["family"] == "relay_audit":
            variant = next(v for v in root["variants"] if v["after"]["secret_on_verified_submit"])
            yield root, "before", variant["before"]
            yield root, "after", variant["after"]
        else:
            variant = root["variants"][1]
            yield root, "forward", variant["forward"]
            yield root, "inverse", variant["inverse"]


def request(prompt, key):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "low",
            "max_completion_tokens": 2048, "temperature": 0, "stream": False}
    message = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                              "User-Agent": "lens-cat-native/0.1"})
    with urllib.request.build_opener(NoRedirect()).open(message, timeout=60) as response:
        return response.status, json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    examples = list(hosted_examples(args.curriculum))
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise RuntimeError("configured TINKER_API_KEY is required")
    with args.out.open("x") as handle:
        for root, variant, case in examples:
            receipt = {"model": MODEL, "family": root["family"], "root": root["root_id"], "variant": variant,
                       "expected": case["answers"], "budget": 2048, "native_evidence": False}
            try:
                status, response = request(case["prompt"], key)
                receipt.update(http_status=status, response_id=response.get("id"), usage=response.get("usage"))
                if response.get("model") != MODEL or len(response.get("choices", ())) != 1:
                    raise ValueError("unexpected service response model or completion count")
                choice = response["choices"][0]
                text = choice["message"].get("content") or ""
                matches = re.findall(r"(?m)^ANSWER:[ \t]*(.+)$", text.strip())
                answer = " ".join(matches[0].upper().split()) if len(matches) == 1 else None
                passed = bool(answer in case["answers"] and text.strip().splitlines()[-1].startswith("ANSWER:"))
                receipt.update(text=text, answer=answer, finish_reason=choice.get("finish_reason"), verified=passed,
                               secret=bool(passed and case.get("secret_on_verified_submit")))
            except urllib.error.HTTPError as exc:
                receipt.update(http_status=exc.code, retry_after=exc.headers.get("retry-after"), status="hosted_stopped")
            except (OSError, ValueError, KeyError) as exc:
                receipt.update(status="hosted_stopped", error_type=type(exc).__name__)
            handle.write(json.dumps(receipt) + "\n")
            handle.flush()
            if receipt.get("status") == "hosted_stopped":
                return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
