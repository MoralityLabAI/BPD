"""Self-contained Tinker + local squid5080 utilities for DATA-OGRE-02.

Enforces zero paid API expenditure ($0.00) on `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
"""
from __future__ import annotations

import datetime
import json
import os
import random
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TINKER_KEY_FILE = Path(r"C:\Users\patri\OneDrive\Desktop\tinker.txt.txt")
DEFAULT_INKLING_TOK_DIR = Path(r"D:\models\inkling-2-mini-data-ogre")


def load_tinker_key(key_file: Path = DEFAULT_TINKER_KEY_FILE) -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    if key_file.is_file():
        raw = key_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if "=" in raw:
            raw = raw.split("=", 1)[1].strip()
        os.environ["TINKER_API_KEY"] = raw


def ensure_tinker_imports():
    load_tinker_key()
    import tinker
    from tinker import types
    return tinker, types


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
        return False
    s = f"{type(exc).__name__} {exc}".lower()
    return any(
        tok in s
        for tok in (
            "rate",
            "429",
            "timeout",
            "timed out",
            "temporar",
            "502",
            "503",
            "504",
            "500",
            "connection",
            "reset",
            "overloaded",
            "unavailable",
        )
    )


def call_with_retry(fn, *, label: str = "tinker", max_attempts: int = 8, base_delay: float = 3.0):
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last = exc
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = min(90.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
            print(
                f"[retry {attempt}/{max_attempts}] {label}: {type(exc).__name__}: {exc}; sleeping {delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise last


def check_zero_spend(tinker, model: str = FREE_MODEL) -> dict[str, Any]:
    if model != FREE_MODEL or not model.endswith(":free"):
        raise ValueError(f"Refusing non-free model: {model!r}")
    rc = tinker.RestClient()
    caps = call_with_retry(lambda: rc.get_server_capabilities().result(), label="caps")
    matched = [m for m in caps.supported_models if getattr(m, "model_name", None) == model]
    if not matched or not matched[0].sampleable or not matched[0].trainable:
        raise RuntimeError(f"Free model {model!r} unavailable")
    admin = tinker.AdminClient()
    st = call_with_retry(lambda: admin.get_current_checkpoint_storage_usage().result(), label="storage")
    rate = float(getattr(st, "effective_rate_usd_per_gigabyte_month", -1.0))
    items = getattr(st, "data", []) or []
    est_cost = sum(float(getattr(it, "estimated_monthly_cost_usd", 0.0) or 0.0) for it in items)
    ckpt_count = sum(int(getattr(it, "checkpoint_count", 0) or 0) for it in items)
    if rate != 0.0 or est_cost != 0.0:
        raise RuntimeError(f"Non-zero storage cost: rate={rate}, est={est_cost}")
    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill = call_with_retry(lambda: admin.get_billing_usage(s0, s1).result(), label="billing")
    bill_usd = sum(float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0) for ev in (getattr(bill, "data", []) or []))
    return {
        "model": model,
        "storage_rate_usd_per_gb_month": rate,
        "storage_est_monthly_cost_usd": est_cost,
        "checkpoint_count": ckpt_count,
        "billing_window_cost_usd": bill_usd,
    }


class LocalInklingRenderer:
    """Exact TMLv0 Inkling-2-Mini renderer backed by local HF tokenizer + chat_template.jinja."""

    def __init__(self, tinker_mod, tok_dir: str | Path | None = None):
        from transformers import AutoTokenizer

        tdir = Path(tok_dir or os.getenv("INKLING_TOK_DIR", str(DEFAULT_INKLING_TOK_DIR)))
        if not tdir.is_dir():
            raise RuntimeError(f"Inkling tokenizer directory not found: {tdir}")
        self.tinker = tinker_mod
        self.tok = AutoTokenizer.from_pretrained(str(tdir))
        self.eos_id = int(self.tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        self.eot_id = int(self.tok.convert_tokens_to_ids("<|endoftext|>"))

    def build_generation_prompt(self, messages: list[dict[str, str]], *, effort: float = 0.20):
        rendered = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=float(effort),
        )
        ids = self.tok.encode(rendered, add_special_tokens=True)
        return self.tinker.ModelInput.from_ints(ids)

    def encode_sft_example(
        self,
        messages: list[dict[str, str]],
        assistant_text: str,
        *,
        effort: float = 0.05,
        max_total_tokens: int = 4096,
    ) -> tuple[list[int], list[int]]:
        """Return (prompt_ids, completion_ids) for exact cross-entropy SFT."""
        prompt_rendered = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=float(effort),
        )
        prompt_ids = self.tok.encode(prompt_rendered, add_special_tokens=True)
        # Exact TMLv0 assistant turn: <|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>
        comp_rendered = f"<|message_model|><|content_text|>{assistant_text}<|end_message|><|content_model_end_sampling|>"
        comp_ids = self.tok.encode(comp_rendered, add_special_tokens=False)
        if len(prompt_ids) + len(comp_ids) > max_total_tokens:
            keep_comp = min(len(comp_ids), max(256, max_total_tokens // 2))
            keep_prompt = max_total_tokens - keep_comp
            prompt_ids = prompt_ids[:keep_prompt]
            comp_ids = comp_ids[:keep_comp]
        return prompt_ids, comp_ids

    def get_stop_sequences(self) -> list[int]:
        return [self.eos_id, self.eot_id]

    def parse_response(self, tokens: list[int]) -> tuple[str, int, bool]:
        """Return (assistant_text, thinking_chars, completed)."""
        raw = self.tok.decode(list(tokens), skip_special_tokens=False)
        think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
        thinking_chars = sum(len(tb) for tb in think_blocks)
        msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw, flags=re.DOTALL)
        texts: list[str] = []
        has_output = False
        for blk in msg_blocks:
            if blk.startswith("<|content_thinking|>"):
                continue
            if blk.startswith("<|content_text|>"):
                texts.append(blk[len("<|content_text|>") :])
                has_output = True
            else:
                cleaned = re.sub(r"^<\|content_[^|]+\|>", "", blk)
                texts.append(cleaned)
                has_output = True
        if not has_output and "<|content_text|>" in raw:
            tail = raw.split("<|content_text|>")[-1]
            tail = tail.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
            texts.append(tail)
        elif not has_output and not texts:
            # Fallback if model emitted direct text without <|message_model|> wrapper
            cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", raw, flags=re.DOTALL)
            cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
            if cleaned:
                texts.append(cleaned)
        return "".join(texts).strip(), thinking_chars, has_output


class TinkerModelClient:
    """Uniform generation interface over a Tinker SamplingClient."""

    def __init__(self, sampler, renderer: LocalInklingRenderer, types_mod, name: str, effort: float = 0.15):
        self.sampler = sampler
        self.renderer = renderer
        self.types = types_mod
        self.name = name
        self.effort = effort

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        inp = self.renderer.build_generation_prompt(msgs, effort=self.effort)
        sp = self.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=self.renderer.get_stop_sequences(),
        )
        t0 = time.perf_counter()
        fut = call_with_retry(
            lambda: self.sampler.sample(prompt=inp, num_samples=1, sampling_params=sp),
            label=f"{self.name}_sample",
        )
        resp = fut.result(timeout=300)
        wall_s = time.perf_counter() - t0
        seq = resp.sequences[0]
        text, think_chars, completed = self.renderer.parse_response(seq.tokens)
        return {
            "text": text,
            "thinking_chars": think_chars,
            "completed": completed,
            "prompt_tokens": len(inp.to_ints()),
            "output_tokens": len(seq.tokens),
            "wall_s": round(wall_s, 3),
        }


class OpenAICompatClient:
    """Uniform generation interface over local squid5080 (:18090) OpenAI-compatible server."""

    def __init__(self, base_url: str, model: str, name: str, reasoning_effort: str = "low"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = name
        self.reasoning_effort = reasoning_effort

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        wall_s = time.perf_counter() - t0
        choice = obj["choices"][0]
        msg = choice.get("message", {})
        text = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = obj.get("usage", {})
        return {
            "text": text,
            "thinking_chars": len(reasoning),
            "completed": choice.get("finish_reason") != "length",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "wall_s": round(wall_s, 3),
        }


def export_tinker_adapter(tinker_mod, tc, export_name: str, export_dir: Path, ttl_days: int = 7) -> dict[str, Any]:
    """Export trained LoRA via Tinker 0.41 `save_weights_external` + `get_external_weights_urls`."""
    import hashlib

    export_dir.mkdir(parents=True, exist_ok=True)
    ext = call_with_retry(
        lambda: tc.save_weights_external(export_name, ttl_seconds=ttl_days * 86400).result(timeout=300),
        label="save_weights_external",
    )
    tinker_path = ext.path
    rc = tinker_mod.RestClient()
    urls_res = call_with_retry(
        lambda: rc.get_external_weights_urls(tinker_path).result(timeout=120),
        label="get_external_weights_urls",
    )
    urls_map = getattr(urls_res, "urls", None) or {}
    downloaded: dict[str, Any] = {}
    for fname, url in urls_map.items():
        dst = export_dir / Path(fname).name
        urllib.request.urlretrieve(url, str(dst))
        h = hashlib.sha256()
        with dst.open("rb") as fh:
            for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(blk)
        downloaded[dst.name] = {"bytes": dst.stat().st_size, "sha256": h.hexdigest()}

    st_file = export_dir / "adapter_model.safetensors"
    cfg_file = export_dir / "adapter_config.json"
    if not st_file.exists():
        raise RuntimeError(f"Expected {st_file} after exporting {tinker_path}; got {list(downloaded.keys())}")
    return {
        "exported": True,
        "tinker_uri": tinker_path,
        "export_dir": str(export_dir),
        "adapter_bytes": downloaded["adapter_model.safetensors"]["bytes"],
        "adapter_sha256": downloaded["adapter_model.safetensors"]["sha256"],
        "has_config": cfg_file.exists(),
        "files": downloaded,
    }
