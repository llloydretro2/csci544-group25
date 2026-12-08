"""Minimal client for an Ollama server (here: Haosen's Windows PC with an RTX 4070 Ti, on the home LAN).

Greedy decoding, fixed seed and a fixed context length, so runs are repeatable and comparable with the
vLLM (CARC) and MLX (Mac) runs that use the same prompts from pilot_v2.py.

    from llm_ollama import Ollama
    llm = Ollama("http://192.168.1.23:11434", "qwen2.5:7b-instruct-q8_0")
    replies = llm.batch([[{"role": "system", ...}, {"role": "user", ...}], ...], max_tokens=8)

Only the standard library is used, so this runs in any Python 3.
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class Ollama:
    def __init__(self, host, model, num_ctx=2048, seed=0, workers=4, timeout=300):
        self.url = host.rstrip("/") + "/api/chat"
        self.host, self.model = host.rstrip("/"), model
        self.num_ctx, self.seed, self.workers, self.timeout = num_ctx, seed, workers, timeout
        self.usage = {"prompt": 0, "completion": 0, "calls": 0, "max_prompt": 0}

    def ping(self):
        with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as r:
            return [m["name"] for m in json.load(r)["models"]]

    def chat(self, messages, max_tokens=8, retries=3):
        return self.chat_usage(messages, max_tokens, retries)[0]

    def chat_usage(self, messages, max_tokens=8, retries=3, fmt=None, temperature=0, seed=None):
        """Like chat(), but returns (reply, prompt tokens evaluated, completion tokens).
        fmt: optional JSON schema; Ollama then constrains the reply to match it (structured outputs).
        temperature / seed: override the greedy default for one call (independent samples: temperature 1, seeds 1, 2, 3)."""
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature, "seed": self.seed if seed is None else seed,
                               "num_ctx": self.num_ctx, "num_predict": max_tokens}}
        if fmt is not None:
            payload["format"] = fmt
        body = json.dumps(payload).encode()
        for attempt in range(retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                p, c = out.get("prompt_eval_count", 0), out.get("eval_count", 0)
                self.usage["prompt"] += p
                self.usage["completion"] += c
                self.usage["calls"] += 1
                self.usage["max_prompt"] = max(self.usage["max_prompt"], p)
                return out["message"]["content"].strip(), p, c
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))

    def batch(self, conversations, max_tokens=8):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda m: self.chat(m, max_tokens), conversations))
