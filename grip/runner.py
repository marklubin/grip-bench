"""
Model runner for GRIP benchmark.

Supports two backends:
- OpenAI-compatible API (vLLM, LM Studio, cloud APIs)
- Ollama native API (properly handles thinking/content separation)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.request import Request, urlopen
from urllib.parse import urlparse


@dataclass
class RunResult:
    """Result from a single model run."""
    output: str          # raw model response text
    model: str
    usage: dict | None   # token usage if available
    prompt_eval_count: int | None = None  # tokens actually prefilled (cache miss)


def run_messages(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    api_key: str = "not-needed",
) -> RunResult:
    """
    Send a chat completion request and return the response.

    Auto-detects Ollama (port 11434) and uses its native API.
    Otherwise uses the OpenAI-compatible endpoint.
    """
    parsed = urlparse(base_url)
    is_ollama = "11434" in str(parsed.port or parsed.netloc)

    if is_ollama:
        return _run_ollama(messages, base_url=base_url, model=model,
                           temperature=temperature, max_tokens=max_tokens)
    else:
        return _run_openai(messages, base_url=base_url, model=model,
                           temperature=temperature, max_tokens=max_tokens,
                           api_key=api_key)


def _run_ollama(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> RunResult:
    """Use Ollama's native API which properly separates content/thinking."""
    # Ollama native endpoint is /api/chat on the base host
    parsed = urlparse(base_url)
    host = f"{parsed.scheme}://{parsed.hostname}:{parsed.port or 11434}"
    url = f"{host}/api/chat"

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        # think: True allows reasoning, but we cap total tokens with num_predict
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req) as resp:
        data = json.loads(resp.read())

    content = data["message"].get("content", "")

    # If thinking consumed all tokens and content is empty, extract from thinking
    if not content.strip() and data["message"].get("thinking"):
        content = data["message"]["thinking"]

    prompt_eval_count = data.get("prompt_eval_count")
    usage = None
    if prompt_eval_count is not None:
        usage = {
            "prompt_tokens": prompt_eval_count,
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": prompt_eval_count + data.get("eval_count", 0),
        }

    return RunResult(
        output=content,
        model=data.get("model", model),
        usage=usage,
        prompt_eval_count=prompt_eval_count,
    )


def _run_openai(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> RunResult:
    """Use OpenAI-compatible chat completions API."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    choice = response.choices[0]
    usage = None
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

    return RunResult(
        output=choice.message.content or "",
        model=response.model,
        usage=usage,
    )
