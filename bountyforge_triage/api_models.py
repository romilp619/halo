"""Chat with hosted models over their OpenAI-compatible APIs: the labellers and the big-model baselines."""

import json
import os
import time
import urllib.error
import urllib.request

from prompt import messages

PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1/chat/completions", "BASETEN_API_KEY"),
    "meta": ("https://api.meta.ai/v1/chat/completions", "META_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


def chat(provider: str, model: str, finding: dict, attempts: int = 8, max_tokens: int = 4096) -> str:
    """The model's reply to the triage prompt for one finding; an 'error: ...' string once retries run out."""
    url, key_env = PROVIDERS[provider]
    body = json.dumps({"model": model, "messages": messages(finding), "temperature": 0, "max_tokens": max_tokens}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Authorization": f"Bearer {os.environ[key_env]}", "Content-Type": "application/json"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                content = json.loads(response.read())["choices"][0]["message"]["content"] or ""
            # Mistral's reasoning models return a list of parts; the answer is the text parts, not the thinking.
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            return content
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            if attempt == attempts - 1:
                return f"error: {exc}"
            time.sleep(min(60, 3 * 2**attempt))  # rate limits (429) clear within a minute
    return ""
