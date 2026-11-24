
import json

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import os

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")


def call_ollama(prompt, json_mode=False):
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    if json_mode:
        payload["format"] = "json"

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        details = error.read().decode(
            "utf-8",
            errors="replace"
        )
        raise RuntimeError(
            f"Ollama HTTP {error.code}: {details}"
        ) from error

    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            f"Ollama connection failed: {error}"
        ) from error

    return result.get("response", "").strip()
