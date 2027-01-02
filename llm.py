"""Every LLM call goes through this file: Groq when a key is set, local Ollama otherwise."""

import base64
from dataclasses import dataclass
from functools import lru_cache

import ollama
from groq import Groq

from config import ANSWER_MODEL, GROQ_API_KEY, LOCAL_MODEL, VISION_MODEL

LLM_NAME = f"groq/{ANSWER_MODEL}" if GROQ_API_KEY else f"ollama/{LOCAL_MODEL}"

IMAGE_PROMPT = """This picture is from an Indian IPO prospectus.
If it holds no information (logo, signature, decoration, plain photograph), reply exactly: NO_DATA
If it is a scanned page, transcribe the text.
Otherwise write, in under 250 words:
1. One sentence saying what the chart or diagram shows, including units and period.
2. Every label with its value, copied exactly. Do not estimate values that are not printed.
   Match each bar or point to the axis label directly below it; some periods may have no bar.
3. For a diagram, which items belong under which."""


@dataclass
class Reply:
    text: str
    tokens: int


@lru_cache(maxsize=1)
def groq_client() -> Groq:
    # The SDK waits and retries by itself on rate limits (429) and server errors.
    return Groq(api_key=GROQ_API_KEY, max_retries=6, timeout=60)


def chat(messages: list[dict], model: str = ANSWER_MODEL, json_mode: bool = False,
         max_tokens: int | None = None) -> Reply:
    """Send chat messages and return the reply. json_mode forces a valid JSON reply.
    max_tokens limits the output, including hidden reasoning (None = Groq's default)."""
    if GROQ_API_KEY:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        if max_tokens:
            extra["max_completion_tokens"] = max_tokens
        r = groq_client().chat.completions.create(
            model=model, messages=messages, temperature=0, **extra)
        return Reply((r.choices[0].message.content or "").strip(), r.usage.total_tokens)

    r = ollama.chat(model=LOCAL_MODEL, messages=messages, format="json" if json_mode else None,
                    options={"temperature": 0, "num_ctx": 8192})
    return Reply(r["message"]["content"].strip(), (r["prompt_eval_count"] or 0) + (r["eval_count"] or 0))


def describe_picture(png: bytes) -> str:
    """Return a text description of an image, or "NO_DATA" if it holds no information."""
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    r = groq_client().chat.completions.create(
        model=VISION_MODEL, temperature=0, max_completion_tokens=900, reasoning_effort="none",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": IMAGE_PROMPT},
            {"type": "image_url", "image_url": {"url": url}},
        ]}])
    return (r.choices[0].message.content or "").strip()
