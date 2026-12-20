"""
omni_vision.py
==============
Backend-only multimodal (image + video) client for NVIDIA's hosted
Nemotron 3 Nano Omni reasoning model.

This model is an internal implementation detail: it is never listed in any
model picker, never returned in an API response, and never named in text
that is shown to (or could be echoed back to) the user. Callers get plain
text back, or None when the model is unavailable, and are expected to fall
back to whatever they used before.

Hosted API facts this module relies on (docs.api.nvidia.com / NIM VLM docs):
  * POST https://integrate.api.nvidia.com/v1/chat/completions, Bearer key.
  * Media goes in user-message content parts: {"type": "image_url", ...} and
    {"type": "video_url", ...}, each holding a `url` that may be a base64
    data URI.
  * Video: MP4, up to ~2 minutes.
  * Thinking is on by default; `chat_template_kwargs.enable_thinking=false`
    turns it off. With thinking on, the answer arrives in `content` and the
    chain of thought in a separate `reasoning` field, and `content` can be
    empty if max_tokens is too low.
"""

import os
import re
import asyncio
import base64
from typing import Any, Dict, Optional

import httpx

OMNI_MODEL = os.getenv("NVIDIA_OMNI_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
# Optional backup vision models for images, tried in order if the main model fails.
# Empty by default: only nvidia/nemotron-3-nano-omni-30b-a3b-reasoning is used.
OMNI_FALLBACK_MODELS = [m.strip() for m in os.getenv("NVIDIA_VISION_FALLBACK_MODELS", "").split(",") if m.strip()]
OMNI_URL = os.getenv("NVIDIA_OMNI_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
_NVCF_STATUS_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/"

# Raw-bytes ceiling for inline video. base64 inflates by ~33%, and NVIDIA does
# not document an inline-payload limit for the hosted endpoint, so this is a
# conservative, tunable guard rather than a documented number.
OMNI_VIDEO_MAX_BYTES = int(os.getenv("NVIDIA_OMNI_VIDEO_MAX_BYTES", str(18 * 1024 * 1024)))

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_client: Optional[httpx.AsyncClient] = None


def _api_key() -> Optional[str]:
    key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    return None if key.lower() in ("", "demo") else key


def is_configured() -> bool:
    return _api_key() is not None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0))
    return _client


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def build_media_part(kind: str, data: bytes, mime: str) -> Dict[str, Any]:
    if kind == "video":
        return {"type": "video_url", "video_url": {"url": _data_uri(data, mime or "video/mp4")}}
    return {"type": "image_url", "image_url": {"url": _data_uri(data, mime or "image/jpeg")}}


def build_payload(prompt: str, media_part: Dict[str, Any], *, thinking: bool, max_tokens: int,
                  with_extras: bool = True, model: Optional[str] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model or OMNI_MODEL,
        "messages": [{"role": "user", "content": [media_part, {"type": "text", "text": prompt}]}],
        "max_tokens": max_tokens,
        "temperature": 0.6 if thinking else 0.2,
        "top_p": 0.95,
        "stream": False,
    }
    if with_extras:
        # NVIDIA documents both controls inside chat_template_kwargs.
        if thinking:
            payload["chat_template_kwargs"] = {
                "enable_thinking": True,
                "reasoning_budget": int(os.getenv("NVIDIA_OMNI_REASONING_BUDGET", "4096")),
            }
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def extract_answer(body: Dict[str, Any]) -> Optional[str]:
    """Final answer text only — never the reasoning trace."""
    try:
        message = (body.get("choices") or [{}])[0].get("message") or {}
    except Exception:
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = _THINK_BLOCK_RE.sub("", content or "")
    # A truncated, unterminated <think> block means no usable answer.
    if "<think>" in text.lower():
        return None
    text = text.strip()
    return text or None


async def _poll_pending(request_id: str, headers: Dict[str, str], deadline: float) -> Optional[Dict[str, Any]]:
    """Hosted NVIDIA endpoints answer 202 + NVCF-REQID for slow jobs (long
    videos). Poll until the job completes or the deadline passes."""
    client = _get_client()
    loop = asyncio.get_running_loop()
    while loop.time() < deadline:
        await asyncio.sleep(2.0)
        resp = await client.get(_NVCF_STATUS_URL + request_id, headers=headers)
        if resp.status_code == 202:
            continue
        if resp.status_code == 200:
            return resp.json()
        resp.raise_for_status()
    return None


_RETRY_DELAYS = (2.0, 4.0, 8.0, 12.0)   # seconds between retries on 429/5xx


async def _post(payload: Dict[str, Any], timeout: float) -> Optional[Dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    client = _get_client()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    for attempt in range(len(_RETRY_DELAYS) + 1):
        resp = await client.post(OMNI_URL, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 202:
            req_id = resp.headers.get("NVCF-REQID") or resp.headers.get("nvcf-reqid")
            return await _poll_pending(req_id, headers, deadline) if req_id else None
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < len(_RETRY_DELAYS):
            # NVIDIA's gateway has transient outages (e.g. a 503 "content safety
            # screening is temporarily unavailable"); wait them out patiently.
            await asyncio.sleep(_RETRY_DELAYS[attempt])
            continue
        resp.raise_for_status()
        return resp.json()
    return None


async def _ask(model: str, prompt: str, media: Dict[str, Any], *, thinking: bool,
               max_tokens: int, timeout: float) -> Optional[str]:
    try:
        body = await _post(build_payload(prompt, media, thinking=thinking, max_tokens=max_tokens, model=model), timeout)
    except httpx.HTTPStatusError as exc:
        # The optional reasoning controls are the only non-standard fields;
        # if the endpoint rejects them, retry once with a plain request.
        if exc.response.status_code not in (400, 422):
            raise
        body = await _post(
            build_payload(prompt, media, thinking=thinking, max_tokens=max_tokens, with_extras=False, model=model),
            timeout,
        )
    return extract_answer(body or {})


async def analyze(data: bytes, kind: str, mime: str, prompt: str, *, thinking: bool = False,
                  max_tokens: int = 2048, timeout: float = 90.0, label: str = "") -> Optional[str]:
    """Run the multimodal model over one image/video. Returns the answer text,
    or None on any failure (callers fall back). Never raises. Images fall back
    to the configured backup vision model(s) if the main one fails."""
    if not is_configured():
        return None
    if kind == "video" and len(data) > OMNI_VIDEO_MAX_BYTES:
        print(f"[omni_vision] {label or 'video'} is {len(data)} bytes, over the "
              f"{OMNI_VIDEO_MAX_BYTES}-byte inline limit; skipping.")
        return None
    if thinking:
        # Leave room for the answer after the reasoning budget is spent.
        max_tokens = max(max_tokens, int(os.getenv("NVIDIA_OMNI_REASONING_BUDGET", "4096")) + 2048)
    media = build_media_part(kind, data, mime)
    models = [OMNI_MODEL]
    if kind != "video":
        models += [m for m in OMNI_FALLBACK_MODELS if m != OMNI_MODEL]
    for model in models:
        try:
            text = await _ask(model, prompt, media, thinking=thinking, max_tokens=max_tokens, timeout=timeout)
            if text:
                return text
            print(f"[omni_vision] {model} returned no usable answer for {label or kind}.")
        except Exception as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError):
                # NVIDIA explains the failure (no access to model, bad payload,
                # rate limit) in the response body, which str(exc) omits.
                detail = f" | HTTP {exc.response.status_code}: {exc.response.text[:500]}"
                if exc.response.status_code in (401, 403):
                    print(f"[omni_vision] analysis failed for {label or kind}: {exc.__class__.__name__}: {exc}{detail}")
                    return None  # a bad key fails identically on every model
            print(f"[omni_vision] analysis failed for {label or kind} with {model}: {exc.__class__.__name__}: {exc}{detail}")
    return None
