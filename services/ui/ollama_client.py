"""Local Ollama HTTP client with model discovery and TTS-clean response parsing."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Optional

import requests

from tts.speak import clean_text_for_speech

_THINK_CAPTURE_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class OllamaStatus:
    """Health and installed-model snapshot for local Ollama."""

    reachable: bool
    models: list[str]
    error: Optional[str] = None


@dataclass(frozen=True)
class OllamaReply:
    """Chat completion returned by local Ollama."""

    model: str
    content: str
    speakable_text: str
    thinking_text: str
    duration_ms: int


class OllamaClient:
    """REST client for talking to a local Ollama server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def get_status(self) -> OllamaStatus:
        """Query /api/tags to verify Ollama availability and installed models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=4.0)
            resp.raise_for_status()
            payload = resp.json()
            models = [
                str(entry["name"])
                for entry in payload.get("models", [])
                if isinstance(entry, dict) and entry.get("name")
            ]
            return OllamaStatus(reachable=True, models=models)
        except Exception as exc:
            return OllamaStatus(reachable=False, models=[], error=str(exc))

    def resolve_model(self, preferred_model: str) -> str:
        """Use preferred_model if installed on Ollama, else fall back to first available."""
        status = self.get_status()
        if not status.reachable or not status.models:
            return preferred_model
        if preferred_model in status.models:
            return preferred_model
        return status.models[0]

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        strip_thinking_for_tts: bool = True,
    ) -> OllamaReply:
        """Send chat history to /api/chat and parse display and speakable text."""
        payload_messages: list[dict[str, str]] = []
        if system_prompt:
            payload_messages.append({"role": "system", "content": system_prompt})
        payload_messages.extend(messages)

        started = time.monotonic()
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": payload_messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed_ms = int(round((time.monotonic() - started) * 1000))

        message_obj = data.get("message") or {}
        raw_content = str(message_obj.get("content") or "").strip()
        explicit_thinking = str(message_obj.get("thinking") or "").strip()

        extracted_thinks = [m.strip() for m in _THINK_CAPTURE_RE.findall(raw_content) if m.strip()]
        if explicit_thinking:
            extracted_thinks.insert(0, explicit_thinking)
        thinking_text = "\n\n".join(extracted_thinks)

        visible_content = _THINK_CAPTURE_RE.sub("", raw_content).strip()
        speakable = clean_text_for_speech(
            visible_content or raw_content,
            strip_thinking=strip_thinking_for_tts,
        )

        return OllamaReply(
            model=str(data.get("model") or model),
            content=visible_content or raw_content,
            speakable_text=speakable,
            thinking_text=thinking_text,
            duration_ms=elapsed_ms,
        )
