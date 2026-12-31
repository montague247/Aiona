"""In-process Chatterbox Multilingual V3 engine for Aiona TTS."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHATTERBOX_CACHE = REPO_ROOT / "models" / "chatterbox"

CHATTERBOX_SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}


def is_chatterbox_installed() -> bool:
    """Return True if the chatterbox package is importable in the active environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("chatterbox.mtl_tts") is not None
    except Exception:
        return False


def is_chatterbox_v3_cached(cache_dir: Path = DEFAULT_CHATTERBOX_CACHE) -> bool:
    """Return True if the v3 safetensors checkpoint exists under cache_dir."""
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.rglob("t3_mtl23ls_v3.safetensors"))


def parse_chatterbox_voice_spec(voice_spec: str) -> Optional[tuple[str, str]]:
    """Parse 'chatterbox-v3:de' or 'chatterbox:en' -> ('v3', lang_id), else None."""
    spec = voice_spec.strip()
    lower = spec.lower()
    if not lower.startswith("chatterbox"):
        return None

    t3_model = "v3"
    lang = "en"
    if ":" in lower:
        head, tail = lower.split(":", 1)
        if tail.strip():
            lang = tail.strip()
    else:
        head = lower

    if "v2" in head:
        t3_model = "v2"
    elif "v3" in head:
        t3_model = "v3"

    if lang not in CHATTERBOX_SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(CHATTERBOX_SUPPORTED_LANGUAGES.keys()))
        raise ValueError(
            f"Unsupported Chatterbox language '{lang}' in '{voice_spec}'. Supported: [{supported}]."
        )
    return t3_model, lang


def _resolve_device(requested: str) -> str:
    import torch

    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ChatterboxEngine:
    """Thread-safe in-process loader and synthesizer for Chatterbox Multilingual V3."""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CHATTERBOX_CACHE,
        device: str = "auto",
        t3_model: str = "v3",
    ) -> None:
        self.cache_dir = cache_dir
        self.device = device
        self.t3_model = t3_model
        self._lock = threading.Lock()
        self._model: Optional[Any] = None
        self._builtin_conds: Optional[Any] = None
        self._active_device: Optional[str] = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        try:
            from huggingface_hub import snapshot_download
            from chatterbox.mtl_tts import (
                REPO_ID,
                ChatterboxMultilingualTTS,
                _resolve_multilingual_t3_model,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Chatterbox Multilingual V3 is not installed in the active .venv."
            ) from exc

        t3_filename = _resolve_multilingual_t3_model(self.t3_model)
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                cache_dir=str(self.cache_dir.resolve()),
                allow_patterns=[
                    "ve.pt",
                    t3_filename,
                    "s3gen.pt",
                    "grapheme_mtl_merged_expanded_v1.json",
                    "conds.pt",
                    "Cangjie5_TC.json",
                ],
                token=os.getenv("HF_TOKEN"),
            )
        )

        resolved = _resolve_device(self.device)
        try:
            self._model = ChatterboxMultilingualTTS.from_local(
                ckpt_dir,
                device=resolved,
                t3_model=self.t3_model,
            )
            self._active_device = resolved
        except Exception:
            if resolved != "cpu" and self.device == "auto":
                self._model = ChatterboxMultilingualTTS.from_local(
                    ckpt_dir,
                    device="cpu",
                    t3_model=self.t3_model,
                )
                self._active_device = "cpu"
            else:
                raise
        self._builtin_conds = getattr(self._model, "conds", None)
        return self._model

    def synthesize(
        self,
        text: str,
        language_id: str = "en",
        audio_prompt_path: Optional[Path | str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
    ) -> tuple[np.ndarray, int]:
        """Synthesize text directly in-process and return (float32 mono audio, sample_rate)."""
        prompt_str: Optional[str] = None
        if audio_prompt_path and str(audio_prompt_path).strip().lower() not in {"none", "builtin"}:
            prompt_resolved = Path(audio_prompt_path).expanduser().resolve()
            if not prompt_resolved.is_file():
                raise FileNotFoundError(f"Reference audio prompt not found: {prompt_resolved}")
            prompt_str = str(prompt_resolved)

        with self._lock:
            model = self._ensure_model()
            if prompt_str is None and self._builtin_conds is not None:
                model.conds = self._builtin_conds
            wav_tensor = model.generate(
                text=text,
                language_id=language_id.strip().lower(),
                audio_prompt_path=prompt_str,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
            audio = wav_tensor.squeeze(0).detach().cpu().float().numpy().reshape(-1)
            if audio.size > 0:
                peak = float(np.max(np.abs(audio)))
                if peak > 1.0:
                    audio = audio / peak
            return np.ascontiguousarray(audio, dtype=np.float32), int(model.sr)

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._builtin_conds = None
