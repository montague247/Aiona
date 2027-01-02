"""Local and cloud Speech-to-Text engines powered by sherpa-onnx (Whisper, Qwen3-ASR, Parakeet TDT), OpenAI, and Gemini."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import tarfile
import threading
import time
from typing import Optional
import wave

from huggingface_hub import hf_hub_download
import numpy as np
import requests
import sherpa_onnx

from speaker.common import SAMPLE_RATE, download_file

ASR_RELEASE_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

STT_MODELS: dict[str, str] = {
    "whisper-tiny": "sherpa-onnx-whisper-tiny.tar.bz2",
    "whisper-base": "sherpa-onnx-whisper-base.tar.bz2",
    "whisper-small": "sherpa-onnx-whisper-small.tar.bz2",
    "whisper-turbo": "sherpa-onnx-whisper-turbo.tar.bz2",
    "whisper-large-v3": "sherpa-onnx-whisper-large-v3.tar.bz2",
    "whisper-tiny.en": "sherpa-onnx-whisper-tiny.en.tar.bz2",
    "whisper-base.en": "sherpa-onnx-whisper-base.en.tar.bz2",
}

QWEN3_ASR_ARCHIVE_MODELS: dict[str, str] = {
    "qwen3-asr": "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
    "qwen3-asr-0.6b": "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
    "qwen3-asr-0.6b-int8": "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
}

QWEN3_ASR_HF_REPOS: dict[str, tuple[str, str]] = {
    "qwen3-asr-1.7b": ("ilmina/qwen3-asr-1.7b-sherpa-onnx", "sherpa-onnx-qwen3-asr-1.7b-int8"),
    "qwen3-asr-1.7b-int8": ("ilmina/qwen3-asr-1.7b-sherpa-onnx", "sherpa-onnx-qwen3-asr-1.7b-int8"),
}

_QWEN3_ASR_HF_FILES: tuple[str, ...] = (
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
)
_QWEN3_ASR_PREFIXES: tuple[str, ...] = (
    "sherpa_onnx:",
    "sherpa_onnx/",
    "sherpa-onnx:",
    "sherpa-onnx/",
    "qwen:",
    "qwen/",
)

PARAKEET_TDT_MODELS: dict[str, str] = {
    "parakeet-tdt": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    "parakeet-tdt-0.6b-v3": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    "parakeet-tdt-0.6b-v3-int8": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    "parakeet-tdt-0.6b-v2": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    "parakeet-tdt-0.6b-v2-int8": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    "parakeet-tdt-0.6b-v2-fp16": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16.tar.bz2",
    "parakeet-tdt-110m": "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2",
    "parakeet-tdt-110m-int8": "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2",
}
_PARAKEET_PREFIXES: tuple[str, ...] = (
    "sherpa_onnx:",
    "sherpa_onnx/",
    "sherpa-onnx:",
    "sherpa-onnx/",
    "nvidia:",
    "nvidia/",
    "nemo:",
    "nemo/",
)

_LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "german": "de",
    "deutsch": "de",
    "english": "en",
    "englisch": "en",
    "french": "fr",
    "français": "fr",
    "spanish": "es",
    "español": "es",
    "italian": "it",
    "portuguese": "pt",
    "dutch": "nl",
    "polish": "pl",
    "japanese": "ja",
    "chinese": "zh",
    "mandarin": "zh",
    "korean": "ko",
}

OPENAI_STT_MODELS: tuple[str, ...] = (
    "gpt-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "whisper-1",
)
_OPENAI_STT_MODEL_SET = set(OPENAI_STT_MODELS)

GEMINI_STT_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-transcribe-1",
)
_GEMINI_STT_MODEL_SET = set(GEMINI_STT_MODELS)
_GEMINI_PREFIXES: tuple[str, ...] = (
    "google_gemini:",
    "google_gemini/",
    "google:",
    "google/",
    "gemini:",
    "gemini/",
)


def is_openai_stt_model(model_id: str) -> bool:
    """Return True when model_id selects an OpenAI cloud Audio Transcriptions model."""
    raw = (model_id or "").strip().lower()
    if raw.startswith(("openai:", "openai/")):
        return True
    return raw in _OPENAI_STT_MODEL_SET


def is_gemini_stt_model(model_id: str) -> bool:
    """Return True when model_id selects a Google Gemini audio transcription model."""
    raw = (model_id or "").strip().lower()
    if raw.startswith(_GEMINI_PREFIXES) or raw.startswith("gemini-"):
        return True
    return raw in _GEMINI_STT_MODEL_SET


def normalize_openai_stt_model(model_id: str) -> str:
    """Strip optional provider prefix and normalize an OpenAI STT model identifier."""
    raw = (model_id or "").strip()
    lower = raw.lower()
    if lower.startswith("openai:"):
        return raw[7:].strip() or "gpt-transcribe"
    if lower.startswith("openai/"):
        return raw[7:].strip() or "gpt-transcribe"
    return raw or "gpt-transcribe"


def normalize_gemini_stt_model(model_id: str) -> str:
    """Strip optional provider prefix and normalize a Google Gemini STT model identifier."""
    raw = (model_id or "").strip()
    lower = raw.lower()
    for prefix in _GEMINI_PREFIXES:
        if lower.startswith(prefix):
            return raw[len(prefix) :].strip() or "gemini-2.5-flash"
    return raw or "gemini-2.5-flash"


def is_qwen3_asr_model(model_id: str) -> bool:
    """Return True when model_id selects a sherpa-onnx Qwen3-ASR local model or directory."""
    raw = (model_id or "").strip()
    if not raw:
        return False
    lower = normalize_qwen3_asr_model(raw).lower()
    if lower in QWEN3_ASR_ARCHIVE_MODELS or lower in QWEN3_ASR_HF_REPOS:
        return True
    if "qwen3-asr" in lower:
        return True
    candidate = Path(raw).expanduser()
    return candidate.is_dir() and (candidate / "conv_frontend.onnx").is_file()


def normalize_qwen3_asr_model(model_id: str) -> str:
    """Strip optional provider prefix and normalize a Qwen3-ASR model identifier."""
    raw = (model_id or "").strip()
    lower = raw.lower()
    for prefix in _QWEN3_ASR_PREFIXES:
        if lower.startswith(prefix):
            return raw[len(prefix) :].strip() or "qwen3-asr-0.6b"
    return raw or "qwen3-asr-0.6b"


def is_parakeet_tdt_model(model_id: str) -> bool:
    """Return True when model_id selects a sherpa-onnx NVIDIA NeMo Parakeet TDT model or directory."""
    raw = (model_id or "").strip()
    if not raw:
        return False
    lower = normalize_parakeet_tdt_model(raw).lower()
    if lower in PARAKEET_TDT_MODELS or "parakeet-tdt" in lower or "parakeet_tdt" in lower:
        return True
    candidate = Path(raw).expanduser()
    return (
        candidate.is_dir()
        and any(candidate.rglob("*joiner*.onnx"))
        and "parakeet" in candidate.name.lower()
    )


def normalize_parakeet_tdt_model(model_id: str) -> str:
    """Strip optional provider prefix and normalize a Parakeet TDT model identifier."""
    raw = (model_id or "").strip()
    lower = raw.lower()
    for prefix in _PARAKEET_PREFIXES:
        if lower.startswith(prefix):
            return raw[len(prefix) :].strip() or "parakeet-tdt-0.6b-v3"
    return raw or "parakeet-tdt-0.6b-v3"


def list_supported_stt_models() -> list[str]:
    """Return all supported local sherpa-onnx (Whisper, Qwen3-ASR, Parakeet TDT), OpenAI, and Gemini STT model IDs."""
    return [
        *STT_MODELS.keys(),
        "qwen3-asr-0.6b",
        "qwen3-asr-1.7b",
        "parakeet-tdt-0.6b-v3",
        "parakeet-tdt-0.6b-v2",
        "parakeet-tdt-110m",
        *OPENAI_STT_MODELS,
        *GEMINI_STT_MODELS,
    ]


def encode_pcm16_wav_bytes(samples_16k: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode 1-D float32 or int16 mono audio samples into an in-memory WAV payload."""
    arr = np.asarray(samples_16k).reshape(-1)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    else:
        pcm16 = np.asarray(arr, dtype=np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@dataclass(frozen=True)
class SttResult:
    """Result of transcribing an audio segment."""

    text: str
    language: str
    audio_duration_sec: float
    inference_ms: int


def _pick_model_file(model_dir: Path, pattern_int8: str, pattern_full: str) -> Path:
    matches = sorted(model_dir.rglob(pattern_int8)) or sorted(model_dir.rglob(pattern_full))
    if not matches:
        raise FileNotFoundError(
            f"Missing '{pattern_int8}' or '{pattern_full}' in extracted STT directory: {model_dir}"
        )
    return matches[0]


def _download_and_extract_asr_archive(
    archive_name: str,
    models_dir: Path,
    ready_glob: str,
) -> Path:
    extracted_name = archive_name.removesuffix(".tar.bz2")
    target_dir = models_dir / extracted_name
    if target_dir.is_dir() and any(target_dir.rglob(ready_glob)):
        return target_dir

    models_dir.mkdir(parents=True, exist_ok=True)
    archive_path = models_dir / archive_name
    if not archive_path.is_file():
        download_file(f"{ASR_RELEASE_BASE_URL}/{archive_name}", archive_path, label=archive_name)

    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(path=models_dir, filter="data")

    if archive_path.is_file():
        archive_path.unlink()

    if not target_dir.is_dir():
        raise FileNotFoundError(f"Expected extracted ASR folder '{target_dir}' after extraction.")
    return target_dir


def _normalize_detected_language(
    raw_lang: str,
    text: str,
    fallback: str,
    language_candidates: str,
) -> str:
    cleaned = (raw_lang or "").strip().lower().replace("_", "-")
    if cleaned in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[cleaned]
    if "-" in cleaned and len(cleaned.split("-")[0]) == 2:
        return cleaned.split("-")[0]
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned

    if fallback:
        fb_norm = fallback.strip().lower().replace("_", "-")
        if fb_norm in _LANGUAGE_NAME_TO_CODE:
            return _LANGUAGE_NAME_TO_CODE[fb_norm]
        if fb_norm:
            return fb_norm.split("-")[0]

    lowered_text = (text or "").lower()
    if any(ch in lowered_text for ch in ("ä", "ö", "ü", "ß")):
        return "de"

    first_candidate = next(
        (c.strip().lower() for c in (language_candidates or "").split(",") if c.strip()),
        "",
    )
    return first_candidate or "en"


def ensure_whisper_model_dir(model_id: str, models_dir: Path) -> Path:
    """Ensure the specified sherpa-onnx Whisper archive is downloaded and extracted."""
    spec = model_id.strip() or "whisper-large-v3"
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    archive_name = STT_MODELS.get(spec)
    if archive_name is None:
        valid = ", ".join(STT_MODELS.keys())
        raise ValueError(f"Unknown STT model '{spec}'. Choose one of [{valid}] or a directory path.")

    return _download_and_extract_asr_archive(archive_name, models_dir, ready_glob="*-tokens.txt")


def ensure_qwen3_asr_model_dir(model_id: str, models_dir: Path) -> Path:
    """Ensure the specified sherpa-onnx Qwen3-ASR ONNX bundle is downloaded and ready."""
    spec = normalize_qwen3_asr_model(model_id)
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    lower = spec.lower()
    archive_name = QWEN3_ASR_ARCHIVE_MODELS.get(lower)
    if archive_name is not None:
        return _download_and_extract_asr_archive(archive_name, models_dir, ready_glob="conv_frontend.onnx")

    repo_spec = QWEN3_ASR_HF_REPOS.get(lower)
    if repo_spec is None and "/" in spec:
        folder_name = spec.split("/")[-1]
        repo_spec = (spec, folder_name)

    if repo_spec is None:
        valid = ", ".join(["qwen3-asr-0.6b", "qwen3-asr-1.7b"])
        raise ValueError(f"Unknown Qwen3-ASR model '{model_id}'. Choose [{valid}], a HF repo ID, or a directory path.")

    repo_id, folder_name = repo_spec
    target_dir = models_dir / folder_name
    if (target_dir / "conv_frontend.onnx").is_file() and (
        (target_dir / "tokenizer" / "vocab.json").is_file() or (target_dir / "vocab.json").is_file()
    ):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_file in _QWEN3_ASR_HF_FILES:
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_file,
            local_dir=str(target_dir),
        )
    return target_dir


def ensure_parakeet_tdt_model_dir(model_id: str, models_dir: Path) -> Path:
    """Ensure the specified sherpa-onnx NVIDIA NeMo Parakeet TDT archive is downloaded and extracted."""
    spec = normalize_parakeet_tdt_model(model_id)
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    archive_name = PARAKEET_TDT_MODELS.get(spec.lower())
    if archive_name is None:
        valid = ", ".join(["parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v2", "parakeet-tdt-110m"])
        raise ValueError(f"Unknown Parakeet TDT model '{model_id}'. Choose one of [{valid}] or a directory path.")

    return _download_and_extract_asr_archive(archive_name, models_dir, ready_glob="*tokens.txt")


class _BaseSherpaOfflineSttEngine:
    """Shared thread-safe offline decoding lifecycle for sherpa_onnx recognizers."""

    def __init__(
        self,
        model_id: str,
        models_dir: Path,
        language: str = "",
        language_candidates: str = "de,en",
        num_threads: int = 4,
    ) -> None:
        self.model_id = model_id
        self.models_dir = models_dir
        self.language = language
        self.language_candidates = language_candidates
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self._recognizer: Optional[sherpa_onnx.OfflineRecognizer] = None

    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        raise NotImplementedError

    def _configure_stream(self, stream: Any, effective_lang: str) -> None:
        del stream, effective_lang

    def ensure_loaded(self) -> sherpa_onnx.OfflineRecognizer:
        """Download (if missing) and initialize the sherpa_onnx OfflineRecognizer."""
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            self._recognizer = self._create_recognizer()
            return self._recognizer

    def transcribe(
        self,
        samples_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        language_override: Optional[str] = None,
    ) -> SttResult:
        """Transcribe 16 kHz float32 audio samples."""
        audio = np.ascontiguousarray(samples_16k, dtype=np.float32)
        duration_sec = audio.size / float(sample_rate)
        if audio.size == 0:
            return SttResult(text="", language=self.language, audio_duration_sec=0.0, inference_ms=0)

        recognizer = self.ensure_loaded()
        started = time.monotonic()
        with self._lock:
            stream = recognizer.create_stream()
            effective_lang = self.language if language_override is None else language_override
            self._configure_stream(stream, effective_lang)
            stream.accept_waveform(sample_rate, audio)
            recognizer.decode_stream(stream)
            result = stream.result
            raw_text = (result.text or "").strip()
            detected_lang = _normalize_detected_language(
                getattr(result, "lang", ""),
                raw_text,
                effective_lang,
                self.language_candidates,
            )

        elapsed_ms = int(round((time.monotonic() - started) * 1000))
        return SttResult(
            text=raw_text,
            language=detected_lang,
            audio_duration_sec=round(duration_sec, 3),
            inference_ms=elapsed_ms,
        )


class WhisperSttEngine(_BaseSherpaOfflineSttEngine):
    """Thread-safe wrapper around sherpa_onnx.OfflineRecognizer (Whisper ONNX)."""

    def _configure_stream(self, stream: Any, effective_lang: str) -> None:
        if effective_lang:
            stream.set_option("language", effective_lang)
        elif self.language_candidates and not self.model_id.endswith(".en"):
            stream.set_option("language_candidates", self.language_candidates)

    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        model_dir = ensure_whisper_model_dir(self.model_id, self.models_dir)
        encoder = _pick_model_file(model_dir, "*-encoder.int8.onnx", "*-encoder.onnx")
        decoder = _pick_model_file(model_dir, "*-decoder.int8.onnx", "*-decoder.onnx")
        tokens = _pick_model_file(model_dir, "*-tokens.txt", "*tokens.txt")

        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(encoder),
            decoder=str(decoder),
            tokens=str(tokens),
            language=self.language,
            task="transcribe",
            num_threads=self.num_threads,
            provider="cpu",
        )


class Qwen3AsrSttEngine(_BaseSherpaOfflineSttEngine):
    """Thread-safe wrapper around sherpa_onnx.OfflineRecognizer.from_qwen3_asr."""

    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        model_dir = ensure_qwen3_asr_model_dir(self.model_id, self.models_dir)
        conv_frontend = _pick_model_file(model_dir, "conv_frontend.int8.onnx", "conv_frontend.onnx")
        encoder = _pick_model_file(model_dir, "*encoder.int8.onnx", "*encoder.onnx")
        decoder = _pick_model_file(model_dir, "*decoder.int8.onnx", "*decoder.onnx")
        tokenizer_dir = model_dir / "tokenizer" if (model_dir / "tokenizer").is_dir() else model_dir
        if not (tokenizer_dir / "vocab.json").is_file():
            raise FileNotFoundError(f"Missing Qwen3-ASR tokenizer vocab.json in: {tokenizer_dir}")

        return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv_frontend),
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer_dir),
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            provider="cpu",
        )


class ParakeetTdtSttEngine(_BaseSherpaOfflineSttEngine):
    """Thread-safe wrapper around sherpa_onnx.OfflineRecognizer.from_transducer (NeMo Parakeet TDT)."""

    def _create_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        model_dir = ensure_parakeet_tdt_model_dir(self.model_id, self.models_dir)
        encoder = _pick_model_file(model_dir, "*encoder.int8.onnx", "*encoder*.onnx")
        decoder = _pick_model_file(model_dir, "*decoder.int8.onnx", "*decoder*.onnx")
        joiner = _pick_model_file(model_dir, "*joiner.int8.onnx", "*joiner*.onnx")
        tokens = _pick_model_file(model_dir, "*tokens.txt", "*tokens.txt")

        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=self.num_threads,
            sample_rate=SAMPLE_RATE,
            decoding_method="greedy_search",
            provider="cpu",
            model_type="nemo_transducer",
        )


class OpenAiSttEngine:
    """Speech-to-Text engine backed by OpenAI /audio/transcriptions API."""

    def __init__(
        self,
        model_id: str = "gpt-transcribe",
        language: str = "",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        prompt: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_id = normalize_openai_stt_model(model_id)
        self.language = (language or "").strip()
        self._explicit_api_key = api_key
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        ).rstrip("/")
        self._prompt = prompt
        self._timeout_seconds = float(timeout_seconds)

    def _resolve_api_key(self) -> str:
        key = (self._explicit_api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError(
                f"OpenAI STT model '{self.model_id}' requires OPENAI_API_KEY to be set."
            )
        return key

    def ensure_loaded(self) -> str:
        """Validate OpenAI API key configuration and return normalized model ID."""
        self._resolve_api_key()
        return self.model_id

    def transcribe(
        self,
        samples_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        language_override: Optional[str] = None,
    ) -> SttResult:
        """Send 16 kHz audio as an in-memory WAV clip to OpenAI /audio/transcriptions."""
        audio = np.ascontiguousarray(samples_16k, dtype=np.float32).reshape(-1)
        duration_sec = audio.size / float(max(1, sample_rate))
        if audio.size == 0:
            return SttResult(text="", language=self.language, audio_duration_sec=0.0, inference_ms=0)

        api_key = self._resolve_api_key()
        wav_bytes = encode_pcm16_wav_bytes(audio, sample_rate=sample_rate)
        effective_lang = (self.language if language_override is None else language_override or "").strip().lower()
        response_format = "verbose_json" if self.model_id == "whisper-1" else "json"

        form_data: dict[str, str] = {
            "model": self.model_id,
            "response_format": response_format,
            "temperature": "0",
        }
        if effective_lang:
            form_data["language"] = effective_lang
        if self._prompt:
            form_data["prompt"] = self._prompt

        started = time.monotonic()
        resp = requests.post(
            f"{self._base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            data=form_data,
            timeout=self._timeout_seconds,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OpenAI transcription failed ({resp.status_code}): {resp.text.strip()[:300]}"
            )

        payload = resp.json()
        raw_text = str(payload.get("text") or "").strip()
        detected_lang = str(payload.get("language") or effective_lang or "en").strip().lower()
        elapsed_ms = int(round((time.monotonic() - started) * 1000))
        return SttResult(
            text=raw_text,
            language=detected_lang,
            audio_duration_sec=round(duration_sec, 3),
            inference_ms=elapsed_ms,
        )


class GeminiSttEngine:
    """Speech-to-Text engine backed by the Google Gemini generateContent REST API."""

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        language: str = "",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        prompt: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_id = normalize_gemini_stt_model(model_id)
        self.language = (language or "").strip()
        self._explicit_api_key = api_key
        self._base_url = (
            base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL
        ).rstrip("/")
        self._prompt = prompt
        self._timeout_seconds = float(timeout_seconds)

    def _resolve_api_key(self) -> str:
        key = (
            self._explicit_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        if not key:
            raise RuntimeError(
                f"Google Gemini STT model '{self.model_id}' requires GEMINI_API_KEY or GOOGLE_API_KEY."
            )
        return key

    def ensure_loaded(self) -> str:
        """Validate Gemini API key configuration and return normalized model ID."""
        self._resolve_api_key()
        return self.model_id

    def transcribe(
        self,
        samples_16k: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        language_override: Optional[str] = None,
    ) -> SttResult:
        """Send 16 kHz audio as an inline WAV part to Gemini generateContent."""
        audio = np.ascontiguousarray(samples_16k, dtype=np.float32).reshape(-1)
        duration_sec = audio.size / float(max(1, sample_rate))
        if audio.size == 0:
            return SttResult(text="", language=self.language, audio_duration_sec=0.0, inference_ms=0)

        api_key = self._resolve_api_key()
        wav_bytes = encode_pcm16_wav_bytes(audio, sample_rate=sample_rate)
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")
        effective_lang = (self.language if language_override is None else language_override or "").strip().lower()

        instruction = "Transcribe the spoken audio verbatim. Do not translate, summarize, or add commentary."
        if effective_lang:
            instruction = (
                f"Transcribe the spoken audio verbatim (expected language: {effective_lang}). "
                "Do not translate, summarize, or add commentary."
            )
        if self._prompt:
            instruction = f"{instruction} Context: {self._prompt.strip()}"

        started = time.monotonic()
        if "transcribe" in self.model_id.lower():
            resp = requests.post(
                f"{self._base_url}/interactions",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "model": self.model_id,
                    "input": {
                        "type": "audio",
                        "mime_type": "audio/wav",
                        "data": wav_b64,
                        "channels": 1,
                        "sample_rate": int(sample_rate),
                    },
                    "system_instruction": instruction,
                },
                timeout=self._timeout_seconds,
            )
        else:
            resp = requests.post(
                f"{self._base_url}/models/{self.model_id}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": instruction},
                                {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
                            ],
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                        "responseSchema": {
                            "type": "OBJECT",
                            "properties": {
                                "text": {"type": "STRING"},
                                "language": {"type": "STRING"},
                            },
                            "required": ["text", "language"],
                        },
                    },
                },
                timeout=self._timeout_seconds,
            )

        if resp.status_code >= 400:
            raise RuntimeError(
                f"Google Gemini transcription failed ({resp.status_code}): {resp.text.strip()[:300]}"
            )

        payload = resp.json()
        raw_output = ""
        if "transcribe" in self.model_id.lower():
            for step in payload.get("steps") or []:
                if isinstance(step, dict) and step.get("type") == "model_output":
                    for item in step.get("content") or []:
                        if isinstance(item, dict) and item.get("text"):
                            raw_output = str(item["text"])
                            break
                if raw_output:
                    break
            if not raw_output:
                for item in payload.get("outputs") or []:
                    if isinstance(item, dict) and item.get("text"):
                        raw_output = str(item["text"])
                        break
            if not raw_output:
                raw_output = str(payload.get("output_text") or "")
        else:
            candidates = payload.get("candidates") or []
            if candidates:
                parts = ((candidates[0].get("content") or {}).get("parts")) or []
                raw_output = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))

        raw_output = raw_output.strip()
        raw_text = raw_output
        detected_lang = effective_lang or "en"
        if raw_output.startswith("{"):
            try:
                parsed = json.loads(raw_output)
                raw_text = str(parsed.get("text") or "").strip()
                detected_lang = str(parsed.get("language") or effective_lang or "en").strip().lower()
            except ValueError:
                pass

        elapsed_ms = int(round((time.monotonic() - started) * 1000))
        return SttResult(
            text=raw_text,
            language=detected_lang,
            audio_duration_sec=round(duration_sec, 3),
            inference_ms=elapsed_ms,
        )


def create_stt_engine(
    model_id: str,
    models_dir: Path,
    language: str = "",
    language_candidates: str = "de,en",
    num_threads: int = 4,
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    gemini_base_url: Optional[str] = None,
) -> WhisperSttEngine | Qwen3AsrSttEngine | ParakeetTdtSttEngine | OpenAiSttEngine | GeminiSttEngine:
    """Create a local sherpa-onnx (Whisper / Qwen3-ASR / Parakeet TDT) or cloud STT engine."""
    if is_gemini_stt_model(model_id):
        return GeminiSttEngine(
            model_id=model_id,
            language=language,
            api_key=gemini_api_key,
            base_url=gemini_base_url,
        )

    if is_openai_stt_model(model_id):
        return OpenAiSttEngine(
            model_id=model_id,
            language=language,
            api_key=openai_api_key,
            base_url=openai_base_url,
        )

    if is_qwen3_asr_model(model_id):
        return Qwen3AsrSttEngine(
            model_id=model_id,
            models_dir=models_dir,
            language=language,
            language_candidates=language_candidates,
            num_threads=num_threads,
        )

    if is_parakeet_tdt_model(model_id):
        norm_pk = normalize_parakeet_tdt_model(model_id).lower()
        effective_lang = language
        if not effective_lang and ("v2" in norm_pk or "110m" in norm_pk):
            effective_lang = "en"
        return ParakeetTdtSttEngine(
            model_id=model_id,
            models_dir=models_dir,
            language=effective_lang,
            language_candidates=language_candidates,
            num_threads=num_threads,
        )

    return WhisperSttEngine(
        model_id=model_id,
        models_dir=models_dir,
        language=language,
        language_candidates=language_candidates,
        num_threads=num_threads,
    )
