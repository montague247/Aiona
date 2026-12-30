"""Local Speech-to-Text engine powered by sherpa-onnx Whisper ONNX models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tarfile
import threading
import time
from typing import Optional

import numpy as np
import sherpa_onnx

from speaker.common import SAMPLE_RATE, download_file

ASR_RELEASE_BASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

STT_MODELS: dict[str, str] = {
    "whisper-tiny": "sherpa-onnx-whisper-tiny.tar.bz2",
    "whisper-base": "sherpa-onnx-whisper-base.tar.bz2",
    "whisper-small": "sherpa-onnx-whisper-small.tar.bz2",
    "whisper-turbo": "sherpa-onnx-whisper-turbo.tar.bz2",
    "whisper-tiny.en": "sherpa-onnx-whisper-tiny.en.tar.bz2",
    "whisper-base.en": "sherpa-onnx-whisper-base.en.tar.bz2",
}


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


def ensure_whisper_model_dir(model_id: str, models_dir: Path) -> Path:
    """Ensure the specified sherpa-onnx Whisper archive is downloaded and extracted."""
    spec = model_id.strip() or "whisper-base"
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    archive_name = STT_MODELS.get(spec)
    if archive_name is None:
        valid = ", ".join(STT_MODELS.keys())
        raise ValueError(f"Unknown STT model '{spec}'. Choose one of [{valid}] or a directory path.")

    extracted_name = archive_name.removesuffix(".tar.bz2")
    target_dir = models_dir / extracted_name
    if target_dir.is_dir() and any(target_dir.rglob("*-tokens.txt")):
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
        raise FileNotFoundError(f"Expected extracted Whisper folder '{target_dir}' after extraction.")
    return target_dir


class WhisperSttEngine:
    """Thread-safe wrapper around sherpa_onnx.OfflineRecognizer (Whisper ONNX)."""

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

    def ensure_loaded(self) -> sherpa_onnx.OfflineRecognizer:
        """Download (if missing) and initialize the Whisper OfflineRecognizer."""
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            model_dir = ensure_whisper_model_dir(self.model_id, self.models_dir)
            encoder = _pick_model_file(model_dir, "*-encoder.int8.onnx", "*-encoder.onnx")
            decoder = _pick_model_file(model_dir, "*-decoder.int8.onnx", "*-decoder.onnx")
            tokens = _pick_model_file(model_dir, "*-tokens.txt", "*tokens.txt")

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(encoder),
                decoder=str(decoder),
                tokens=str(tokens),
                language=self.language,
                task="transcribe",
                num_threads=self.num_threads,
                provider="cpu",
            )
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
            if effective_lang:
                stream.set_option("language", effective_lang)
            elif self.language_candidates and not self.model_id.endswith(".en"):
                stream.set_option("language_candidates", self.language_candidates)

            stream.accept_waveform(sample_rate, audio)
            recognizer.decode_stream(stream)
            result = stream.result
            raw_text = (result.text or "").strip()
            detected_lang = (getattr(result, "lang", "") or effective_lang or "en").strip().lower()

        elapsed_ms = int(round((time.monotonic() - started) * 1000))
        return SttResult(
            text=raw_text,
            language=detected_lang,
            audio_duration_sec=round(duration_sec, 3),
            inference_ms=elapsed_ms,
        )
