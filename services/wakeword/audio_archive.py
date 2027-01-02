"""Configurable Audio Archive storing matched wake-word audio snippets and metadata."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Optional
import uuid
import wave

import numpy as np

DEFAULT_ARCHIVE_DIR = Path("data") / "audio_archive"
DEFAULT_PRE_ROLL_SECONDS = 2.0
_TRUE_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "off", "disable", "disabled"}
_DEV_ENV_NAMES = {"dev", "development"}


@dataclass(frozen=True)
class ArchivedWakewordMatch:
    """Result returned after persisting a matched wake-word clip and metadata sidecar."""

    event_id: str
    wav_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


def get_runtime_environment_name() -> str:
    """Resolve the active runtime environment name from standard env variables."""
    for var_name in ("AIONA_ENV", "ASPNETCORE_ENVIRONMENT", "DOTNET_ENVIRONMENT", "ENV"):
        val = (os.environ.get(var_name) or "").strip()
        if val:
            return val
    return "Production"


def is_dev_environment() -> bool:
    """Return True only when running in a development environment."""
    return get_runtime_environment_name().lower() in _DEV_ENV_NAMES


def resolve_audio_archive_enabled(mode: str | bool | None = None) -> bool:
    """Resolve whether Audio Archive is active (DEV defaults True, otherwise False)."""
    if isinstance(mode, bool):
        return mode
    if mode is None:
        return is_dev_environment()

    normalized = str(mode).strip().lower()
    if not normalized or normalized == "auto":
        return is_dev_environment()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid audio archive mode '{mode}'. Use 'auto', 'on', or 'off'.")


class AudioRingBuffer:
    """Bounded RAM-only ring buffer retaining pre-roll PCM16 audio for match capture."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        chunk_samples: int = 1280,
        pre_roll_seconds: float = DEFAULT_PRE_ROLL_SECONDS,
    ) -> None:
        self.sample_rate = max(1, int(sample_rate))
        self.chunk_samples = max(1, int(chunk_samples))
        self.pre_roll_seconds = max(0.08, float(pre_roll_seconds))
        max_chunks = max(1, int(math.ceil((self.pre_roll_seconds * self.sample_rate) / self.chunk_samples)))
        self._chunks: deque[np.ndarray] = deque(maxlen=max_chunks)

    def append(self, pcm16: np.ndarray) -> None:
        """Append one PCM int16 chunk copy into RAM."""
        arr = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        if arr.size > 0:
            self._chunks.append(arr.copy())

    def snapshot(self) -> np.ndarray:
        """Return contiguous PCM int16 audio currently held in the ring buffer."""
        if not self._chunks:
            return np.empty(0, dtype=np.int16)
        return np.concatenate(list(self._chunks))

    def clear(self) -> None:
        """Discard buffered audio frames."""
        self._chunks.clear()


def _compute_level_stats(pcm16: np.ndarray) -> tuple[float, float]:
    if pcm16.size == 0:
        return -120.0, -120.0
    normalized = pcm16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(normalized))))
    peak = float(np.max(np.abs(normalized)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 2)
    return rms_db, peak_db


def _write_archived_match(
    pcm16: np.ndarray,
    *,
    archive_dir: Path,
    subdir: str,
    id_prefix: str,
    kind: str,
    model_id: str,
    phrase: str,
    score: float,
    threshold: float,
    debounce_seconds: float,
    node_id: str,
    room: str,
    source: str,
    sample_rate: int,
    channels: int,
    speaker_id: Optional[str],
    transcript: Optional[str] = None,
    language: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
    captured_at_utc: Optional[datetime] = None,
) -> ArchivedWakewordMatch:
    """Persist PCM16 WAV audio and JSON metadata sidecar under <archive_dir>/<subdir>/<date>/."""
    audio = np.asarray(pcm16, dtype=np.int16).reshape(-1)
    timestamp = captured_at_utc or datetime.now(timezone.utc)
    day_dir = Path(archive_dir) / subdir / timestamp.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    event_id = f"{id_prefix}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    wav_path = day_dir / f"{event_id}.wav"
    metadata_path = day_dir / f"{event_id}.json"

    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio.tobytes())

    rms_db, peak_db = _compute_level_stats(audio)
    duration_seconds = round(float(audio.size) / float(max(1, sample_rate)), 4)

    metadata: dict[str, Any] = {
        "event_id": event_id,
        "kind": kind,
        "captured_at_utc": timestamp.isoformat(),
        "model_id": model_id,
        "phrase": phrase,
        "score": round(float(score), 4),
        "threshold": round(float(threshold), 4),
        "debounce_seconds": round(float(debounce_seconds), 4),
        "node_id": node_id,
        "room": room,
        "environment": get_runtime_environment_name(),
        "source": source,
        "audio_file": wav_path.name,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": 2,
        "num_samples": int(audio.size),
        "duration_seconds": duration_seconds,
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "speaker_id": speaker_id,
    }
    if transcript is not None:
        metadata["transcript"] = transcript
    if language is not None:
        metadata["language"] = language
    if extra:
        metadata["extra"] = extra

    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return ArchivedWakewordMatch(
        event_id=event_id,
        wav_path=wav_path,
        metadata_path=metadata_path,
        metadata=metadata,
    )


def archive_wakeword_match(
    pcm16: np.ndarray,
    *,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    model_id: str,
    phrase: str,
    score: float,
    threshold: float,
    debounce_seconds: float,
    node_id: str = "local",
    room: str = "default",
    source: str = "wakeword_worker",
    sample_rate: int = 16_000,
    channels: int = 1,
    speaker_id: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
    captured_at_utc: Optional[datetime] = None,
) -> ArchivedWakewordMatch:
    """Persist matched wake-word PCM16 WAV and JSON metadata under <archive_dir>/wakeword/<date>/."""
    return _write_archived_match(
        pcm16,
        archive_dir=archive_dir,
        subdir="wakeword",
        id_prefix="ww",
        kind="wakeword",
        model_id=model_id,
        phrase=phrase,
        score=score,
        threshold=threshold,
        debounce_seconds=debounce_seconds,
        node_id=node_id,
        room=room,
        source=source,
        sample_rate=sample_rate,
        channels=channels,
        speaker_id=speaker_id,
        extra=extra,
        captured_at_utc=captured_at_utc,
    )


def archive_utterance_match(
    samples: np.ndarray,
    *,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    model_id: str,
    transcript: str,
    language: str,
    score: float = 1.0,
    threshold: float = 0.0,
    debounce_seconds: float = 0.0,
    node_id: str = "local",
    room: str = "default",
    source: str = "stt_worker",
    sample_rate: int = 16_000,
    channels: int = 1,
    speaker_id: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
    captured_at_utc: Optional[datetime] = None,
) -> ArchivedWakewordMatch:
    """Persist spoken utterance PCM16 WAV and STT metadata under <archive_dir>/utterances/<date>/."""
    arr = np.asarray(samples)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    else:
        pcm16 = np.asarray(arr, dtype=np.int16)

    return _write_archived_match(
        pcm16,
        archive_dir=archive_dir,
        subdir="utterances",
        id_prefix="utt",
        kind="utterance",
        model_id=model_id,
        phrase=transcript,
        score=score,
        threshold=threshold,
        debounce_seconds=debounce_seconds,
        node_id=node_id,
        room=room,
        source=source,
        sample_rate=sample_rate,
        channels=channels,
        speaker_id=speaker_id,
        transcript=transcript,
        language=language,
        extra=extra,
        captured_at_utc=captured_at_utc,
    )


def archive_tts_audio(
    samples: np.ndarray,
    *,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    voice_id: str,
    text: str,
    language: str,
    sample_rate: int,
    channels: int = 1,
    node_id: str = "local",
    room: str = "default",
    source: str = "tts_worker",
    extra: Optional[dict[str, Any]] = None,
    captured_at_utc: Optional[datetime] = None,
) -> ArchivedWakewordMatch:
    """Persist synthesized TTS PCM16 WAV and metadata under <archive_dir>/tts/<date>/."""
    arr = np.asarray(samples)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    else:
        pcm16 = np.asarray(arr, dtype=np.int16)

    return _write_archived_match(
        pcm16,
        archive_dir=archive_dir,
        subdir="tts",
        id_prefix="tts",
        kind="tts",
        model_id=voice_id,
        phrase=text,
        score=1.0,
        threshold=0.0,
        debounce_seconds=0.0,
        node_id=node_id,
        room=room,
        source=source,
        sample_rate=sample_rate,
        channels=channels,
        speaker_id=None,
        transcript=text,
        language=language,
        extra=extra,
        captured_at_utc=captured_at_utc,
    )
