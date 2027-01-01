"""Speaker identification from short wake-word pre-roll audio buffers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import Any, Optional

import numpy as np
import sherpa_onnx

from speaker.common import (
    DEFAULT_MIN_MARGIN,
    DEFAULT_MODEL_ID,
    DEFAULT_PROFILES_PATH,
    DEFAULT_SPEAKER_DIR,
    DEFAULT_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
    SAMPLE_RATE,
    VAD_WINDOW_SAMPLES,
    build_speaker_id_map,
    build_speaker_manager,
    create_extractor,
    ensure_speaker_model,
    ensure_vad_model,
    extract_voiced_audio,
    load_profiles,
    slugify_speaker_name,
)
from speaker.identify import IdentificationResult, classify_segment

DEFAULT_MIN_WAKEWORD_SPEECH_SECONDS = 0.35
DEFAULT_MAX_FALLBACK_WINDOW_SECONDS = 1.6
_TRUE_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "off", "disable", "disabled"}


@dataclass(frozen=True)
class WakewordSpeakerMatch:
    """Resolved speaker identity extracted from the wake-word audio segment."""

    speaker_id: str
    speaker_name: str
    confidence: float
    margin: float
    verified: bool
    best_candidate: Optional[str]
    duration_sec: float

    def to_event_fields(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "speaker_confidence": round(float(self.confidence), 4),
            "speaker_margin": round(float(self.margin), 4),
            "speaker_verified": self.verified,
        }


def resolve_speaker_id_mode(mode: str | bool | None = "auto") -> Optional[bool]:
    """Resolve --speaker-id setting: True=force on, False=force off, None=auto (when profiles exist)."""
    if isinstance(mode, bool):
        return mode
    if mode is None:
        return None

    normalized = str(mode).strip().lower()
    if not normalized or normalized == "auto":
        return None
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid speaker identification mode '{mode}'. Use 'auto', 'on', or 'off'.")


def identify_speaker_from_wakeword_pcm(
    pcm16: np.ndarray,
    extractor: Optional[sherpa_onnx.SpeakerEmbeddingExtractor],
    manager: Optional[sherpa_onnx.SpeakerEmbeddingManager],
    *,
    vad_model_path: Optional[Path] = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
    vad_threshold: float = DEFAULT_VAD_THRESHOLD,
    min_speech_seconds: float = DEFAULT_MIN_WAKEWORD_SPEECH_SECONDS,
) -> Optional[IdentificationResult]:
    """Classify the speaker from a wake-word PCM16 pre-roll clip using Silero VAD trimming."""
    if extractor is None or manager is None or manager.num_speakers == 0:
        return None

    arr = np.asarray(pcm16)
    if arr.size == 0:
        return None

    if np.issubdtype(arr.dtype, np.floating):
        audio = np.clip(arr.astype(np.float32), -1.0, 1.0).reshape(-1)
    else:
        audio = np.clip(arr.astype(np.float32) / 32768.0, -1.0, 1.0).reshape(-1)

    min_samples = max(VAD_WINDOW_SAMPLES, int(min_speech_seconds * SAMPLE_RATE))
    segment = audio

    if vad_model_path is not None and vad_model_path.is_file() and audio.size >= VAD_WINDOW_SAMPLES:
        voiced = extract_voiced_audio(
            audio,
            vad_model_path=vad_model_path,
            vad_threshold=vad_threshold,
            min_silence_duration=0.18,
            min_speech_duration=0.12,
        )
        if voiced.size >= min_samples:
            segment = voiced
        else:
            tail_samples = int(DEFAULT_MAX_FALLBACK_WINDOW_SECONDS * SAMPLE_RATE)
            segment = audio[-tail_samples:] if audio.size > tail_samples else audio
    else:
        tail_samples = int(DEFAULT_MAX_FALLBACK_WINDOW_SECONDS * SAMPLE_RATE)
        segment = audio[-tail_samples:] if audio.size > tail_samples else audio

    if segment.size < min_samples:
        return None

    return classify_segment(
        samples=segment,
        extractor=extractor,
        manager=manager,
        threshold=threshold,
        min_margin=min_margin,
        is_final=True,
    )


def to_wakeword_speaker_match(
    result: Optional[IdentificationResult],
    speaker_ids_by_name: Optional[dict[str, str]] = None,
) -> Optional[WakewordSpeakerMatch]:
    """Convert an IdentificationResult into a normalized wake-word identity payload."""
    if result is None:
        return None

    if result.matched and result.speaker:
        resolved_id = (
            speaker_ids_by_name.get(result.speaker)
            if speaker_ids_by_name is not None
            else None
        ) or slugify_speaker_name(result.speaker)
        return WakewordSpeakerMatch(
            speaker_id=resolved_id,
            speaker_name=result.speaker,
            confidence=float(result.best_score),
            margin=float(result.margin),
            verified=True,
            best_candidate=result.best_candidate,
            duration_sec=float(result.duration_sec),
        )

    return WakewordSpeakerMatch(
        speaker_id="guest",
        speaker_name="Guest",
        confidence=float(result.best_score),
        margin=float(result.margin),
        verified=False,
        best_candidate=result.best_candidate,
        duration_sec=float(result.duration_sec),
    )


class WakewordSpeakerIdentifier:
    """Thread-safe wakeword speaker identifier that hot-reloads profiles.json when updated."""

    def __init__(
        self,
        *,
        mode: str | bool | None = "auto",
        model_id: str = DEFAULT_MODEL_ID,
        models_dir: Path = DEFAULT_SPEAKER_DIR,
        profiles_path: Path = DEFAULT_PROFILES_PATH,
        threshold: float = DEFAULT_THRESHOLD,
        min_margin: float = DEFAULT_MIN_MARGIN,
        num_threads: int = 2,
    ) -> None:
        self._explicit_mode = resolve_speaker_id_mode(mode)
        self._model_spec = model_id
        self._models_dir = Path(models_dir)
        self._profiles_path = Path(profiles_path)
        self._threshold = float(threshold)
        self._min_margin = float(min_margin)
        self._num_threads = max(1, int(num_threads))

        self._lock = threading.Lock()
        self._resolved_model_id: Optional[str] = None
        self._extractor: Optional[sherpa_onnx.SpeakerEmbeddingExtractor] = None
        self._manager: Optional[sherpa_onnx.SpeakerEmbeddingManager] = None
        self._speaker_ids_by_name: dict[str, str] = {}
        self._vad_path: Optional[Path] = None
        self._last_profiles_mtime_ns: Optional[int] = None
        self._warned_unavailable = False

    @property
    def is_enabled(self) -> bool:
        return self._explicit_mode is not False

    def initialize(self) -> bool:
        """Load models and speaker profiles when enabled and profiles exist."""
        if self._explicit_mode is False:
            return False
        return self.reload(force=True)

    def reload(self, force: bool = False) -> bool:
        """Reload profiles (and initialize ONNX extractor if needed) when profiles.json changed."""
        if self._explicit_mode is False:
            return False

        with self._lock:
            if not self._profiles_path.is_file():
                self._manager = None
                self._last_profiles_mtime_ns = None
                return False

            stat = self._profiles_path.stat()
            mtime_ns = stat.st_mtime_ns
            if not force and self._last_profiles_mtime_ns == mtime_ns and self._manager is not None:
                return self._manager.num_speakers > 0

            try:
                profiles_data = load_profiles(self._profiles_path)
                speakers = profiles_data.get("speakers", {})
                if not speakers and self._explicit_mode is None:
                    self._manager = None
                    self._last_profiles_mtime_ns = mtime_ns
                    return False

                if self._extractor is None:
                    resolved_id, model_path = ensure_speaker_model(self._model_spec, self._models_dir)
                    self._resolved_model_id = resolved_id
                    self._extractor = create_extractor(model_path, num_threads=self._num_threads)
                    self._vad_path = ensure_vad_model(self._models_dir)

                assert self._resolved_model_id is not None
                assert self._extractor is not None
                manager, _, _ = build_speaker_manager(
                    profiles_data=profiles_data,
                    model_id=self._resolved_model_id,
                    extractor=self._extractor,
                    profiles_path=self._profiles_path,
                    vad_model_path=self._vad_path,
                )
                self._manager = manager
                self._speaker_ids_by_name = build_speaker_id_map(profiles_data)
                self._last_profiles_mtime_ns = mtime_ns
                self._warned_unavailable = False
                return manager.num_speakers > 0
            except Exception as exc:
                if not self._warned_unavailable:
                    print(
                        f"Warning: wakeword speaker identification unavailable: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._warned_unavailable = True
                return False

    def identify_pcm16(self, pcm16: np.ndarray) -> Optional[WakewordSpeakerMatch]:
        """Identify the speaker from a wake-word PCM16 audio buffer."""
        if self._explicit_mode is False:
            return None

        self.reload(force=False)
        with self._lock:
            extractor = self._extractor
            manager = self._manager
            vad_path = self._vad_path
            id_map = dict(self._speaker_ids_by_name)

        result = identify_speaker_from_wakeword_pcm(
            pcm16,
            extractor,
            manager,
            vad_model_path=vad_path,
            threshold=self._threshold,
            min_margin=self._min_margin,
        )
        return to_wakeword_speaker_match(result, id_map)
