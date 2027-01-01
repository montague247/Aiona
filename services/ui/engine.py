"""Unified real-time runtime engine for wakeword, speaker ID, registration, STT, Ollama, and TTS."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import platform
import queue
import re
import shutil
import sys
import threading
import time
from typing import Any, Optional

import numpy as np
import sounddevice as sd

from speaker.common import (
    CHANNELS,
    SAMPLE_RATE,
    VAD_WINDOW_SAMPLES,
    build_speaker_manager,
    compute_embedding,
    compute_rms_dbfs,
    cosine_similarity,
    create_extractor,
    create_vad,
    ensure_speaker_model,
    ensure_vad_model,
    extract_voiced_audio,
    format_stored_path,
    load_profiles,
    parse_device_arg,
    recompute_embeddings_from_wavs,
    resolve_stored_path,
    save_profiles,
    save_wav_16k_mono,
    slugify_speaker_name,
    upsert_model_embeddings,
    utc_now_iso,
)
from speaker.identify import classify_segment
from speaker.wakeword_id import identify_speaker_from_wakeword_pcm
from speaker.register import (
    CROSS_SPEAKER_WARN_THRESHOLD,
    MIN_ACCEPTABLE_SPEECH_SECONDS,
    MIN_RMS_DBFS,
    SELF_CONSISTENCY_WARN_THRESHOLD,
    _select_prompts,
)
from tts.speak import (
    PiperTtsService,
    VOICE_PRESETS,
    adapt_voice_for_language,
    infer_voice_language,
)
from tts.chatterbox_engine import parse_chatterbox_voice_spec
from ui.config import UiConfig, save_ui_config_updates
from ui.ollama_client import OllamaClient
from ui.stt import create_stt_engine
from wakeword.audio_archive import (
    AudioRingBuffer,
    archive_utterance_match,
    archive_wakeword_match,
    resolve_audio_archive_enabled,
)
from wakeword.test_model import (
    CHUNK_SAMPLES as WAKEWORD_CHUNK_SAMPLES,
    download_wake_word_models,
    list_available_models as list_wakeword_models,
    load_wake_word_model,
)

_EMPTY_TRANSCRIPT_RE = re.compile(r"^[\s\[\]().,!?*_~-]*$|^\[(?:blank_audio|music|silence|applause)\]$", re.IGNORECASE)
_GREETING_PREFIX = r"(?:(?:hey|hi|ok|okay|hallo|hello|yo)[\s,.:!?-]*)?"
_AIONA_PHONETIC_ALIASES = (
    "aiona",
    "ayona",
    "ayuna",
    "eiona",
    "ajona",
    "iona",
    "ayonna",
    "aionah",
    "aionas",
    "ai ona",
)
MAX_SEGMENT_SECONDS = 20.0
REGISTRATION_TRAILING_SILENCE_SECONDS = 0.75
CORONA_BAND_COUNT = 24
POST_WAKEWORD_GUARD_SECONDS = 0.20

_LANGUAGE_NAMES: dict[str, str] = {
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

_DE_MARKERS = {
    "aber", "alle", "alles", "als", "also", "am", "an", "auch", "auf", "aus", "bei", "bin",
    "bist", "bitte", "brauche", "da", "danke", "dann", "das", "dass", "datum", "dein", "deine",
    "dem", "den", "der", "des", "dich", "die", "dies", "dir", "doch", "du", "ein", "eine",
    "einem", "einen", "einer", "er", "es", "etwas", "euch", "fuer", "für", "geht", "gehts",
    "gibt", "gut", "guten", "habe", "haben", "hallo", "hast", "hat", "heißt", "heisst", "heute",
    "hier", "ich", "ihm", "ihn", "ihnen", "ihr", "im", "ist", "ja", "jetzt", "kann", "kannst",
    "kein", "keine", "klappt", "kurz", "mal", "mein", "meine", "mich", "mir", "mit", "morgen",
    "nach", "nein", "nicht", "noch", "nun", "nur", "oder", "sag", "sage", "schon", "sehr",
    "sein", "seine", "sich", "sie", "sind", "so", "soll", "spät", "sprich", "sprichst",
    "tag", "tschüss", "über", "uhr", "uhrzeit", "um", "und", "uns", "unser", "unter", "viel",
    "vom", "von", "vor", "wann", "war", "warum", "was", "wegen", "weil", "welche", "welcher",
    "welches", "wenn", "wer", "werden", "wetter", "wie", "will", "wir", "wird", "wo", "woche",
    "zu", "zum", "zur", "zwei", "drei",
}

_EN_MARKERS = {
    "about", "after", "all", "am", "an", "and", "any", "are", "as", "at", "be", "because",
    "been", "but", "by", "can", "could", "date", "did", "do", "does", "don't", "dont",
    "english", "for", "from", "good", "had", "has", "have", "hello", "help", "here", "hey",
    "hi", "how", "i", "i'm", "im", "in", "into", "is", "it", "it's", "its", "just", "know",
    "language", "like", "me", "more", "morning", "my", "need", "no", "not", "now", "of", "on",
    "or", "our", "out", "please", "really", "say", "she", "should", "so", "some", "speak",
    "speaking", "tell", "thank", "thanks", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "time", "to", "today", "tomorrow", "two", "three", "up", "us",
    "very", "want", "was", "we", "weather", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "yes", "you", "your",
}


def detect_text_language(text: str) -> Optional[str]:
    """Detect whether text is primarily German ('de') or English ('en'), or None if ambiguous."""
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return None

    de_score = sum(cleaned.count(ch) * 2 for ch in ("ä", "ö", "ü", "ß"))
    en_score = 0

    tokens = re.findall(r"[a-zäöüß']+", cleaned)
    for tok in tokens:
        if tok in _DE_MARKERS:
            de_score += 1
        if tok in _EN_MARKERS:
            en_score += 1

    if de_score > en_score:
        return "de"
    if en_score > de_score:
        return "en"
    return None


def resolve_input_language(user_text: str, stt_lang: str, fallback_lang: str = "de") -> str:
    """Resolve canonical 2-letter input language from text evidence, STT output, or fallback."""
    norm_stt = (stt_lang or "").strip().lower().split("-")[0].split("_")[0]
    text_lang = detect_text_language(user_text)
    if text_lang and (not norm_stt or text_lang != norm_stt):
        return text_lang
    return norm_stt or text_lang or fallback_lang


def build_wakeword_aliases(model_name: str, display_name: str) -> list[str]:
    """Return lowercase wakeword phrases/aliases that must never be forwarded to Ollama."""
    candidates: list[str] = []
    raw_stem = Path(model_name).stem.lower().replace("_", " ").replace("-", " ").strip()
    disp = display_name.lower().replace("_", " ").replace("-", " ").strip()
    for term in (disp, raw_stem):
        if not term:
            continue
        candidates.append(term)
        # Strip trailing locale/version tags such as 'aiona de', 'aiona en gb', 'hey jarvis v0.1'
        base = re.sub(r"\s+(?:de|en|en\s+gb|en\s+us|v\d+(?:\.\d+)?)$", "", term).strip()
        if base:
            candidates.append(base)

    if any("aiona" in c for c in candidates):
        candidates.extend(_AIONA_PHONETIC_ALIASES)

    unique = sorted({re.sub(r"\s+", " ", c).strip() for c in candidates if c}, key=len, reverse=True)
    return unique


def strip_wakeword_from_text(text: str, aliases: list[str]) -> tuple[str, bool]:
    """Strip standalone or embedded wakeword occurrences from a transcript.

    Returns (cleaned_text, wakeword_found). If only the wakeword (with optional greeting
    such as 'Hey Aiona') was spoken, cleaned_text is ''.
    """
    if not text or not aliases:
        return text.strip(), False

    alias_group = "|".join(re.escape(alias) for alias in aliases)
    leading_re = re.compile(
        rf"^\s*{_GREETING_PREFIX}(?:{alias_group})(?=[\s,.:;!?-]|$)\s*[,.:;!?-]*\s*",
        re.IGNORECASE,
    )
    standalone_re = re.compile(
        rf"(?:^|(?<=[\s,.:;!?-])){_GREETING_PREFIX}(?:{alias_group})(?=[\s,.:;!?-]|$)",
        re.IGNORECASE,
    )

    cleaned = text.strip()
    found = False

    while True:
        updated = leading_re.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            break
        found = True
        cleaned = updated

    if cleaned:
        after_standalone, count = standalone_re.subn(" ", cleaned)
        if count > 0:
            found = True
            cleaned = after_standalone

    cleaned = re.sub(r"[,;:\s]+([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+([,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-\t\r\n")
    if re.fullmatch(r"[,.:;!?-]+", cleaned):
        cleaned = ""
    return cleaned, found


@dataclass
class _AudioTurn:
    audio: Optional[np.ndarray]
    text: Optional[str]
    speaker: str
    language_hint: Optional[str] = None


class AionaUiEngine:
    """Thread-safe coordinator driving the test UI, audio pipeline, and background workers."""

    def __init__(self, config: UiConfig, enable_mic: bool = True) -> None:
        self.config = config
        self.enable_mic = enable_mic

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._tts_playing = threading.Event()
        self._tts_stop_event = threading.Event()
        self._record_sample_trigger = threading.Event()
        self._record_abort_trigger = threading.Event()
        self._consistency_decision: Optional[str] = None
        self._consistency_event = threading.Event()

        self._turn_queue: queue.Queue[_AudioTurn] = queue.Queue(maxsize=16)
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

        # Logs & conversation history
        self._log_seq = 0
        self._logs: deque[dict[str, Any]] = deque(maxlen=max(50, config.ui.max_log_entries))
        self._messages: list[dict[str, Any]] = []

        # Runtime state
        self._mode = "standby" if config.session.start_in_standby else "active"
        self._activity_phase = "idle" if self._mode == "standby" else "listening"
        self._last_activity_at = time.monotonic()
        self._mic_available = False
        self._mic_error: Optional[str] = None
        self._audio_level = 0.0
        self._audio_dbfs = -120.0

        # Wakeword state
        self._wakeword_name = self._normalize_wakeword_id(config.wakeword.model)
        self._wakeword_model = None
        self._wakeword_key = ""
        self._wakeword_display = self._wakeword_name

        # Speaker identification state
        self._speaker_model_id = config.speaker.model
        self._extractor = None
        self._vad_path: Optional[Path] = None
        self._manager = None
        self._sample_counts: dict[str, int] = {}
        self._enrolled_profiles: list[dict[str, Any]] = []
        self._current_speaker: Optional[dict[str, Any]] = None
        self._recent_speakers: dict[str, dict[str, Any]] = {}
        self._last_live_speaker: Optional[str] = None

        # STT / Ollama / TTS services
        self._stt = create_stt_engine(
            model_id=config.stt.model,
            models_dir=config.stt.models_dir,
            language=config.stt.language,
            language_candidates=config.stt.language_candidates,
            num_threads=config.stt.num_threads,
        )
        self._stt_started = False
        self._ignore_stt_until = 0.0
        self._ollama = OllamaClient(
            base_url=config.ollama.base_url,
            timeout_seconds=config.ollama.timeout_seconds,
        )
        self._ollama_reachable = False
        self._ollama_models: list[str] = []
        self._ollama_model = config.ollama.model
        self._ollama_error: Optional[str] = None

        self._tts = PiperTtsService(
            voices_dir=config.tts.voices_dir,
            chatterbox_cache_dir=config.tts.chatterbox_cache_dir,
            chatterbox_device=config.tts.chatterbox_device,
        )
        self._tts_voice = VOICE_PRESETS.get(config.tts.voice.strip(), config.tts.voice.strip())
        self._tts_voice_pinned = False
        self._tts_length_scale = config.tts.length_scale
        self._tts_play_enabled = config.tts.play_audio
        self._chatterbox_audio_prompt: Optional[str] = config.tts.chatterbox_audio_prompt
        self._chatterbox_prompts_by_lang: dict[str, str] = dict(
            config.tts.chatterbox_audio_prompts_by_language
        )
        self._chatterbox_exaggeration = config.tts.chatterbox_exaggeration
        self._chatterbox_cfg_weight = config.tts.chatterbox_cfg_weight
        self._chatterbox_temperature = config.tts.chatterbox_temperature
        self._tts_voices = self._tts.list_available_voices()
        self._output_level = 0.0
        self._output_dbfs = -120.0
        self._output_bands: list[float] = [0.0] * CORONA_BAND_COUNT
        self._last_output_push = 0.0

        # Registration wizard state
        self._reg_state: dict[str, Any] = {"active": False}
        self._reg_thread: Optional[threading.Thread] = None

        # Background threads
        self._audio_thread: Optional[threading.Thread] = None
        self._turn_thread: Optional[threading.Thread] = None
        self._timer_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Initialize models, discover Ollama, and start worker threads."""
        self.add_log("system", f"Starting Aiona UI service (config: {self.config.config_path.name}).")
        self._init_wakeword(self._wakeword_name)
        self._init_speaker_subsystem()
        self.refresh_ollama_status()

        if self._mode == "standby":
            self.add_log(
                "wakeword",
                f"Standby active — waiting for wake word '{self._wakeword_display}' (STT paused until wake).",
            )
        else:
            self.add_log("system", "Started directly in active listening mode.")
            self._ensure_stt_started()

        self._turn_thread = threading.Thread(target=self._turn_worker_loop, daemon=True, name="turn-worker")
        self._turn_thread.start()

        self._timer_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="ui-heartbeat")
        self._timer_thread.start()

        if self.enable_mic:
            self._audio_thread = threading.Thread(target=self._audio_loop, daemon=True, name="audio-loop")
            self._audio_thread.start()
        else:
            self.add_log("system", "Microphone disabled (--no-mic); manual text, TTS, and API controls ready.")

    def _ensure_stt_started(self) -> None:
        """Start loading the Whisper STT recognizer only once active mode begins."""
        with self._lock:
            if self._stt_started:
                return
            self._stt_started = True
        threading.Thread(target=self._preload_stt, daemon=True, name="stt-preload").start()

    def _drain_pending_audio_turns(self) -> None:
        """Discard queued microphone STT turns that should not run once returning to standby."""
        kept: list[_AudioTurn] = []
        while True:
            try:
                item = self._turn_queue.get_nowait()
            except queue.Empty:
                break
            if item.audio is None:
                kept.append(item)
        for item in kept:
            try:
                self._turn_queue.put_nowait(item)
            except queue.Full:
                break

    def _preload_stt(self) -> None:
        try:
            self.add_log("stt", f"Preparing STT model '{self.config.stt.model}'...")
            self._stt.ensure_loaded()
            self.add_log("stt", f"STT model '{self.config.stt.model}' ready ({self.config.stt.language_candidates}).")
        except Exception as exc:
            self.add_log("stt", f"Failed to load STT model '{self.config.stt.model}': {exc}", level="error")

    def stop(self) -> None:
        """Stop all background loops cleanly."""
        self._stop_event.set()
        self._tts_stop_event.set()
        self._record_abort_trigger.set()
        self._record_sample_trigger.set()
        self._consistency_event.set()
        try:
            self._turn_queue.put_nowait(_AudioTurn(audio=None, text=None, speaker=""))
        except queue.Full:
            pass
        for thread in (self._audio_thread, self._turn_thread, self._timer_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        self._tts.close()

    def _normalize_wakeword_id(self, raw_model: str) -> str:
        """Normalize custom ONNX paths inside wakeword.models_dir to portable stems (e.g. 'aiona')."""
        spec = (raw_model or "").strip()
        if not spec:
            return "aiona"
        path = Path(spec).expanduser()
        if path.suffix.lower() == ".onnx":
            try:
                resolved_dir = self.config.wakeword.models_dir.expanduser().resolve()
                resolved_path = (
                    path.resolve() if path.is_absolute() else (resolved_dir / path).resolve()
                )
                if resolved_path.parent == resolved_dir:
                    return resolved_path.stem
            except OSError:
                pass
        return spec

    def _available_wakeword_ids(self) -> list[str]:
        """Return portable wakeword identifiers matching config/ui.json conventions."""
        raw_models = list_wakeword_models(self.config.wakeword.models_dir)
        normalized = [self._normalize_wakeword_id(m) for m in raw_models]
        return list(dict.fromkeys(normalized))

    def _persist_config(self, updates: dict[str, Any]) -> None:
        try:
            save_ui_config_updates(self.config.config_path, updates)
        except Exception as exc:
            self.add_log(
                "system",
                f"Failed to save UI settings to {self.config.config_path.name}: {exc}",
                level="warn",
            )

    def _init_wakeword(self, model_name: str) -> None:
        portable_name = self._normalize_wakeword_id(model_name)
        paths = download_wake_word_models(portable_name, self.config.wakeword.models_dir)
        model, model_key = load_wake_word_model(paths)
        with self._lock:
            self._wakeword_name = portable_name
            self._wakeword_model = model
            self._wakeword_key = model_key
            self._wakeword_display = paths.display_name
        self.add_log("wakeword", f"Loaded wakeword model '{paths.display_name}' ({paths.wakeword.name}).")

    def _init_speaker_subsystem(self) -> None:
        model_id, model_path = ensure_speaker_model(self.config.speaker.model, self.config.speaker.models_dir)
        vad_path = ensure_vad_model(self.config.speaker.models_dir)
        extractor = create_extractor(model_path)
        with self._lock:
            self._speaker_model_id = model_id
            self._extractor = extractor
            self._vad_path = vad_path
        self.reload_speakers()

    def reload_speakers(self) -> None:
        """Load or rebuild SpeakerEmbeddingManager from profiles.json."""
        with self._lock:
            if self._extractor is None:
                return
            profiles_data = load_profiles(self.config.speaker.profiles_path)
            manager, sample_counts, skipped = build_speaker_manager(
                profiles_data=profiles_data,
                model_id=self._speaker_model_id,
                extractor=self._extractor,
                profiles_path=self.config.speaker.profiles_path,
                vad_model_path=self._vad_path,
            )
            self._manager = manager
            self._sample_counts = sample_counts
            enrolled = []
            for name, entry in sorted(profiles_data.get("speakers", {}).items()):
                samples = entry.get("samples", [])
                total_sec = sum(float(s.get("duration_sec", 0.0)) for s in samples)
                enrolled.append(
                    {
                        "name": name,
                        "samples": len(samples),
                        "duration_sec": round(total_sec, 1),
                        "ready": name in sample_counts,
                    }
                )
            self._enrolled_profiles = enrolled
        if skipped:
            self.add_log(
                "speaker",
                f"Skipped speaker(s) missing embeddings/recordings: {', '.join(skipped)}",
                level="warn",
            )
        summary = ", ".join(f"{n} ({c})" for n, c in sorted(sample_counts.items())) or "none"
        self.add_log("speaker", f"Loaded speaker profiles [{self._speaker_model_id}]: {summary}")
        self._notify_subscribers()

    def refresh_ollama_status(self) -> dict[str, Any]:
        """Refresh installed local Ollama models and availability."""
        status = self._ollama.get_status()
        with self._lock:
            self._ollama_reachable = status.reachable
            self._ollama_models = status.models
            self._ollama_error = status.error
            if status.reachable and status.models and self._ollama_model not in status.models:
                fallback = status.models[0]
                self.add_log(
                    "system",
                    f"Configured Ollama model '{self._ollama_model}' not found; selected '{fallback}'.",
                    level="warn",
                )
                self._ollama_model = fallback
        if status.reachable:
            self.add_log(
                "system",
                f"Ollama connected ({len(status.models)} model(s) installed; active: {self._ollama_model}).",
            )
        else:
            self.add_log("system", f"Ollama unreachable at {self.config.ollama.base_url}: {status.error}", level="warn")
        self._notify_subscribers()
        return {"reachable": status.reachable, "models": status.models, "selected": self._ollama_model}

    # ------------------------------------------------------------------
    # Logging & SSE pub/sub
    # ------------------------------------------------------------------
    def add_log(
        self,
        source: str,
        message: str,
        level: str = "info",
        details: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = datetime.now().astimezone()
        with self._lock:
            self._log_seq += 1
            entry: dict[str, Any] = {
                "id": self._log_seq,
                "time": now.strftime("%H:%M:%S.") + f"{now.microsecond // 1000:03d}",
                "timestamp": now.isoformat(timespec="milliseconds"),
                "source": source,
                "level": level,
                "message": message,
            }
            if details:
                entry["details"] = details
            self._logs.append(entry)
        self._notify_subscribers()
        return entry

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        sub: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if sub in self._subscribers:
                self._subscribers.remove(sub)

    def _notify_subscribers(self) -> None:
        snapshot = self.get_state()
        with self._lock:
            dead: list[queue.Queue[dict[str, Any]]] = []
            for sub in self._subscribers:
                try:
                    if sub.full():
                        try:
                            sub.get_nowait()
                        except queue.Empty:
                            pass
                    sub.put_nowait(snapshot)
                except Exception:
                    dead.append(sub)
            for d in dead:
                self._subscribers.remove(d)

    # ------------------------------------------------------------------
    # State snapshot & controls
    # ------------------------------------------------------------------
    def touch_activity(self) -> None:
        with self._lock:
            self._last_activity_at = time.monotonic()

    def _inactivity_remaining_sec(self) -> Optional[float]:
        if self._mode != "active":
            return None
        if self._activity_phase in {"transcribing", "thinking", "speaking"}:
            return float(self.config.session.inactivity_timeout_seconds)
        elapsed = time.monotonic() - self._last_activity_at
        return max(0.0, float(self.config.session.inactivity_timeout_seconds) - elapsed)

    def _prune_recent_speakers_locked(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        ttl = max(5.0, float(self.config.speaker.recent_window_seconds))
        expired = [k for k, v in self._recent_speakers.items() if now - float(v["seen_monotonic"]) > ttl]
        for k in expired:
            del self._recent_speakers[k]
        items = sorted(
            self._recent_speakers.values(),
            key=lambda item: float(item["seen_monotonic"]),
            reverse=True,
        )
        return [
            {
                "name": item["name"],
                "score": item["score"],
                "margin": item["margin"],
                "age_sec": round(max(0.0, now - float(item["seen_monotonic"])), 1),
                "last_seen": item["last_seen"],
                "stage": item["stage"],
            }
            for item in items
        ]

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the full UI state."""
        with self._lock:
            recent = self._prune_recent_speakers_locked()
            enrolled = list(self._enrolled_profiles)

            return {
                "title": self.config.ui.title,
                "mode": self._mode,
                "activity_phase": self._activity_phase,
                "inactivity_timeout_seconds": self.config.session.inactivity_timeout_seconds,
                "inactivity_remaining_seconds": self._inactivity_remaining_sec(),
                "mic": {
                    "enabled": self.enable_mic,
                    "available": self._mic_available,
                    "error": self._mic_error,
                    "level": round(self._audio_level, 3),
                    "dbfs": round(self._audio_dbfs, 1),
                    "pause_during_tts": self.config.session.pause_mic_during_tts,
                },
                "wakeword": {
                    "active_model": self._wakeword_name,
                    "display_name": self._wakeword_display,
                    "threshold": self.config.wakeword.threshold,
                    "available_models": self._available_wakeword_ids(),
                },
                "speaker": {
                    "model": self._speaker_model_id,
                    "threshold": self.config.speaker.threshold,
                    "current": self._current_speaker,
                    "recent": recent,
                    "enrolled": enrolled,
                },
                "stt": {
                    "model": self.config.stt.model,
                    "language": self.config.stt.language or "auto (de/en)",
                },
                "ollama": {
                    "base_url": self.config.ollama.base_url,
                    "reachable": self._ollama_reachable,
                    "model": self._ollama_model,
                    "models": list(self._ollama_models),
                    "error": self._ollama_error,
                },
                "tts": {
                    "voice": self._tts_voice,
                    "pinned": self._tts_voice_pinned,
                    "length_scale": self._tts_length_scale,
                    "play_audio": self._tts_play_enabled,
                    "speaking": self._tts_playing.is_set(),
                    "output_level": round(self._output_level, 3),
                    "output_dbfs": round(self._output_dbfs, 1),
                    "output_bands": [round(float(x), 3) for x in self._output_bands],
                    "voices": list(self._tts_voices),
                    "chatterbox_audio_prompt": self._chatterbox_audio_prompt or "auto",
                    "chatterbox_audio_prompts_by_language": dict(self._chatterbox_prompts_by_lang),
                    "chatterbox_prompt_options": self._tts.list_chatterbox_prompt_options(),
                    "chatterbox_exaggeration": round(self._chatterbox_exaggeration, 2),
                    "chatterbox_cfg_weight": round(self._chatterbox_cfg_weight, 2),
                    "chatterbox_temperature": round(self._chatterbox_temperature, 2),
                },
                "registration": dict(self._reg_state),
                "messages": list(self._messages),
                "logs": list(self._logs),
            }

    def set_mode(self, target_mode: str, reason: str = "manual control") -> dict[str, Any]:
        """Switch between 'standby' and 'active'."""
        normalized = target_mode.strip().lower()
        if normalized not in {"standby", "active"}:
            raise ValueError("Mode must be 'standby' or 'active'.")

        with self._lock:
            if self._mode == "registering":
                raise RuntimeError("Cannot switch mode while speaker registration is in progress.")
            if normalized == self._mode:
                if normalized == "active":
                    self.touch_activity()
                return self.get_state()

            self._mode = normalized
            if normalized == "active":
                self._activity_phase = "listening"
                if "wake word" in reason:
                    self._ignore_stt_until = time.monotonic() + POST_WAKEWORD_GUARD_SECONDS
                self.touch_activity()
                self.add_log("system", f"Entered active mode ({reason}).", level="success")
                start_stt = True
            else:
                self._activity_phase = "idle"
                self._current_speaker = None
                self._last_live_speaker = None
                self._drain_pending_audio_turns()
                if self._wakeword_model is not None:
                    self._wakeword_model.reset()
                self.add_log("system", f"Entered standby mode ({reason}).")
                start_stt = False
        if start_stt:
            self._ensure_stt_started()
        self._notify_subscribers()
        return self.get_state()

    def set_wakeword_model(self, model_name: str) -> dict[str, Any]:
        """Load, activate, and persist a different openWakeWord model."""
        self._init_wakeword(model_name)
        self._persist_config({"wakeword": {"model": self._wakeword_name}})
        self._notify_subscribers()
        return self.get_state()

    def set_ollama_model(self, model_name: str) -> dict[str, Any]:
        """Select and persist the active local Ollama model."""
        with self._lock:
            self._ollama_model = model_name.strip()
        self._persist_config({"ollama": {"model": self._ollama_model}})
        self.add_log("system", f"Selected Ollama model '{self._ollama_model}'.")
        self._notify_subscribers()
        return self.get_state()

    def set_tts_settings(
        self,
        voice: Optional[str] = None,
        length_scale: Optional[float] = None,
        play_audio: Optional[bool] = None,
        pinned: Optional[bool] = None,
        chatterbox_audio_prompt: Optional[str] = None,
        chatterbox_prompt_lang: Optional[str] = None,
        chatterbox_exaggeration: Optional[float] = None,
        chatterbox_cfg_weight: Optional[float] = None,
        chatterbox_temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Update and persist active TTS and Chatterbox synthesis settings."""
        tts_updates: dict[str, Any] = {}
        with self._lock:
            if voice is not None:
                self._tts_voice = VOICE_PRESETS.get(voice.strip(), voice.strip())
                tts_updates["voice"] = self._tts_voice
            if length_scale is not None:
                self._tts_length_scale = round(max(0.5, min(2.0, float(length_scale))), 2)
                tts_updates["length_scale"] = self._tts_length_scale
            if play_audio is not None:
                self._tts_play_enabled = bool(play_audio)
                tts_updates["play_audio"] = self._tts_play_enabled
            if pinned is not None:
                self._tts_voice_pinned = bool(pinned)
            if chatterbox_audio_prompt is not None:
                val = str(chatterbox_audio_prompt).strip()
                norm_val = None if val.lower() in {"", "auto", "inherit"} else val
                lang_key = (chatterbox_prompt_lang or "").strip().lower()
                if lang_key and lang_key != "global":
                    if norm_val is None and val.lower() == "inherit":
                        self._chatterbox_prompts_by_lang.pop(lang_key, None)
                    else:
                        self._chatterbox_prompts_by_lang[lang_key] = val.lower() if val.lower() in {"auto", "builtin"} or val.lower().startswith("preset:") else val
                    tts_updates["chatterbox_audio_prompts_by_language"] = dict(
                        self._chatterbox_prompts_by_lang
                    )
                else:
                    self._chatterbox_audio_prompt = norm_val
                    tts_updates["chatterbox_audio_prompt"] = norm_val
            if chatterbox_exaggeration is not None:
                self._chatterbox_exaggeration = round(max(0.0, min(1.5, float(chatterbox_exaggeration))), 2)
                tts_updates["chatterbox_exaggeration"] = self._chatterbox_exaggeration
            if chatterbox_cfg_weight is not None:
                self._chatterbox_cfg_weight = round(max(0.0, min(1.0, float(chatterbox_cfg_weight))), 2)
                tts_updates["chatterbox_cfg_weight"] = self._chatterbox_cfg_weight
            if chatterbox_temperature is not None:
                self._chatterbox_temperature = round(max(0.1, min(1.5, float(chatterbox_temperature))), 2)
                tts_updates["chatterbox_temperature"] = self._chatterbox_temperature
        if tts_updates:
            self._persist_config({"tts": tts_updates})
        self._notify_subscribers()
        return self.get_state()

    def submit_text_prompt(self, text: str, speaker: Optional[str] = None) -> dict[str, Any]:
        """Queue a manual text prompt for Ollama -> TTS (waking from standby if needed)."""
        prompt = text.strip()
        if not prompt:
            raise ValueError("Prompt text cannot be empty.")

        woke_from_standby = False
        with self._lock:
            if self._mode == "standby":
                self._mode = "active"
                self._activity_phase = "listening"
                woke_from_standby = True
                self.add_log("system", "Woke up via manual text prompt.")
            self.touch_activity()
            speaker_name = speaker or (
                self._current_speaker["name"] if self._current_speaker else "User"
            )
        if woke_from_standby:
            self._ensure_stt_started()

        self._turn_queue.put(_AudioTurn(audio=None, text=prompt, speaker=speaker_name))
        self._notify_subscribers()
        return self.get_state()

    def clear_chat(self) -> dict[str, Any]:
        with self._lock:
            self._messages.clear()
        self.add_log("system", "Cleared conversation history.")
        self._notify_subscribers()
        return self.get_state()

    def clear_logs(self) -> dict[str, Any]:
        with self._lock:
            self._logs.clear()
        self._notify_subscribers()
        return self.get_state()

    def stop_tts(self) -> dict[str, Any]:
        """Interrupt active TTS audio playback."""
        self._tts_stop_event.set()
        self.add_log("tts", "TTS playback interrupted by user.", level="warn")
        self._notify_subscribers()
        return self.get_state()

    def test_tts(
        self,
        text: str,
        voice: Optional[str] = None,
        length_scale: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run a standalone TTS test in the background matched to the input text language."""
        speak_text = text.strip()
        if not speak_text:
            raise ValueError("TTS test text cannot be empty.")

        detected = detect_text_language(speak_text)
        base_voice = voice or self._tts_voice
        chosen_voice = (
            adapt_voice_for_language(
                base_voice,
                detected,
                voices_by_language=self.config.tts.voices_by_language,
            )
            if (detected and self.config.tts.auto_select_voice_by_language)
            else base_voice
        )
        chosen_speed = self._tts_length_scale if length_scale is None else float(length_scale)
        self.touch_activity()

        def _run() -> None:
            self._speak_text(
                speak_text,
                voice_spec=chosen_voice,
                length_scale=chosen_speed,
                language_hint=detected,
                tag="TTS test",
            )

        threading.Thread(target=_run, daemon=True, name="tts-test").start()
        return self.get_state()

    def remove_speaker(self, name: str) -> dict[str, Any]:
        """Delete a registered speaker profile and its recordings."""
        profiles_data = load_profiles(self.config.speaker.profiles_path)
        speakers = profiles_data.get("speakers", {})
        if name not in speakers:
            raise ValueError(f"Speaker '{name}' is not registered.")

        entry = speakers.pop(name)
        save_profiles(profiles_data, self.config.speaker.profiles_path)
        for sample_info in entry.get("samples", []):
            wav_rel = sample_info.get("wav")
            if not wav_rel:
                continue
            wav_path = resolve_stored_path(wav_rel)
            if wav_path.is_file():
                wav_path.unlink()
                if wav_path.parent.is_dir() and not any(wav_path.parent.iterdir()):
                    wav_path.parent.rmdir()

        self.add_log("register", f"Removed speaker profile '{name}'.")
        self.reload_speakers()
        return self.get_state()

    # ------------------------------------------------------------------
    # Guided Registration Flow in UI
    # ------------------------------------------------------------------
    def start_registration(
        self,
        name: str,
        num_samples: Optional[int] = None,
        language: Optional[str] = None,
        collision_mode: str = "append",
    ) -> dict[str, Any]:
        """Begin interactive guided speaker enrollment inside the UI."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Speaker name cannot be empty.")
        if collision_mode not in {"append", "replace"}:
            raise ValueError("collision_mode must be 'append' or 'replace'.")

        count = max(1, min(8, int(num_samples or self.config.speaker.enrollment_samples)))
        lang = (language or self.config.speaker.enrollment_language).lower()
        if lang not in {"mixed", "de", "en"}:
            lang = "mixed"

        with self._lock:
            if self._reg_state.get("active"):
                raise RuntimeError("Registration is already in progress.")
            if not self._mic_available:
                raise RuntimeError("Microphone is not active; cannot record voice enrollment.")

            self._mode_before_reg = "active"
            self._mode = "registering"
            self._activity_phase = "enrolling"
            self._record_abort_trigger.clear()
            self._record_sample_trigger.clear()
            self._consistency_event.clear()
            self._consistency_decision = None

            prompts = _select_prompts(lang, count)
            self._reg_state = {
                "active": True,
                "speaker_name": clean_name,
                "collision_mode": collision_mode,
                "language": lang,
                "total_steps": count,
                "current_step": 1,
                "prompts": prompts,
                "prompt_text": prompts[0],
                "phase": "waiting_trigger",
                "voiced_sec": 0.0,
                "target_sec": self.config.speaker.enrollment_min_speech_seconds,
                "message": "Click 'Record Sample' and read the suggested phrase aloud.",
                "error": None,
                "warning": None,
                "captured_durations": [],
            }

        self.touch_activity()
        self.add_log("register", f"Started speaker registration for '{clean_name}' ({count} samples, {lang}).")
        self._notify_subscribers()
        return self.get_state()

    def trigger_registration_sample(self) -> dict[str, Any]:
        """Start capturing the next enrollment sample."""
        with self._lock:
            if not self._reg_state.get("active"):
                raise RuntimeError("No active registration session.")
            if self._reg_state.get("phase") == "recording":
                return self.get_state()
            self._reg_state["error"] = None
            self._record_sample_trigger.set()
        self._notify_subscribers()
        return self.get_state()

    def resolve_registration_warning(self, keep: bool) -> dict[str, Any]:
        """Resolve an intra-speaker consistency warning during UI enrollment."""
        with self._lock:
            self._consistency_decision = "keep" if keep else "retry"
            self._consistency_event.set()
        return self.get_state()

    def cancel_registration(self) -> dict[str, Any]:
        """Abort an active registration session and restore active listening."""
        with self._lock:
            if not self._reg_state.get("active"):
                return self.get_state()
            self._record_abort_trigger.set()
            self._record_sample_trigger.set()
            self._consistency_decision = "retry"
            self._consistency_event.set()
            self._reg_state = {"active": False, "phase": "cancelled"}
            self._mode = "active"
            self._activity_phase = "listening"
            self.touch_activity()
        self.add_log("register", "Speaker registration cancelled.", level="warn")
        self._notify_subscribers()
        return self.get_state()

    # ------------------------------------------------------------------
    # Speaker & Turn Execution Helpers
    # ------------------------------------------------------------------
    def _record_speaker_detection(self, result: Any, stage: str) -> None:
        if result is None:
            return
        now = time.monotonic()
        timestamp_str = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            if result.matched:
                self._current_speaker = {
                    "name": result.speaker,
                    "score": round(result.best_score, 3),
                    "margin": round(result.margin, 3),
                    "second_candidate": result.second_candidate,
                    "duration_sec": round(result.duration_sec, 1),
                    "stage": stage,
                    "seen_at": timestamp_str,
                }
                self._recent_speakers[result.speaker] = {
                    "name": result.speaker,
                    "score": round(result.best_score, 3),
                    "margin": round(result.margin, 3),
                    "seen_monotonic": now,
                    "last_seen": timestamp_str,
                    "stage": stage,
                }
                changed = result.speaker != self._last_live_speaker
                self._last_live_speaker = result.speaker
                if stage == "final" or changed:
                    margin_msg = (
                        f", margin=+{result.margin:.3f}"
                        if result.second_candidate is not None
                        else ""
                    )
                    self.add_log(
                        "speaker",
                        f"[{stage.upper()}] {result.speaker} (score={result.best_score:.3f}{margin_msg}, {result.duration_sec:.1f}s)",
                        level="success" if stage == "final" else "info",
                    )
            else:
                self._current_speaker = {
                    "name": "Unknown",
                    "score": round(result.best_score, 3),
                    "margin": round(result.margin, 3),
                    "closest": result.best_candidate,
                    "duration_sec": round(result.duration_sec, 1),
                    "stage": stage,
                    "seen_at": timestamp_str,
                }
                if stage == "final":
                    self.add_log(
                        "speaker",
                        f"[FINAL] Unknown speaker (closest={result.best_candidate}, score={result.best_score:.3f}, {result.duration_sec:.1f}s)",
                        level="warn",
                    )
        self._notify_subscribers()

    def _on_tts_audio_chunk(self, chunk: np.ndarray, sample_rate: int) -> None:
        """Compute smoothed spectral energy bands and level from active TTS output audio."""
        if chunk.size == 0:
            return
        dbfs = compute_rms_dbfs(chunk)
        level = max(0.0, min(1.0, (dbfs + 54.0) / 48.0))

        # Compute log-spaced FFT magnitude bands across speech frequencies (80 Hz - 7.5 kHz)
        windowed = chunk.astype(np.float32) * np.hanning(chunk.size).astype(np.float32)
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(chunk.size, d=1.0 / max(1, sample_rate))
        edges = np.geomspace(80.0, min(7500.0, max(1000.0, sample_rate * 0.45)), CORONA_BAND_COUNT + 1)
        bands: list[float] = []
        for idx in range(CORONA_BAND_COUNT):
            mask = (freqs >= edges[idx]) & (freqs <= edges[idx + 1])
            energy = float(np.mean(spectrum[mask])) if np.any(mask) else 0.0
            norm_val = float(np.tanh(energy * 0.14))
            prev = self._output_bands[idx]
            bands.append(0.45 * prev + 0.55 * norm_val)

        now = time.monotonic()
        should_push = False
        with self._lock:
            self._output_dbfs = dbfs
            self._output_level = 0.4 * self._output_level + 0.6 * level
            self._output_bands = bands
            if now - self._last_output_push >= 0.04:
                self._last_output_push = now
                should_push = True
        if should_push:
            self._notify_subscribers()

    def _speak_text(
        self,
        text: str,
        voice_spec: Optional[str] = None,
        length_scale: Optional[float] = None,
        language_hint: Optional[str] = None,
        tag: str = "AI response",
    ) -> None:
        base_voice = voice_spec if voice_spec is not None else self._tts_voice
        target_lang = language_hint or detect_text_language(text) or ""
        if voice_spec is None and target_lang and self.config.tts.auto_select_voice_by_language:
            chosen_voice = adapt_voice_for_language(
                base_voice,
                target_lang,
                voices_by_language=self.config.tts.voices_by_language,
            )
        else:
            chosen_voice = base_voice

        chosen_speed = self._tts_length_scale if length_scale is None else length_scale
        device = parse_device_arg(self.config.session.audio_device)
        cb_parsed = parse_chatterbox_voice_spec(chosen_voice)
        cb_lang = cb_parsed[1] if cb_parsed is not None else ""
        with self._lock:
            cb_prompt = (
                self._chatterbox_prompts_by_lang.get(cb_lang)
                if cb_lang and cb_lang in self._chatterbox_prompts_by_lang
                else self._chatterbox_audio_prompt
            )
            cb_exag = self._chatterbox_exaggeration
            cb_cfg = self._chatterbox_cfg_weight
            cb_temp = self._chatterbox_temperature

        self._tts_stop_event.clear()
        self._tts_playing.set()
        prev_phase = self._activity_phase
        with self._lock:
            self._activity_phase = "speaking"
        self._notify_subscribers()
        try:
            info = self._tts.speak(
                text=text,
                voice_spec=chosen_voice,
                length_scale=chosen_speed,
                noise_scale=self.config.tts.noise_scale,
                noise_w_scale=self.config.tts.noise_w_scale,
                device=device,
                stop_event=self._tts_stop_event,
                on_audio_chunk=self._on_tts_audio_chunk,
                audio_prompt_path=cb_prompt,
                exaggeration=cb_exag,
                cfg_weight=cb_cfg,
                temperature=cb_temp,
            )
            status_word = "Spoke" if info["completed"] else "Stopped early"
            self.add_log(
                "tts",
                f"{status_word} ({tag}): {info['duration_sec']}s via {info['voice']}",
            )
        except Exception as exc:
            self.add_log("tts", f"TTS error ({tag}): {exc}", level="error")
        finally:
            self._tts_playing.clear()
            with self._lock:
                self._output_level = 0.0
                self._output_dbfs = -120.0
                self._output_bands = [0.0] * CORONA_BAND_COUNT
                self._tts_voices = self._tts.list_available_voices()
                if self._mode == "active":
                    self._activity_phase = "listening"
                else:
                    self._activity_phase = prev_phase if self._mode == "standby" else "idle"
            self.touch_activity()
            self._notify_subscribers()

    def _turn_worker_loop(self) -> None:
        """Process completed speech segments or manual text turns through STT -> Ollama -> TTS."""
        while not self._stop_event.is_set():
            try:
                turn = self._turn_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if self._stop_event.is_set() or (turn.audio is None and turn.text is None):
                break

            try:
                self._process_turn(turn)
            except Exception as exc:
                self.add_log("system", f"Turn processing error: {exc}", level="error")
                with self._lock:
                    if self._mode == "active":
                        self._activity_phase = "listening"
                self._notify_subscribers()

    def _build_system_prompt(
        self,
        speaker_label: str,
        detected_lang: str,
        is_voice_turn: bool,
    ) -> str:
        """Assemble Aiona's identity, style rules, and live runtime/speaker context."""
        asst = self.config.assistant
        parts: list[str] = [f"Your name is {asst.name}."]
        if asst.tagline:
            parts.append(asst.tagline)
        if asst.personality:
            parts.append(asst.personality)
        if self.config.ollama.system_prompt:
            parts.append(self.config.ollama.system_prompt)
        for fact in asst.extra_facts:
            if fact:
                parts.append(f"- {fact}")

        lang_name = _LANGUAGE_NAMES.get(detected_lang, detected_lang or "the user's language")
        lang_label = f"{lang_name} ({detected_lang})" if detected_lang else lang_name
        parts.extend(
            [
                "",
                f"LANGUAGE REQUIREMENT: The user's input language is {lang_label}. You MUST reply strictly and exclusively in {lang_label}, even if earlier messages in the conversation used another language.",
            ]
        )

        if asst.include_runtime_context:
            now = datetime.now().astimezone()
            with self._lock:
                registered = [p["name"] for p in self._enrolled_profiles]
                recent = [r["name"] for r in self._prune_recent_speakers_locked()]
                active_model = self._ollama_model
                active_voice = self._tts_voice
                wakeword_phrase = self._wakeword_display
                speaker_info = dict(self._current_speaker) if self._current_speaker else None

            if not is_voice_turn:
                speaker_desc = f"Manual UI text input (attributed to: {speaker_label})"
            elif speaker_label in {"Unknown", "Guest"}:
                speaker_desc = "Unrecognized / unregistered voice"
            elif speaker_info and speaker_info.get("name") == speaker_label:
                speaker_desc = (
                    f"{speaker_label} (verified speaker, confidence={speaker_info.get('score', 0.0):.2f})"
                )
            else:
                speaker_desc = speaker_label

            registered_str = ", ".join(registered) if registered else "none yet"
            recent_str = ", ".join(recent) if recent else "none yet"
            effective_voice = (
                adapt_voice_for_language(
                    active_voice,
                    detected_lang,
                    voices_by_language=self.config.tts.voices_by_language,
                )
                if detected_lang
                else active_voice
            )
            tts_backend = (
                "Chatterbox Multilingual V3"
                if effective_voice.lower().startswith("chatterbox")
                else "Piper TTS"
            )

            parts.extend(
                [
                    "",
                    "Runtime context (use only when relevant; do not invent facts beyond this):",
                    f"- Local date & time: {now.strftime('%A, %Y-%m-%d %H:%M %Z')}",
                    f"- Current user / speaker: {speaker_desc}",
                    f"- Registered speakers: {registered_str}",
                    f"- Recent speakers in this session: {recent_str}",
                    f"- Input channel: {'voice microphone' if is_voice_turn else 'text input'} (language={lang_label})",
                    (
                        f"- Active local pipeline: wake word='{wakeword_phrase}', STT='{self.config.stt.model}', "
                        f"LLM='{active_model}', TTS='{tts_backend}' ({effective_voice})"
                    ),
                    f"- Host environment: running locally on {platform.system()} ({platform.machine()})",
                ]
            )
        return "\n".join(parts).strip()

    def _process_turn(self, turn: _AudioTurn) -> None:
        detected_lang = turn.language_hint or ""
        user_text = (turn.text or "").strip()

        if turn.audio is not None:
            with self._lock:
                if self._mode != "active":
                    return
                self._activity_phase = "transcribing"
            self._notify_subscribers()
            stt_result = self._stt.transcribe(turn.audio)
            detected_lang = stt_result.language
            user_text = stt_result.text.strip()
            self.add_log(
                "stt",
                f"Transcribed {stt_result.audio_duration_sec:.1f}s in {stt_result.inference_ms}ms [{detected_lang}]: {user_text or '(empty)'}",
            )
            if not user_text or _EMPTY_TRANSCRIPT_RE.match(user_text):
                with self._lock:
                    if self._mode == "active":
                        self._activity_phase = "listening"
                self._notify_subscribers()
                return

            if (
                self.config.audio_archive.capture_utterances
                and resolve_audio_archive_enabled(self.config.audio_archive.enabled)
            ):
                try:
                    utt_speaker_id = (
                        slugify_speaker_name(turn.speaker)
                        if turn.speaker and turn.speaker not in {"Guest", "Unknown"}
                        else "guest"
                    )
                    archive_utterance_match(
                        turn.audio,
                        archive_dir=self.config.audio_archive.archive_dir,
                        model_id=self.config.stt.model,
                        transcript=user_text,
                        language=detected_lang or "en",
                        source="ui_engine",
                        sample_rate=SAMPLE_RATE,
                        channels=CHANNELS,
                        speaker_id=utt_speaker_id,
                    )
                except Exception as exc:
                    self.add_log("stt", f"Utterance archive write failed: {exc}", level="warn")

        aliases = build_wakeword_aliases(self._wakeword_name, self._wakeword_display)
        cleaned_text, had_wakeword = strip_wakeword_from_text(user_text, aliases)
        if had_wakeword:
            if not cleaned_text:
                self.add_log(
                    "wakeword",
                    f"Filtered wakeword-only input ('{user_text}') — not forwarded to Ollama.",
                )
                with self._lock:
                    if self._mode == "active":
                        self._activity_phase = "listening"
                self._notify_subscribers()
                return
            self.add_log(
                "wakeword",
                f"Stripped wakeword from input -> '{cleaned_text}'.",
            )
            user_text = cleaned_text

        fallback_lang = infer_voice_language(self._tts_voice) or "de"
        detected_lang = resolve_input_language(user_text, detected_lang, fallback_lang=fallback_lang)

        speaker_label = turn.speaker or "User"
        self.touch_activity()
        now_label = datetime.now().strftime("%H:%M:%S")

        with self._lock:
            self._messages.append(
                {
                    "role": "user",
                    "speaker": speaker_label,
                    "language": detected_lang or None,
                    "text": user_text,
                    "time": now_label,
                }
            )
            history_slice = self._messages[-(self.config.ollama.history_turns * 2) :]
            ollama_messages = []
            for msg in history_slice:
                if msg["role"] == "user":
                    spk = msg.get("speaker")
                    prefix = f"[Speaker: {spk}] " if spk and spk not in {"User", "Unknown"} else ""
                    ollama_messages.append({"role": "user", "content": prefix + msg["text"]})
                else:
                    ollama_messages.append({"role": "assistant", "content": msg["text"]})
            model_to_use = self._ollama_model
            self._activity_phase = "thinking"

        self.add_log("user", f"[{speaker_label} · {detected_lang}] {user_text}")
        system_prompt = self._build_system_prompt(
            speaker_label=speaker_label,
            detected_lang=detected_lang,
            is_voice_turn=turn.audio is not None,
        )
        self._notify_subscribers()

        try:
            reply = self._ollama.chat(
                messages=ollama_messages,
                model=model_to_use,
                system_prompt=system_prompt,
                temperature=self.config.ollama.temperature,
                strip_thinking_for_tts=self.config.ollama.strip_thinking_for_tts,
            )
            reply_lang = detect_text_language(reply.speakable_text or reply.content)
            if detected_lang in {"de", "en"} and reply_lang is not None and reply_lang != detected_lang:
                target_name = _LANGUAGE_NAMES.get(detected_lang, detected_lang)
                self.add_log(
                    "ai",
                    f"AI reply language ({reply_lang}) differed from input ({detected_lang}); translating reply to {target_name}.",
                    level="warn",
                )
                reply = self._ollama.chat(
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Rewrite this reply strictly in {target_name} ({detected_lang}), "
                                f"keeping the exact meaning concise and natural for speech:\n\n"
                                f"{reply.speakable_text or reply.content}"
                            ),
                        }
                    ],
                    model=model_to_use,
                    system_prompt=f"You are a concise translator. Output ONLY the {target_name} text.",
                    temperature=0.2,
                    strip_thinking_for_tts=self.config.ollama.strip_thinking_for_tts,
                )
            self._ollama_reachable = True
            self._ollama_error = None
        except Exception as exc:
            self._ollama_reachable = False
            self._ollama_error = str(exc)
            self.add_log("ai", f"Ollama request failed ({model_to_use}): {exc}", level="error")
            with self._lock:
                if self._mode == "active":
                    self._activity_phase = "listening"
            self._notify_subscribers()
            return

        if reply.thinking_text:
            preview = reply.thinking_text[:280].replace("\n", " ")
            if len(reply.thinking_text) > 280:
                preview += "..."
            self.add_log("system", f"Ollama reasoning trace: {preview}")

        ai_time = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._messages.append(
                {
                    "role": "assistant",
                    "speaker": "Aiona",
                    "model": reply.model,
                    "text": reply.content,
                    "time": ai_time,
                }
            )
        self.add_log(
            "ai",
            f"[{reply.model}, {reply.duration_ms}ms] {reply.content}",
            level="success",
        )
        self._notify_subscribers()

        if self._tts_play_enabled and reply.speakable_text:
            self._speak_text(
                reply.speakable_text,
                language_hint=detected_lang,
                tag=f"reply via {reply.model}",
            )
        else:
            with self._lock:
                if self._mode == "active":
                    self._activity_phase = "listening"
            self.touch_activity()
            self._notify_subscribers()

    # ------------------------------------------------------------------
    # Heartbeat & Audio Capture Loops
    # ------------------------------------------------------------------
    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(1.0):
            timeout = float(self.config.session.inactivity_timeout_seconds)
            should_sleep = False
            with self._lock:
                if (
                    self._mode == "active"
                    and self._activity_phase == "listening"
                    and timeout > 0
                    and (time.monotonic() - self._last_activity_at) >= timeout
                ):
                    should_sleep = True
            if should_sleep:
                self.set_mode("standby", reason=f"{int(timeout)}s inactivity timeout")
            else:
                self._notify_subscribers()

    def _audio_loop(self) -> None:
        """Single owner of the microphone stream across standby, active, and enrollment."""
        device = parse_device_arg(self.config.session.audio_device)
        if self._vad_path is None:
            self.add_log("system", "Silero VAD unavailable; microphone loop not started.", level="error")
            return

        vad = create_vad(
            vad_model_path=self._vad_path,
            threshold=self.config.speaker.vad_threshold,
            min_silence_duration=self.config.stt.min_silence_seconds,
            min_speech_duration=min(0.25, self.config.stt.min_speech_seconds),
            max_speech_duration=MAX_SEGMENT_SECONDS,
            buffer_size_in_seconds=60.0,
        )

        min_spk_samples = int(self.config.speaker.min_speech_seconds * SAMPLE_RATE)
        min_stt_samples = int(self.config.stt.min_speech_seconds * SAMPLE_RATE)
        window_samples = int(
            max(self.config.speaker.min_speech_seconds, self.config.speaker.window_seconds) * SAMPLE_RATE
        )
        max_seg_samples = int(MAX_SEGMENT_SECONDS * SAMPLE_RATE)

        ww_accum = np.empty(0, dtype=np.int16)
        ww_archive_active = (
            self.config.audio_archive.capture_wakeword_matches
            and resolve_audio_archive_enabled(self.config.audio_archive.enabled)
        )
        ww_ring_buffer = AudioRingBuffer(
            sample_rate=SAMPLE_RATE,
            chunk_samples=WAKEWORD_CHUNK_SAMPLES,
            pre_roll_seconds=self.config.audio_archive.wakeword_pre_roll_seconds,
        )
        last_live_eval = 0.0
        last_meter_push = 0.0
        was_active = self._mode == "active"

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=VAD_WINDOW_SAMPLES,
                channels=CHANNELS,
                dtype="float32",
                device=device,
            ) as stream:
                with self._lock:
                    self._mic_available = True
                    self._mic_error = None
                self.add_log("system", "Microphone stream opened (16 kHz mono).")
                self._notify_subscribers()

                while not self._stop_event.is_set():
                    if self._mode == "registering":
                        self._run_registration_inside_stream(stream)
                        vad.reset()
                        ww_accum = np.empty(0, dtype=np.int16)
                        last_live_eval = 0.0
                        continue

                    frames, overflowed = stream.read(VAD_WINDOW_SAMPLES)
                    if overflowed:
                        self.add_log("system", "Audio input buffer overflowed.", level="warn")

                    chunk = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
                    dbfs = compute_rms_dbfs(chunk)
                    level = max(0.0, min(1.0, (dbfs + 60.0) / 55.0))
                    now = time.monotonic()

                    with self._lock:
                        self._audio_dbfs = dbfs
                        self._audio_level = level
                        current_mode = self._mode

                    if now - last_meter_push >= 0.25:
                        last_meter_push = now
                        self._notify_subscribers()

                    if self.config.session.pause_mic_during_tts and self._tts_playing.is_set():
                        vad.reset()
                        ww_accum = np.empty(0, dtype=np.int16)
                        last_live_eval = 0.0
                        continue

                    if current_mode == "standby":
                        if was_active:
                            vad.reset()
                            ww_accum = np.empty(0, dtype=np.int16)
                            was_active = False

                        pcm16 = np.clip(chunk * 32767.0, -32768.0, 32767.0).astype(np.int16)
                        ww_accum = np.concatenate((ww_accum, pcm16)) if ww_accum.size else pcm16
                        while ww_accum.size >= WAKEWORD_CHUNK_SAMPLES:
                            ww_chunk = ww_accum[:WAKEWORD_CHUNK_SAMPLES]
                            ww_accum = ww_accum[WAKEWORD_CHUNK_SAMPLES:]
                            ww_ring_buffer.append(ww_chunk)
                            if self._wakeword_model is None:
                                continue
                            preds = self._wakeword_model.predict(
                                ww_chunk,
                                threshold={self._wakeword_key: self.config.wakeword.threshold},
                                debounce_time=self.config.wakeword.debounce_seconds,
                            )
                            score = float(preds.get(self._wakeword_key, 0.0))
                            if score >= self.config.wakeword.threshold:
                                self._wakeword_model.reset()
                                ww_accum = np.empty(0, dtype=np.int16)
                                pre_roll_pcm = ww_ring_buffer.snapshot()
                                ww_ring_buffer.clear()

                                ww_spk_res = None
                                if self._manager is not None and self._manager.num_speakers > 0 and pre_roll_pcm.size > 0:
                                    ww_spk_res = identify_speaker_from_wakeword_pcm(
                                        pre_roll_pcm,
                                        self._extractor,
                                        self._manager,
                                        vad_model_path=self._vad_path,
                                        threshold=self.config.speaker.threshold,
                                        min_margin=self.config.speaker.min_margin,
                                        vad_threshold=self.config.speaker.vad_threshold,
                                    )
                                    self._record_speaker_detection(ww_spk_res, stage="wakeword")

                                archived_spk_id = (
                                    slugify_speaker_name(ww_spk_res.speaker)
                                    if ww_spk_res is not None and ww_spk_res.matched and ww_spk_res.speaker
                                    else ("guest" if ww_spk_res is not None else None)
                                )
                                if ww_archive_active:
                                    try:
                                        archived = archive_wakeword_match(
                                            pre_roll_pcm,
                                            archive_dir=self.config.audio_archive.archive_dir,
                                            model_id=self._wakeword_name,
                                            phrase=self._wakeword_display,
                                            score=score,
                                            threshold=self.config.wakeword.threshold,
                                            debounce_seconds=self.config.wakeword.debounce_seconds,
                                            source="ui_engine",
                                            sample_rate=SAMPLE_RATE,
                                            channels=CHANNELS,
                                            speaker_id=archived_spk_id,
                                        )
                                        self.add_log("wakeword", f"Archived match audio: {archived.wav_path.name}")
                                    except Exception as exc:
                                        self.add_log("wakeword", f"Audio archive write failed: {exc}", level="warn")
                                self.add_log(
                                    "wakeword",
                                    f"Detected '{self._wakeword_display}' (score={score:.3f}).",
                                    level="success",
                                )
                                self.set_mode("active", reason=f"wake word '{self._wakeword_display}'")
                                break
                        continue

                    # Active listening mode (skip post-wakeword residual tail frames briefly)
                    if not was_active:
                        vad.reset()
                        last_live_eval = 0.0
                        was_active = True

                    if now < self._ignore_stt_until:
                        vad.reset()
                        continue

                    vad.accept_waveform(chunk)

                    if vad.is_speech_detected():
                        self.touch_activity()
                        if (now - last_live_eval) >= self.config.speaker.hop_seconds:
                            active_seg = np.asarray(vad.current_segment.samples, dtype=np.float32)
                            if active_seg.size >= min_spk_samples and self._manager and self._manager.num_speakers > 0:
                                last_live_eval = now
                                eval_slice = (
                                    active_seg[-window_samples:]
                                    if active_seg.size > window_samples
                                    else active_seg
                                )
                                live_res = classify_segment(
                                    samples=eval_slice,
                                    extractor=self._extractor,
                                    manager=self._manager,
                                    threshold=self.config.speaker.threshold,
                                    min_margin=self.config.speaker.min_margin,
                                    is_final=False,
                                )
                                self._record_speaker_detection(live_res, stage="live")
                    else:
                        last_live_eval = 0.0

                    while not vad.empty():
                        seg = vad.front
                        seg_samples = np.asarray(seg.samples, dtype=np.float32)
                        vad.pop()
                        if seg_samples.size > max_seg_samples:
                            seg_samples = seg_samples[-max_seg_samples:]

                        speaker_name = "Guest"
                        if seg_samples.size >= min_spk_samples and self._manager and self._manager.num_speakers > 0:
                            final_res = classify_segment(
                                samples=seg_samples,
                                extractor=self._extractor,
                                manager=self._manager,
                                threshold=self.config.speaker.threshold,
                                min_margin=self.config.speaker.min_margin,
                                is_final=True,
                            )
                            self._record_speaker_detection(final_res, stage="final")
                            if final_res is not None and final_res.matched and final_res.speaker:
                                speaker_name = final_res.speaker
                            else:
                                speaker_name = "Unknown"

                        if seg_samples.size >= min_stt_samples:
                            self.touch_activity()
                            try:
                                self._turn_queue.put_nowait(
                                    _AudioTurn(audio=seg_samples, text=None, speaker=speaker_name)
                                )
                            except queue.Full:
                                self.add_log("system", "Turn queue full; dropped utterance.", level="warn")

        except Exception as exc:
            with self._lock:
                self._mic_available = False
                self._mic_error = str(exc)
            self.add_log("system", f"Microphone stream error: {exc}", level="error")
            self._notify_subscribers()

    def _run_registration_inside_stream(self, stream: sd.InputStream) -> None:
        """Execute guided enrollment steps using the already-open audio InputStream."""
        with self._lock:
            state = dict(self._reg_state)
        speaker_name = state["speaker_name"]
        total_steps = int(state["total_steps"])
        prompts = list(state["prompts"])
        collision_mode = state["collision_mode"]
        min_speech_sec = float(self.config.speaker.enrollment_min_speech_seconds)
        max_rec_sec = float(self.config.speaker.enrollment_max_record_seconds)

        accepted_clips: list[np.ndarray] = []
        accepted_embeddings: list[np.ndarray] = []
        step_idx = 0

        while step_idx < total_steps and not self._stop_event.is_set():
            with self._lock:
                self._reg_state.update(
                    {
                        "current_step": step_idx + 1,
                        "prompt_text": prompts[step_idx],
                        "phase": "waiting_trigger",
                        "voiced_sec": 0.0,
                        "message": f"Sample {step_idx + 1}/{total_steps}: click 'Record Sample' and speak.",
                        "warning": None,
                    }
                )
            self._record_sample_trigger.clear()
            self._notify_subscribers()

            # Wait for user click to record this sample (while keeping stream drained)
            while not self._record_sample_trigger.is_set() and not self._stop_event.is_set():
                if self._record_abort_trigger.is_set():
                    return
                frames, _ = stream.read(VAD_WINDOW_SAMPLES)
                chunk = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
                dbfs = compute_rms_dbfs(chunk)
                with self._lock:
                    self._audio_dbfs = dbfs
                    self._audio_level = max(0.0, min(1.0, (dbfs + 60.0) / 55.0))
                self._notify_subscribers()

            if self._record_abort_trigger.is_set() or self._stop_event.is_set():
                return

            with self._lock:
                self._reg_state.update(
                    {
                        "phase": "recording",
                        "error": None,
                        "message": f"Listening... speak naturally for ~{min_speech_sec:.1f}s and pause.",
                    }
                )
            self._notify_subscribers()

            vad = create_vad(
                vad_model_path=self._vad_path,
                threshold=self.config.speaker.vad_threshold,
                min_silence_duration=REGISTRATION_TRAILING_SILENCE_SECONDS,
                min_speech_duration=0.25,
                max_speech_duration=max_rec_sec,
                buffer_size_in_seconds=max_rec_sec + 10.0,
            )
            raw_chunks: list[np.ndarray] = []
            voiced_samples = 0
            saw_speech_end = False
            started = time.monotonic()

            while not self._stop_event.is_set() and not self._record_abort_trigger.is_set():
                frames, _ = stream.read(VAD_WINDOW_SAMPLES)
                chunk = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
                raw_chunks.append(chunk)
                vad.accept_waveform(chunk)

                speech_active = vad.is_speech_detected()
                while not vad.empty():
                    voiced_samples += len(vad.front.samples)
                    vad.pop()
                    saw_speech_end = True

                active_len = len(vad.current_segment.samples) if speech_active else 0
                current_voiced = (voiced_samples + active_len) / float(SAMPLE_RATE)
                dbfs = compute_rms_dbfs(chunk)

                with self._lock:
                    self._audio_dbfs = dbfs
                    self._audio_level = max(0.0, min(1.0, (dbfs + 60.0) / 55.0))
                    self._reg_state["voiced_sec"] = round(current_voiced, 2)
                self._notify_subscribers()

                if saw_speech_end and not speech_active and current_voiced >= min_speech_sec:
                    break
                if (time.monotonic() - started) >= max_rec_sec:
                    break

            if self._record_abort_trigger.is_set() or self._stop_event.is_set():
                return

            with self._lock:
                self._reg_state["phase"] = "processing"
            self._notify_subscribers()

            raw_audio = np.ascontiguousarray(np.concatenate(raw_chunks), dtype=np.float32) if raw_chunks else np.empty(0, dtype=np.float32)
            voiced = extract_voiced_audio(
                raw_audio,
                self._vad_path,
                vad_threshold=self.config.speaker.vad_threshold,
            )
            voiced_sec = voiced.size / float(SAMPLE_RATE)
            rms_dbfs = compute_rms_dbfs(voiced if voiced.size else raw_audio)

            if voiced_sec < MIN_ACCEPTABLE_SPEECH_SECONDS:
                msg = f"Only {voiced_sec:.1f}s of clear speech detected (need >= {MIN_ACCEPTABLE_SPEECH_SECONDS:.1f}s)."
                with self._lock:
                    self._reg_state["error"] = msg
                self.add_log("register", f"Sample rejected: {msg}", level="warn")
                continue

            if rms_dbfs <= MIN_RMS_DBFS:
                msg = f"Signal too quiet ({rms_dbfs:.1f} dBFS)."
                with self._lock:
                    self._reg_state["error"] = msg
                self.add_log("register", f"Sample rejected: {msg}", level="warn")
                continue

            emb = compute_embedding(self._extractor, voiced)
            if accepted_embeddings:
                mean_sim = float(np.mean([cosine_similarity(emb, prev) for prev in accepted_embeddings]))
                if mean_sim < SELF_CONSISTENCY_WARN_THRESHOLD:
                    warn_msg = (
                        f"Sample consistency looks low (cosine={mean_sim:.3f} < "
                        f"{SELF_CONSISTENCY_WARN_THRESHOLD:.2f}). Keep or retry?"
                    )
                    self._consistency_decision = None
                    self._consistency_event.clear()
                    with self._lock:
                        self._reg_state.update(
                            {
                                "phase": "warning_choice",
                                "warning": warn_msg,
                                "message": warn_msg,
                            }
                        )
                    self._notify_subscribers()
                    while not self._consistency_event.is_set() and not self._stop_event.is_set():
                        if self._record_abort_trigger.is_set():
                            return
                        stream.read(VAD_WINDOW_SAMPLES)
                    if self._consistency_decision != "keep":
                        self.add_log("register", "User chose to re-record inconsistent sample.", level="info")
                        continue

            accepted_clips.append(voiced)
            accepted_embeddings.append(emb)
            with self._lock:
                self._reg_state["captured_durations"].append(round(voiced_sec, 2))
            self.add_log(
                "register",
                f"Captured sample {step_idx + 1}/{total_steps} for '{speaker_name}' ({voiced_sec:.1f}s, {rms_dbfs:.1f} dBFS).",
            )
            step_idx += 1

        if len(accepted_clips) == total_steps:
            self._persist_ui_registration(speaker_name, collision_mode, accepted_clips)

    def _persist_ui_registration(
        self,
        speaker_name: str,
        collision_mode: str,
        captured_clips: list[np.ndarray],
    ) -> None:
        profiles_data = load_profiles(self.config.speaker.profiles_path)
        speakers = profiles_data.setdefault("speakers", {})
        now = utc_now_iso()
        slug = slugify_speaker_name(speaker_name)
        speaker_rec_dir = self.config.speaker.recordings_dir / slug

        if collision_mode == "replace" or speaker_name not in speakers:
            if collision_mode == "replace" and speaker_rec_dir.is_dir():
                shutil.rmtree(speaker_rec_dir)
            entry: dict[str, Any] = {
                "created_at": now,
                "updated_at": now,
                "samples": [],
                "embeddings": {},
            }
            start_idx = 1
        else:
            entry = speakers[speaker_name]
            entry["updated_at"] = now
            start_idx = len(entry.setdefault("samples", [])) + 1

        new_vectors: list[np.ndarray] = []
        for offset, voiced in enumerate(captured_clips):
            sample_num = start_idx + offset
            wav_path = speaker_rec_dir / f"sample_{sample_num:03d}.wav"
            save_wav_16k_mono(wav_path, voiced)
            entry.setdefault("samples", []).append(
                {
                    "duration_sec": round(voiced.size / float(SAMPLE_RATE), 3),
                    "recorded_at": now,
                    "wav": format_stored_path(wav_path),
                }
            )
            new_vectors.append(compute_embedding(self._extractor, voiced))

        existing_block = (entry.get("embeddings") or {}).get(self._speaker_model_id)
        if collision_mode == "append" and existing_block and int(existing_block.get("dim", 0)) == self._extractor.dim:
            prior = [np.asarray(v, dtype=np.float32) for v in existing_block.get("vectors", [])]
            all_vectors = prior + new_vectors
        elif collision_mode == "append":
            prior_recomputed = recompute_embeddings_from_wavs(
                speaker_name=speaker_name,
                speaker_entry={**entry, "samples": entry.get("samples", [])[:-len(captured_clips)]},
                model_id=self._speaker_model_id,
                extractor=self._extractor,
                vad_model_path=self._vad_path,
            )
            all_vectors = prior_recomputed + new_vectors
        else:
            all_vectors = new_vectors

        upsert_model_embeddings(entry, self._speaker_model_id, all_vectors)
        centroid = np.asarray(entry["embeddings"][self._speaker_model_id]["centroid"], dtype=np.float32)

        for other_name, other_entry in speakers.items():
            if other_name == speaker_name:
                continue
            other_block = (other_entry.get("embeddings") or {}).get(self._speaker_model_id)
            if not other_block or not other_block.get("centroid"):
                continue
            other_centroid = np.asarray(other_block["centroid"], dtype=np.float32)
            if other_centroid.size == centroid.size:
                sim = cosine_similarity(centroid, other_centroid)
                if sim >= CROSS_SPEAKER_WARN_THRESHOLD:
                    self.add_log(
                        "register",
                        f"Warning: '{speaker_name}' sounds close to '{other_name}' (cosine={sim:.3f}).",
                        level="warn",
                    )

        speakers[speaker_name] = entry
        save_profiles(profiles_data, self.config.speaker.profiles_path)

        self.add_log(
            "register",
            f"Completed registration for '{speaker_name}' ({len(all_vectors)} total sample(s)).",
            level="success",
        )
        with self._lock:
            self._reg_state = {"active": False, "phase": "done", "speaker_name": speaker_name}
            self._mode = "active"
            self._activity_phase = "listening"
        self.touch_activity()
        self.reload_speakers()
