"""Configuration loading and path resolution for the Aiona testing UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UI_CONFIG_PATH = REPO_ROOT / "config" / "ui.json"
_CONFIG_WRITE_LOCK = threading.Lock()


def resolve_repo_path(path_value: str | Path) -> Path:
    """Resolve a path relative to REPO_ROOT unless already absolute."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    open_browser: bool = True


@dataclass(frozen=True)
class SessionConfig:
    inactivity_timeout_seconds: float = 60.0
    start_in_standby: bool = True
    audio_device: Optional[str | int] = None
    pause_mic_during_tts: bool = True


@dataclass(frozen=True)
class WakewordConfig:
    model: str = "aiona"
    models_dir: Path = REPO_ROOT / "models" / "wakeword"
    threshold: float = 0.5
    debounce_seconds: float = 2.0


@dataclass(frozen=True)
class AudioArchiveConfig:
    enabled: Optional[bool] = None
    archive_dir: Path = REPO_ROOT / "data" / "audio_archive"
    capture_wakeword_matches: bool = True
    capture_utterances: bool = True
    wakeword_pre_roll_seconds: float = 2.0


@dataclass(frozen=True)
class SpeakerConfig:
    model: str = "wespeaker-resnet34-lm"
    models_dir: Path = REPO_ROOT / "models" / "speaker"
    profiles_path: Path = REPO_ROOT / "models" / "speaker" / "profiles.json"
    recordings_dir: Path = REPO_ROOT / "models" / "speaker" / "recordings"
    threshold: float = 0.55
    min_margin: float = 0.03
    vad_threshold: float = 0.5
    min_speech_seconds: float = 1.0
    window_seconds: float = 3.0
    hop_seconds: float = 1.0
    min_silence_seconds: float = 0.45
    recent_window_seconds: float = 20.0
    enrollment_samples: int = 4
    enrollment_min_speech_seconds: float = 2.5
    enrollment_max_record_seconds: float = 12.0
    enrollment_language: str = "mixed"


@dataclass(frozen=True)
class SttConfig:
    model: str = "whisper-large-v3"
    models_dir: Path = REPO_ROOT / "models" / "stt"
    language: str = ""
    language_candidates: str = "de,en"
    num_threads: int = 4
    vad_threshold: float = 0.5
    min_speech_seconds: float = 0.45
    min_silence_seconds: float = 0.7
    max_utterance_seconds: float = 20.0


@dataclass(frozen=True)
class AssistantConfig:
    name: str = "Aiona"
    tagline: str = "The omnipresent intelligence that permeates and connects everything."
    personality: str = "Helpful, warm, concise, and grounded local voice assistant."
    languages: tuple[str, ...] = ("German", "English")
    include_runtime_context: bool = True
    extra_facts: tuple[str, ...] = ()


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "gpt-oss:20b"
    system_prompt: str = (
        "Answer concisely in natural spoken sentences suitable for text-to-speech, "
        "matching the user's language (German or English). "
        "Avoid markdown tables or code blocks unless asked."
    )
    temperature: float = 0.7
    timeout_seconds: float = 120.0
    history_turns: int = 10
    strip_thinking_for_tts: bool = True


@dataclass(frozen=True)
class TtsConfig:
    voice: str = "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx"
    voices_by_language: dict[str, str] = field(
        default_factory=lambda: {
            "de": "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
            "en": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        }
    )
    voices_dir: Path = REPO_ROOT / "models" / "piper_voices"
    length_scale: float = 1.0
    noise_scale: float = 0.667
    noise_w_scale: float = 0.8
    chatterbox_cache_dir: Path = REPO_ROOT / "models" / "chatterbox"
    chatterbox_device: str = "auto"
    chatterbox_exaggeration: float = 0.5
    chatterbox_cfg_weight: float = 0.5
    chatterbox_temperature: float = 0.8
    chatterbox_audio_prompt: Optional[str] = None
    chatterbox_audio_prompts_by_language: dict[str, str] = field(default_factory=dict)
    auto_select_voice_by_language: bool = True
    play_audio: bool = True


@dataclass(frozen=True)
class UiDisplayConfig:
    type: str = "web"
    title: str = "Aiona Test Console"
    max_log_entries: int = 500


def normalize_ui_type(value: str) -> str:
    """Normalize supported UI frontend identifiers."""
    normalized = value.strip().lower()
    if normalized in {"desktop", "qt", "pyside6"}:
        return "pyside6"
    if normalized == "web":
        return "web"
    raise ValueError(f"Unsupported UI type '{value}'. Choose 'web' or 'pyside6'.")


@dataclass(frozen=True)
class UiConfig:
    config_path: Path
    server: ServerConfig = field(default_factory=ServerConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    wakeword: WakewordConfig = field(default_factory=WakewordConfig)
    audio_archive: AudioArchiveConfig = field(default_factory=AudioArchiveConfig)
    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    ui: UiDisplayConfig = field(default_factory=UiDisplayConfig)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    val = raw.get(name)
    return val if isinstance(val, dict) else {}


def load_ui_config(config_path: Optional[Path] = None) -> UiConfig:
    """Load config/ui.json (or custom path) with validated defaults."""
    resolved_cfg_path = (config_path or DEFAULT_UI_CONFIG_PATH).expanduser().resolve()
    raw: dict[str, Any] = {}
    if resolved_cfg_path.is_file():
        with open(resolved_cfg_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected JSON object in UI config: {resolved_cfg_path}")
        raw = loaded

    srv = _section(raw, "server")
    ses = _section(raw, "session")
    wk = _section(raw, "wakeword")
    arch = _section(raw, "audio_archive")
    spk = _section(raw, "speaker")
    stt = _section(raw, "stt")
    asst = _section(raw, "assistant")
    oll = _section(raw, "ollama")
    tts = _section(raw, "tts")
    disp = _section(raw, "ui")

    default_lang_voices = TtsConfig().voices_by_language
    raw_lang_voices = tts.get("voices_by_language")
    voices_by_lang = (
        {str(k): str(v) for k, v in raw_lang_voices.items()}
        if isinstance(raw_lang_voices, dict)
        else dict(default_lang_voices)
    )

    def _norm_cb_prompt(raw_val: Any, allow_auto: bool = False) -> Optional[str]:
        if raw_val is None:
            return None
        text = str(raw_val).strip()
        if not text:
            return None
        lower = text.lower()
        if lower == "auto":
            return "auto" if allow_auto else None
        if lower in {"builtin", "none"} or lower.startswith("preset:"):
            return lower
        return str(resolve_repo_path(text))

    raw_cb_prompts = tts.get("chatterbox_audio_prompts_by_language")
    cb_prompts_by_lang: dict[str, str] = {}
    if isinstance(raw_cb_prompts, dict):
        for lang_k, prompt_v in raw_cb_prompts.items():
            norm_p = _norm_cb_prompt(prompt_v, allow_auto=True)
            if norm_p:
                cb_prompts_by_lang[str(lang_k).strip().lower()] = norm_p

    raw_langs = asst.get("languages")
    langs_tuple = (
        tuple(str(item) for item in raw_langs if str(item).strip())
        if isinstance(raw_langs, list)
        else AssistantConfig.languages
    )
    raw_facts = asst.get("extra_facts")
    facts_tuple = (
        tuple(str(item) for item in raw_facts if str(item).strip())
        if isinstance(raw_facts, list)
        else ()
    )

    return UiConfig(
        config_path=resolved_cfg_path,
        server=ServerConfig(
            host=str(srv.get("host", "127.0.0.1")),
            port=int(srv.get("port", 8765)),
            open_browser=bool(srv.get("open_browser", True)),
        ),
        session=SessionConfig(
            inactivity_timeout_seconds=float(ses.get("inactivity_timeout_seconds", 60.0)),
            start_in_standby=bool(ses.get("start_in_standby", True)),
            audio_device=ses.get("audio_device"),
            pause_mic_during_tts=bool(ses.get("pause_mic_during_tts", True)),
        ),
        wakeword=WakewordConfig(
            model=str(wk.get("model", "aiona")),
            models_dir=resolve_repo_path(wk.get("models_dir", "models/wakeword")),
            threshold=float(wk.get("threshold", 0.5)),
            debounce_seconds=float(wk.get("debounce_seconds", 2.0)),
        ),
        audio_archive=AudioArchiveConfig(
            enabled=arch["enabled"] if isinstance(arch.get("enabled"), bool) else None,
            archive_dir=resolve_repo_path(arch.get("archive_dir", "data/audio_archive")),
            capture_wakeword_matches=bool(arch.get("capture_wakeword_matches", True)),
            capture_utterances=bool(arch.get("capture_utterances", True)),
            wakeword_pre_roll_seconds=float(arch.get("wakeword_pre_roll_seconds", 2.0)),
        ),
        speaker=SpeakerConfig(
            model=str(spk.get("model", "wespeaker-resnet34-lm")),
            models_dir=resolve_repo_path(spk.get("models_dir", "models/speaker")),
            profiles_path=resolve_repo_path(spk.get("profiles_path", "models/speaker/profiles.json")),
            recordings_dir=resolve_repo_path(spk.get("recordings_dir", "models/speaker/recordings")),
            threshold=float(spk.get("threshold", 0.55)),
            min_margin=float(spk.get("min_margin", 0.03)),
            vad_threshold=float(spk.get("vad_threshold", 0.5)),
            min_speech_seconds=float(spk.get("min_speech_seconds", 1.0)),
            window_seconds=float(spk.get("window_seconds", 3.0)),
            hop_seconds=float(spk.get("hop_seconds", 1.0)),
            min_silence_seconds=float(spk.get("min_silence_seconds", 0.45)),
            recent_window_seconds=float(spk.get("recent_window_seconds", 20.0)),
            enrollment_samples=int(spk.get("enrollment_samples", 4)),
            enrollment_min_speech_seconds=float(spk.get("enrollment_min_speech_seconds", 2.5)),
            enrollment_max_record_seconds=float(spk.get("enrollment_max_record_seconds", 12.0)),
            enrollment_language=str(spk.get("enrollment_language", "mixed")),
        ),
        stt=SttConfig(
            model=str(stt.get("model", "whisper-large-v3")),
            models_dir=resolve_repo_path(stt.get("models_dir", "models/stt")),
            language=str(stt.get("language", "")),
            language_candidates=str(stt.get("language_candidates", "de,en")),
            num_threads=int(stt.get("num_threads", 4)),
            vad_threshold=float(stt.get("vad_threshold", 0.5)),
            min_speech_seconds=float(stt.get("min_speech_seconds", 0.45)),
            min_silence_seconds=float(stt.get("min_silence_seconds", 0.7)),
            max_utterance_seconds=float(stt.get("max_utterance_seconds", 20.0)),
        ),
        assistant=AssistantConfig(
            name=str(asst.get("name", AssistantConfig.name)),
            tagline=str(asst.get("tagline", AssistantConfig.tagline)),
            personality=str(asst.get("personality", AssistantConfig.personality)),
            languages=langs_tuple,
            include_runtime_context=bool(asst.get("include_runtime_context", True)),
            extra_facts=facts_tuple,
        ),
        ollama=OllamaConfig(
            base_url=str(oll.get("base_url", "http://127.0.0.1:11434")).rstrip("/"),
            model=str(oll.get("model", "gpt-oss:20b")),
            system_prompt=str(oll.get("system_prompt", OllamaConfig.system_prompt)),
            temperature=float(oll.get("temperature", 0.7)),
            timeout_seconds=float(oll.get("timeout_seconds", 120.0)),
            history_turns=int(oll.get("history_turns", 10)),
            strip_thinking_for_tts=bool(oll.get("strip_thinking_for_tts", True)),
        ),
        tts=TtsConfig(
            voice=str(tts.get("voice", TtsConfig.voice)),
            voices_by_language=voices_by_lang,
            voices_dir=resolve_repo_path(tts.get("voices_dir", "models/piper_voices")),
            length_scale=float(tts.get("length_scale", 1.0)),
            noise_scale=float(tts.get("noise_scale", 0.667)),
            noise_w_scale=float(tts.get("noise_w_scale", 0.8)),
            chatterbox_cache_dir=resolve_repo_path(tts.get("chatterbox_cache_dir", "models/chatterbox")),
            chatterbox_device=str(tts.get("chatterbox_device", "auto")),
            chatterbox_exaggeration=float(tts.get("chatterbox_exaggeration", 0.5)),
            chatterbox_cfg_weight=float(tts.get("chatterbox_cfg_weight", 0.5)),
            chatterbox_temperature=float(tts.get("chatterbox_temperature", 0.8)),
            chatterbox_audio_prompt=_norm_cb_prompt(tts.get("chatterbox_audio_prompt")),
            chatterbox_audio_prompts_by_language=cb_prompts_by_lang,
            auto_select_voice_by_language=bool(tts.get("auto_select_voice_by_language", True)),
            play_audio=bool(tts.get("play_audio", True)),
        ),
        ui=UiDisplayConfig(
            type=normalize_ui_type(str(disp.get("type", "web"))),
            title=str(disp.get("title", "Aiona Test Console")),
            max_log_entries=int(disp.get("max_log_entries", 500)),
        ),
    )


def _deep_merge_dict(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(target.get(key), dict):
            _deep_merge_dict(target[key], val)
        else:
            target[key] = val
    return target


def save_ui_config_updates(config_path: Path, updates: dict[str, Any]) -> None:
    """Thread-safely merge updated settings into config/ui.json (atomic write)."""
    resolved = config_path.expanduser().resolve()
    with _CONFIG_WRITE_LOCK:
        existing: dict[str, Any] = {}
        if resolved.is_file():
            with open(resolved, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                existing = loaded

        merged = _deep_merge_dict(existing, updates)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = resolved.with_name(f".{resolved.name}.tmp")
        tmp_path.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, resolved)
