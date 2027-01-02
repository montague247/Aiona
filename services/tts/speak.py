"""Reusable Piper TTS synthesis, playback, and CLI test service for Aiona."""

from __future__ import annotations

import argparse
import io
import inspect
from pathlib import Path
import re
import sys
import threading
import unicodedata
from typing import Callable, Optional
import wave

from huggingface_hub import hf_hub_download
import numpy as np
import sounddevice as sd

try:
    from piper_tts import PiperVoice, SynthesisConfig
except ImportError:  # pragma: no cover
    from piper import PiperVoice, SynthesisConfig  # type: ignore[no-redef]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tts.chatterbox_engine import (
    CHATTERBOX_SUPPORTED_LANGUAGES,
    DEFAULT_CHATTERBOX_CACHE,
    ChatterboxEngine,
    is_chatterbox_installed,
    is_chatterbox_v3_cached,
    parse_chatterbox_voice_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOICES_DIR = REPO_ROOT / "models" / "piper_voices"
DEFAULT_SPEAKER_RECORDINGS_DIR = REPO_ROOT / "models" / "speaker" / "recordings"
PIPER_VOICES_REPO = "rhasspy/piper-voices"

VOICE_PRESETS: dict[str, str] = {
    "de-thorsten": "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
    "de-thorsten-emotional": "de/de_DE/thorsten_emotional/medium/de_DE-thorsten_emotional-medium.onnx",
    "de-kerstin": "de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx",
    "de-eva_k": "de/de_DE/eva_k/x_low/de_DE-eva_k-x_low.onnx",
    "de-karlsson": "de/de_DE/karlsson/low/de_DE-karlsson-low.onnx",
    "de-ramona": "de/de_DE/ramona/low/de_DE-ramona-low.onnx",
    "en-lessac": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "en-amy": "en/en_US/amy/medium/en_US-amy-medium.onnx",
    "en-ryan": "en/en_US/ryan/medium/en_US-ryan-medium.onnx",
    "en-alba": "en/en_GB/alba/medium/en_GB-alba-medium.onnx",
    "en-cori": "en/en_GB/cori/medium/en_GB-cori-medium.onnx",
}
DEFAULT_VOICE = VOICE_PRESETS["de-thorsten"]
CHATTERBOX_UI_LANGUAGES = ("de", "en", "fr", "es", "it", "pt", "nl", "pl", "ja", "zh")

# Female Piper reference voices used to synthesize cached female prompts for Chatterbox.
# Prefer medium-quality 22 kHz voices first to avoid low-rate vocoder nasality.
CHATTERBOX_PROMPT_PRESETS: dict[str, tuple[str, str, str]] = {
    "preset:amy": (
        "Amy (warm female, medium)",
        "en/en_US/amy/medium/en_US-amy-medium.onnx",
        "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural voice across every topic.",
    ),
    "preset:hfc_female": (
        "HFC Female (bright female, medium)",
        "en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx",
        "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural female voice.",
    ),
    "preset:cori": (
        "Cori (UK female, medium)",
        "en/en_GB/cori/medium/en_GB-cori-medium.onnx",
        "Hello, I am Aiona. I am delighted to assist you today with a clear and expressive voice.",
    ),
    "preset:kerstin": (
        "Kerstin (German alto, medium)",
        "de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx",
        "Hallo, ich bin Aiona. Es freut mich sehr, dir heute mit einer klaren und ruhigen Stimme helfen zu können.",
    ),
    "preset:ramona": (
        "Ramona (German low)",
        "de/de_DE/ramona/low/de_DE-ramona-low.onnx",
        "Hallo, ich bin Aiona. Es freut mich sehr, dir heute mit einer klaren und freundlichen Stimme helfen zu können.",
    ),
}

CHATTERBOX_FEMALE_PROMPT_SOURCES: dict[str, tuple[tuple[str, str], ...]] = {
    "de": (
        (
            "en/en_US/amy/medium/en_US-amy-medium.onnx",
            "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural voice across every topic.",
        ),
        (
            "en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx",
            "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural female voice.",
        ),
        (
            "de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx",
            "Hallo, ich bin Aiona. Es freut mich sehr, dir heute mit einer klaren und ruhigen Stimme helfen zu können.",
        ),
        (
            "de/de_DE/ramona/low/de_DE-ramona-low.onnx",
            "Hallo, ich bin Aiona. Es freut mich sehr, dir heute mit einer klaren und freundlichen Stimme helfen zu können.",
        ),
    ),
    "default": (
        (
            "en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx",
            "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural female voice.",
        ),
        (
            "en/en_US/amy/medium/en_US-amy-medium.onnx",
            "Hello, I am Aiona. I am happy to help you today with a warm, clear, and natural voice across every topic.",
        ),
        (
            "de/de_DE/kerstin/medium/de_DE-kerstin-medium.onnx",
            "Hallo, ich bin Aiona. Es freut mich sehr, dir heute mit einer klaren und ruhigen Stimme helfen zu können.",
        ),
    ),
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_MARKDOWN_DECOR_RE = re.compile(r"[`*_#]+")


def clean_text_for_speech(text: str, strip_thinking: bool = True) -> str:
    """Normalize AI or user text into clean spoken prose suitable for TTS."""
    cleaned = _THINK_BLOCK_RE.sub(" ", text) if strip_thinking else text
    cleaned = _MARKDOWN_DECOR_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def infer_voice_language(voice_spec: str) -> Optional[str]:
    """Infer the 2-letter ISO language code from a Piper or Chatterbox voice spec."""
    spec = (voice_spec or "").strip()
    if not spec:
        return None
    cb_spec = parse_chatterbox_voice_spec(spec)
    if cb_spec is not None:
        return cb_spec[1]

    resolved = VOICE_PRESETS.get(spec, spec)
    name = Path(resolved).name.lower()
    stem = resolved.lower()
    for candidate in (name, stem):
        match = re.match(r"^([a-z]{2})(?:[_/-]|$)", candidate)
        if match:
            return match.group(1)
    return None


def adapt_voice_for_language(
    voice_spec: str,
    target_language: str,
    voices_by_language: Optional[dict[str, str]] = None,
) -> str:
    """Return a voice spec matching `target_language` while preserving engine/speaker preference."""
    lang = (target_language or "").strip().lower().split("-")[0].split("_")[0]
    if not lang:
        return voice_spec

    cb_spec = parse_chatterbox_voice_spec(voice_spec)
    if cb_spec is not None:
        t3_model, _ = cb_spec
        if lang in CHATTERBOX_SUPPORTED_LANGUAGES:
            return f"chatterbox-{t3_model}:{lang}"

    if infer_voice_language(voice_spec) == lang:
        return voice_spec

    lang_map = {k.lower(): v for k, v in (voices_by_language or {}).items()}
    if lang in lang_map:
        return lang_map[lang]

    for preset_name, rel_path in VOICE_PRESETS.items():
        if preset_name.startswith(f"{lang}-"):
            return rel_path

    if lang in CHATTERBOX_SUPPORTED_LANGUAGES and is_chatterbox_installed():
        return f"chatterbox-v3:{lang}"

    return voice_spec


def _normalize_phonemes_for_voice(
    phonemes: list[str],
    phoneme_id_map: dict[str, list[int]],
) -> list[str]:
    """Recompose NFD combining marks (e.g. 'c' + '\\u0327' -> 'ç') when expected."""
    normalized: list[str] = []
    for phoneme in phonemes:
        if (
            normalized
            and len(phoneme) == 1
            and unicodedata.combining(phoneme)
            and phoneme not in phoneme_id_map
        ):
            combined = unicodedata.normalize("NFC", normalized[-1] + phoneme)
            if combined in phoneme_id_map:
                normalized[-1] = combined
                continue
        normalized.append(phoneme)
    return normalized


class PiperTtsService:
    """Thread-safe Piper & Chatterbox Multilingual V3 TTS synthesizer and audio player."""

    def __init__(
        self,
        voices_dir: Path = DEFAULT_VOICES_DIR,
        chatterbox_cache_dir: Path = DEFAULT_CHATTERBOX_CACHE,
        chatterbox_device: str = "auto",
    ) -> None:
        self.voices_dir = voices_dir
        self.chatterbox_cache_dir = chatterbox_cache_dir
        self.chatterbox_device = chatterbox_device
        self._lock = threading.Lock()
        self._voice_cache: dict[Path, PiperVoice] = {}
        self._chatterbox_engines: dict[str, ChatterboxEngine] = {}

    def close(self) -> None:
        """Release any loaded Chatterbox model instances."""
        with self._lock:
            engines = list(self._chatterbox_engines.values())
            self._chatterbox_engines.clear()
        for engine in engines:
            engine.close()

    def _get_chatterbox_engine(self, t3_model: str = "v3") -> ChatterboxEngine:
        with self._lock:
            engine = self._chatterbox_engines.get(t3_model)
            if engine is None:
                engine = ChatterboxEngine(
                    cache_dir=self.chatterbox_cache_dir,
                    device=self.chatterbox_device,
                    t3_model=t3_model,
                )
                self._chatterbox_engines[t3_model] = engine
            return engine

    def list_available_voices(self) -> list[dict[str, str | bool]]:
        """Return built-in Piper/Chatterbox presets and locally cached Piper .onnx voices."""
        entries: dict[str, dict[str, str | bool]] = {}

        if self.voices_dir.is_dir():
            for path in sorted(self.voices_dir.rglob("*.onnx")):
                rel = path.relative_to(self.voices_dir).as_posix()
                entries[rel] = {
                    "id": rel,
                    "label": path.stem,
                    "downloaded": True,
                }

        for preset_name, rel_path in VOICE_PRESETS.items():
            downloaded = (self.voices_dir / rel_path).is_file()
            if rel_path in entries:
                entries[rel_path]["preset"] = preset_name
                entries[rel_path]["label"] = f"{preset_name} ({Path(rel_path).stem})"
            else:
                entries[rel_path] = {
                    "id": rel_path,
                    "preset": preset_name,
                    "label": f"{preset_name} ({Path(rel_path).stem})",
                    "downloaded": downloaded,
                }

        cb_ready = is_chatterbox_installed() and is_chatterbox_v3_cached(
            self.chatterbox_cache_dir
        )
        for lang_code in CHATTERBOX_UI_LANGUAGES:
            lang_name = CHATTERBOX_SUPPORTED_LANGUAGES.get(lang_code, lang_code.upper())
            voice_id = f"chatterbox-v3:{lang_code}"
            entries[voice_id] = {
                "id": voice_id,
                "preset": voice_id,
                "label": f"Chatterbox Multilingual V3 ({lang_name})",
                "downloaded": cb_ready,
            }

        return list(entries.values())

    def resolve_voice_path(self, voice_spec: str) -> tuple[str, Path]:
        """Resolve preset, relative HuggingFace voice path, or local .onnx path."""
        spec = voice_spec.strip() or DEFAULT_VOICE
        rel_or_path = VOICE_PRESETS.get(spec, spec)

        candidate = Path(rel_or_path).expanduser()
        if candidate.is_file():
            return candidate.stem, candidate.resolve()

        local_in_dir = self.voices_dir / rel_or_path
        if local_in_dir.is_file():
            return rel_or_path, local_in_dir

        if "/" not in rel_or_path and "\\" not in rel_or_path and self.voices_dir.is_dir():
            stem_target = rel_or_path[:-5] if rel_or_path.endswith(".onnx") else rel_or_path
            for match in self.voices_dir.rglob("*.onnx"):
                if match.stem == stem_target:
                    return match.relative_to(self.voices_dir).as_posix(), match

        # Download from rhasspy/piper-voices HuggingFace repo
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        rel_onnx = rel_or_path if rel_or_path.endswith(".onnx") else f"{rel_or_path}.onnx"
        onnx_path = Path(
            hf_hub_download(
                repo_id=PIPER_VOICES_REPO,
                filename=rel_onnx,
                local_dir=str(self.voices_dir),
            )
        )
        json_path = self.voices_dir / f"{rel_onnx}.json"
        if not json_path.is_file():
            hf_hub_download(
                repo_id=PIPER_VOICES_REPO,
                filename=f"{rel_onnx}.json",
                local_dir=str(self.voices_dir),
            )
        return rel_onnx, onnx_path

    def load_voice(self, voice_spec: str) -> tuple[str, PiperVoice]:
        """Load and cache a PiperVoice instance."""
        resolved_id, model_path = self.resolve_voice_path(voice_spec)
        with self._lock:
            voice = self._voice_cache.get(model_path)
            if voice is None:
                voice = PiperVoice.load(str(model_path))
                self._voice_cache[model_path] = voice
        return resolved_id, voice

    def list_chatterbox_prompt_options(self) -> list[dict[str, str]]:
        """Return selectable Chatterbox reference prompt presets and local prompt WAV files."""
        options: list[dict[str, str]] = [
            {"id": "auto", "label": "Auto (Clean Female)"},
        ]
        for preset_id, (label, rel_voice, _) in CHATTERBOX_PROMPT_PRESETS.items():
            suffix = "" if (self.voices_dir / rel_voice).is_file() else " (download on use)"
            options.append({"id": preset_id, "label": f"{label}{suffix}"})

        custom_dirs = [
            self.chatterbox_cache_dir / "custom_prompts",
            DEFAULT_SPEAKER_RECORDINGS_DIR,
        ]
        seen: set[str] = set()
        for base_dir in custom_dirs:
            if not base_dir.is_dir():
                continue
            for wav in sorted(base_dir.rglob("*.wav")):
                rel_or_abs = str(wav.resolve())
                if rel_or_abs in seen:
                    continue
                seen.add(rel_or_abs)
                try:
                    label_name = wav.relative_to(REPO_ROOT).as_posix()
                except ValueError:
                    label_name = wav.name
                options.append({"id": rel_or_abs, "label": f"WAV: {label_name}"})

        options.append({"id": "builtin", "label": "Built-in (Chatterbox conds.pt)"})
        return options

    def _synthesize_cached_prompt(
        self,
        cache_name: str,
        rel_voice: str,
        sample_text: str,
    ) -> Path:
        prompts_dir = self.chatterbox_cache_dir / "female_prompts"
        voice_stem = Path(rel_voice).stem
        target_wav = prompts_dir / f"{cache_name}_{voice_stem}.wav"
        if target_wav.is_file() and target_wav.stat().st_size > 4096:
            return target_wav
        self.synthesize_to_wav(
            text=sample_text,
            output_path=target_wav,
            voice_spec=rel_voice,
        )
        return target_wav

    def _get_default_chatterbox_female_prompt(self, lang_id: str) -> Optional[Path]:
        """Return a cached female speaker reference WAV for the requested Chatterbox language."""
        key = lang_id.strip().lower()
        candidates = CHATTERBOX_FEMALE_PROMPT_SOURCES.get(
            key, CHATTERBOX_FEMALE_PROMPT_SOURCES["default"]
        )
        # Prefer locally cached medium-quality Piper voices first so synthesis works offline cleanly.
        ordered = sorted(
            candidates,
            key=lambda item: 0 if (self.voices_dir / item[0]).is_file() else 1,
        )
        for rel_voice, sample_text in ordered:
            try:
                wav_path = self._synthesize_cached_prompt(key, rel_voice, sample_text)
                if wav_path.is_file() and wav_path.stat().st_size > 4096:
                    return wav_path
            except Exception:
                continue
        return None

    def resolve_chatterbox_prompt(
        self,
        prompt_spec: Optional[Path | str],
        lang_id: str,
    ) -> Optional[Path]:
        """Resolve 'auto'/None, 'builtin', 'preset:<name>', or a WAV path for Chatterbox."""
        if prompt_spec is None:
            return self._get_default_chatterbox_female_prompt(lang_id)

        spec_str = str(prompt_spec).strip()
        lower = spec_str.lower()
        if not spec_str or lower == "auto":
            return self._get_default_chatterbox_female_prompt(lang_id)
        if lower in {"builtin", "none"}:
            return None
        if lower in CHATTERBOX_PROMPT_PRESETS:
            _, rel_voice, sample_text = CHATTERBOX_PROMPT_PRESETS[lower]
            preset_key = lower.replace(":", "_")
            return self._synthesize_cached_prompt(preset_key, rel_voice, sample_text)

        candidate = Path(spec_str).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        return candidate.resolve()

    def synthesize(
        self,
        text: str,
        voice_spec: str = DEFAULT_VOICE,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
        speaker_id: Optional[int] = None,
        audio_prompt_path: Optional[Path | str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
    ) -> tuple[np.ndarray, int, str]:
        """Synthesize text into (float32 mono audio in [-1, 1], sample_rate, resolved_voice)."""
        speak_text = clean_text_for_speech(text, strip_thinking=False)
        if not speak_text:
            raise ValueError("Cannot synthesize empty text.")

        cb_spec = parse_chatterbox_voice_spec(voice_spec)
        if cb_spec is not None:
            t3_model, lang_id = cb_spec
            resolved_prompt = self.resolve_chatterbox_prompt(audio_prompt_path, lang_id)
            engine = self._get_chatterbox_engine(t3_model=t3_model)
            audio, sample_rate = engine.synthesize(
                text=speak_text,
                language_id=lang_id,
                audio_prompt_path=resolved_prompt,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
            return audio, sample_rate, f"chatterbox-{t3_model}:{lang_id}"

        resolved_id, voice = self.load_voice(voice_spec)
        syn_config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
            normalize_audio=True,
        )

        if (
            hasattr(voice, "phonemize")
            and hasattr(voice, "phonemes_to_ids")
            and hasattr(voice, "phoneme_ids_to_audio")
        ):
            chunks: list[np.ndarray] = []
            phoneme_id_map = getattr(voice.config, "phoneme_id_map", {}) or {}
            for sentence_phonemes in voice.phonemize(speak_text):
                if not sentence_phonemes:
                    continue
                norm_phonemes = _normalize_phonemes_for_voice(
                    sentence_phonemes, phoneme_id_map
                )
                phoneme_ids = voice.phonemes_to_ids(norm_phonemes)
                result = voice.phoneme_ids_to_audio(phoneme_ids, syn_config)
                chunk = result[0] if isinstance(result, tuple) else result
                chunks.append(np.asarray(chunk, dtype=np.float32))
            audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
            sample_rate = int(voice.config.sample_rate)
        else:
            buf = io.BytesIO()
            sig = inspect.signature(voice.synthesize_wav)
            with wave.open(buf, "wb") as wav_file:
                if "syn_config" in sig.parameters:
                    voice.synthesize_wav(speak_text, wav_file, syn_config=syn_config)
                else:
                    voice.synthesize_wav(speak_text, wav_file)
            buf.seek(0)
            with wave.open(buf, "rb") as wav_in:
                sample_rate = wav_in.getframerate()
                pcm = np.frombuffer(
                    wav_in.readframes(wav_in.getnframes()), dtype=np.int16
                )
                audio = (pcm.astype(np.float32) / 32768.0).reshape(-1)

        if audio.size > 0:
            peak = float(np.max(np.abs(audio)))
            if peak > 1.0:
                audio = audio / peak
        return np.ascontiguousarray(audio, dtype=np.float32), sample_rate, resolved_id

    def play_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        device: Optional[int | str] = None,
        stop_event: Optional[threading.Event] = None,
        on_audio_chunk: Optional[Callable[[np.ndarray, int], None]] = None,
    ) -> bool:
        """Play float32 mono audio via sounddevice; returns True if completed without stop."""
        if audio.size == 0:
            return True
        block_size = 1024
        offset = 0
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        ) as stream:
            while offset < audio.size:
                if stop_event is not None and stop_event.is_set():
                    return False
                end = min(offset + block_size, audio.size)
                chunk = audio[offset:end]
                if on_audio_chunk is not None:
                    on_audio_chunk(chunk, sample_rate)
                stream.write(chunk.reshape(-1, 1))
                offset = end
        return True

    def speak(
        self,
        text: str,
        voice_spec: str = DEFAULT_VOICE,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
        speaker_id: Optional[int] = None,
        device: Optional[int | str] = None,
        stop_event: Optional[threading.Event] = None,
        on_audio_chunk: Optional[Callable[[np.ndarray, int], None]] = None,
        on_audio_synthesized: Optional[Callable[[np.ndarray, int, str], None]] = None,
        audio_prompt_path: Optional[Path | str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
    ) -> dict[str, object]:
        """Synthesize text and play it back via speakers."""
        audio, sample_rate, resolved_id = self.synthesize(
            text=text,
            voice_spec=voice_spec,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
            speaker_id=speaker_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
        if on_audio_synthesized is not None:
            on_audio_synthesized(audio, sample_rate, resolved_id)
        duration_sec = audio.size / float(sample_rate) if sample_rate > 0 else 0.0
        completed = self.play_audio(
            audio=audio,
            sample_rate=sample_rate,
            device=device,
            stop_event=stop_event,
            on_audio_chunk=on_audio_chunk,
        )
        return {
            "voice": resolved_id,
            "sample_rate": sample_rate,
            "duration_sec": round(duration_sec, 3),
            "completed": completed,
        }

    def synthesize_to_wav(
        self,
        text: str,
        output_path: Path,
        voice_spec: str = DEFAULT_VOICE,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
        speaker_id: Optional[int] = None,
        audio_prompt_path: Optional[Path | str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
    ) -> dict[str, object]:
        """Synthesize text and write a 16-bit PCM WAV file."""
        audio, sample_rate, resolved_id = self.synthesize(
            text=text,
            voice_spec=voice_spec,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w_scale,
            speaker_id=speaker_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(output_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm16.tobytes())
        return {
            "voice": resolved_id,
            "sample_rate": sample_rate,
            "duration_sec": round(audio.size / float(sample_rate), 3),
            "output": str(output_path),
        }


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    presets = ", ".join(list(VOICE_PRESETS.keys()) + [f"chatterbox-v3:{l}" for l in ("de", "en")])
    parser = argparse.ArgumentParser(
        description=(
            "Synthesize and test Piper and Chatterbox Multilingual V3 TTS voices for Aiona. "
            f"Built-in voice presets: {presets}."
        )
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Text to speak. If omitted, enters interactive TTS test prompt.",
    )
    parser.add_argument(
        "-v",
        "--voice",
        default=DEFAULT_VOICE,
        help=(
            "Voice preset/path: Piper preset/path or 'chatterbox-v3:<lang>' "
            f"(default: {DEFAULT_VOICE})."
        ),
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=DEFAULT_VOICES_DIR,
        help=f"Directory for cached Piper voices (default: {DEFAULT_VOICES_DIR}).",
    )
    parser.add_argument(
        "--chatterbox-cache-dir",
        type=Path,
        default=DEFAULT_CHATTERBOX_CACHE,
        help=f"Hugging Face cache directory for Chatterbox (default: {DEFAULT_CHATTERBOX_CACHE}).",
    )
    parser.add_argument(
        "--chatterbox-device",
        default="auto",
        choices=("auto", "mps", "cuda", "cpu"),
        help="Execution device for Chatterbox Multilingual V3 (default: auto).",
    )
    parser.add_argument(
        "--prompt-wav",
        type=str,
        default=None,
        help="Optional Chatterbox reference: 'auto', 'builtin', 'preset:amy', 'preset:hfc_female', 'preset:kerstin', 'preset:ramona', or WAV path.",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=0.5,
        help="Chatterbox emotion exaggeration control (default: 0.5).",
    )
    parser.add_argument(
        "--cfg-weight",
        type=float,
        default=0.5,
        help="Chatterbox CFG guidance weight (default: 0.5).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Chatterbox sampling temperature (default: 0.8).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to save synthesized audio as a WAV file.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Do not play audio through the output device (useful with --output).",
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=1.0,
        help="Speech duration scale (<1.0 faster, >1.0 slower; default: 1.0).",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=0.667,
        help="Piper noise scale (default: 0.667).",
    )
    parser.add_argument(
        "--noise-w-scale",
        type=float,
        default=0.8,
        help="Piper phoneme duration variation scale (default: 0.8).",
    )
    parser.add_argument(
        "--speaker-id",
        type=int,
        default=None,
        help="Optional multi-speaker Piper voice ID.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional sounddevice output device index or name.",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="List voice presets and locally downloaded Piper models, then exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    service = PiperTtsService(
        voices_dir=args.voices_dir,
        chatterbox_cache_dir=args.chatterbox_cache_dir,
        chatterbox_device=args.chatterbox_device,
    )

    if args.list_voices:
        print(f"Available TTS voices (Piper: {args.voices_dir}, Chatterbox: {args.chatterbox_cache_dir}):", flush=True)
        for item in service.list_available_voices():
            status = "downloaded" if item["downloaded"] else "on-demand"
            print(f"  - {item['label']}: {item['id']} [{status}]", flush=True)
        return 0

    device: Optional[int | str] = args.device
    if isinstance(device, str) and device.strip().isdigit():
        device = int(device.strip())

    def _run_once(text: str) -> None:
        if args.output is not None:
            info = service.synthesize_to_wav(
                text=text,
                output_path=args.output,
                voice_spec=args.voice,
                length_scale=args.length_scale,
                noise_scale=args.noise_scale,
                noise_w_scale=args.noise_w_scale,
                speaker_id=args.speaker_id,
                audio_prompt_path=args.prompt_wav,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
            )
            print(
                f"Saved {info['duration_sec']}s audio ({info['voice']}) -> {info['output']}",
                flush=True,
            )
        if not args.no_play:
            info = service.speak(
                text=text,
                voice_spec=args.voice,
                length_scale=args.length_scale,
                noise_scale=args.noise_scale,
                noise_w_scale=args.noise_w_scale,
                speaker_id=args.speaker_id,
                device=device,
                audio_prompt_path=args.prompt_wav,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
            )
            print(
                f"Spoke {info['duration_sec']}s with {info['voice']}",
                flush=True,
            )

    try:
        if args.text is not None:
            _run_once(args.text)
            return 0

        print(f"Interactive TTS Tester (voice={args.voice}). Enter text or Ctrl+C to quit.", flush=True)
        while True:
            try:
                line = input("TTS> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in {"exit", "quit", ":q"}:
                break
            _run_once(line)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
