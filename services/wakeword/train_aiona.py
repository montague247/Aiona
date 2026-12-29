"""Train a high-accuracy custom openWakeWord ONNX model for the wake phrase 'aiona'.

Synthesizes German (highest weight) and English (lower weight) positive and
adversarial negative speech via Piper TTS, augments clips with real MIT room
impulse responses and ESC-50 environmental background noise, incorporates real
speech/music negative features (validation_set_features.npy), runs multi-stage
training with hard-example mining, checkpoint averaging, and FP/hr gating, and
exports an openWakeWord-compatible ONNX model.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import inspect
import io
import math
from pathlib import Path
import random
import sys
from typing import Iterable, Optional
import unicodedata
import wave
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import onnx
import openwakeword
import openwakeword.utils
from openwakeword.model import Model as OwwInferenceModel
from openwakeword.utils import AudioFeatures
import requests
from scipy import signal
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from piper_tts import PiperVoice, SynthesisConfig
except ImportError:  # pragma: no cover - legacy package name fallback
    from piper import PiperVoice, SynthesisConfig  # type: ignore[no-redef]


SAMPLE_RATE = 16_000
CLIP_DURATION_SECONDS = 2.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION_SECONDS)  # 32,000 samples -> (16, 96) embeddings

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "wakeword"
DEFAULT_VOICES_DIR = REPO_ROOT / "models" / "piper_voices"
DEFAULT_TRAINING_DIR = REPO_ROOT / "models" / "training"
DEFAULT_OUTPUT_PATH = DEFAULT_MODELS_DIR / "aiona.onnx"

PIPER_VOICES_REPO = "rhasspy/piper-voices"
MIT_RIR_DATASET_REPO = "davidscripka/MIT_environmental_impulse_responses"
OWW_FEATURES_DATASET_REPO = "davidscripka/openwakeword_features"
OWW_VAL_FEATURES_FILENAME = "validation_set_features.npy"
OWW_VAL_TOTAL_HOURS = 11.3
ESC50_ZIP_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"

# Verified voice paths in rhasspy/piper-voices
GERMAN_VOICE_PATHS = (
    "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
    "de/de_DE/kerstin/low/de_DE-kerstin-low.onnx",
    "de/de_DE/karlsson/low/de_DE-karlsson-low.onnx",
    "de/de_DE/ramona/low/de_DE-ramona-low.onnx",
    "de/de_DE/eva_k/x_low/de_DE-eva_k-x_low.onnx",
)

ENGLISH_VOICE_PATHS = (
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "en/en_US/amy/medium/en_US-amy-medium.onnx",
    "en/en_US/ryan/medium/en_US-ryan-medium.onnx",
    "en/en_GB/alba/medium/en_GB-alba-medium.onnx",
)

POSITIVE_VARIANTS_DE = ("aiona", "aiona.", "aiona!", "aiona?", "Aiona", "Aiona!")
POSITIVE_VARIANTS_EN = ("aiona", "aiona.", "aiona!", "aiona?", "Aiona", "Aiona!")

NEGATIVE_PHRASES_DE = (
    "iona",
    "fiona",
    "jona",
    "leona",
    "mona",
    "ramona",
    "simona",
    "ilona",
    "alona",
    "arona",
    "verona",
    "corona",
    "persona",
    "aorta",
    "aioli",
    "majoran",
    "anna",
    "johanna",
    "helena",
    "elena",
    "einmal",
    "einer",
    "eine",
    "einen",
    "keine ahnung",
    "guten morgen",
    "guten abend",
    "wie spät ist es",
    "danke schön",
    "ja genau",
    "ich weiß nicht",
    "was gibt es neues",
    "kannst du mir helfen",
    "schalte das licht ein",
    "wie wird das wetter",
    "ich bin zu hause",
    "auf wiedersehen",
    "hallo anna",
    "hey johanna",
    "was machst du heute",
    "es ist alles gut",
)

NEGATIVE_PHRASES_EN = (
    "iona",
    "fiona",
    "winona",
    "savannah",
    "daytona",
    "arizona",
    "persona",
    "verona",
    "corona",
    "aorta",
    "aioli",
    "i own a",
    "eye on a",
    "i don't know",
    "hello there",
    "good morning",
    "thank you very much",
    "what time is it",
    "never mind",
    "turn on the lights",
    "how is the weather",
    "see you later",
    "are you listening",
    "hi anna",
    "hey hannah",
)


@dataclass(frozen=True)
class SynthesizedClip:
    """16 kHz mono audio clip labeled with language metadata."""

    audio: np.ndarray  # float32 in [-1, 1], 16 kHz
    label: int  # 1 = positive ('aiona'), 0 = negative
    language: str  # 'de', 'en', or 'noise'


class WakeWordClassifier(nn.Module):
    """openWakeWord-compatible binary DNN classifier."""

    def __init__(
        self,
        input_shape: tuple[int, int] = (16, 96),
        layer_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_shape = input_shape
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(input_shape[0] * input_shape[1], layer_dim)
        self.relu1 = nn.ReLU()
        self.layernorm1 = nn.LayerNorm(layer_dim)
        self.drop1 = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [self._make_block(layer_dim, dropout) for _ in range(n_blocks)]
        )
        self.last_layer = nn.Linear(layer_dim, 1)
        self.last_act = nn.Sigmoid()

    @staticmethod
    def _make_block(layer_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.LayerNorm(layer_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.layernorm1(self.relu1(self.layer1(self.flatten(x)))))
        for block in self.blocks:
            x = block(x)
        return self.last_act(self.last_layer(x))


def _ensure_shared_oww_models(models_dir: Path) -> tuple[Path, Path]:
    """Ensure melspectrogram.onnx and embedding_model.onnx exist in models_dir."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for feature_model in openwakeword.FEATURE_MODELS.values():
        onnx_url = feature_model["download_url"].replace(".tflite", ".onnx")
        target = models_dir / onnx_url.split("/")[-1]
        if not target.is_file():
            openwakeword.utils.download_file(onnx_url, str(models_dir))

    for vad_model in openwakeword.VAD_MODELS.values():
        url = vad_model["download_url"]
        target = models_dir / url.split("/")[-1]
        if not target.is_file():
            openwakeword.utils.download_file(url, str(models_dir))

    melspec = models_dir / "melspectrogram.onnx"
    embedding = models_dir / "embedding_model.onnx"
    if not melspec.is_file() or not embedding.is_file():
        raise FileNotFoundError(
            f"Missing shared openWakeWord ONNX models in {models_dir}"
        )
    return melspec, embedding


def _read_wav_as_float32_16k(path: Path) -> np.ndarray:
    """Load a PCM WAV file and convert it to mono 16 kHz float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        orig_sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return np.empty(0, dtype=np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if orig_sr != SAMPLE_RATE and audio.size > 0:
        gcd = math.gcd(orig_sr, SAMPLE_RATE)
        audio = signal.resample_poly(audio, SAMPLE_RATE // gcd, orig_sr // gcd).astype(np.float32)

    return audio.astype(np.float32)


def _load_mit_rirs(training_dir: Path, skip_download: bool) -> list[np.ndarray]:
    """Download and load MIT environmental room impulse responses (16 kHz WAVs)."""
    rir_dir = training_dir / "mit_rirs"
    wav_files = (
        sorted(p for p in rir_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
        if rir_dir.is_dir()
        else []
    )

    if not wav_files and not skip_download:
        rir_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading MIT environmental impulse responses...", flush=True)
        try:
            snapshot_download(
                repo_id=MIT_RIR_DATASET_REPO,
                repo_type="dataset",
                allow_patterns=["*.wav", "*.WAV", "**/*.wav", "**/*.WAV"],
                local_dir=str(rir_dir),
            )
            wav_files = sorted(
                p for p in rir_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"
            )
        except Exception as exc:
            print(f"Warning: could not download MIT RIR dataset ({exc}); using synthetic RIRs.", flush=True)

    rirs: list[np.ndarray] = []
    for wav_path in wav_files:
        try:
            rir = _read_wav_as_float32_16k(wav_path)
            if rir.size > 0:
                energy = float(np.sqrt(np.sum(rir**2)))
                if energy > 1e-6:
                    rirs.append((rir / energy).astype(np.float32))
        except (wave.Error, EOFError, ValueError):
            continue

    print(f"Loaded {len(rirs)} room impulse response(s).", flush=True)
    return rirs


def _load_esc50_backgrounds(training_dir: Path, skip_download: bool) -> list[np.ndarray]:
    """Download and load ESC-50 environmental audio clips as 16 kHz background noise."""
    esc_dir = training_dir / "esc50"
    audio_dir = esc_dir / "ESC-50-master" / "audio"
    wav_files = sorted(audio_dir.glob("*.wav")) if audio_dir.is_dir() else []

    if not wav_files and not skip_download:
        esc_dir.mkdir(parents=True, exist_ok=True)
        zip_path = esc_dir / "esc50.zip"
        try:
            if not zip_path.is_file():
                print("Downloading ESC-50 environmental background noise dataset (~600 MB)...", flush=True)
                with requests.get(ESC50_ZIP_URL, stream=True, timeout=60) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length", 0))
                    bar = tqdm(total=total, unit="iB", unit_scale=True, desc="ESC-50")
                    with open(zip_path, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            fh.write(chunk)
                            bar.update(len(chunk))
                    bar.close()

            print("Extracting ESC-50 audio clips...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = [m for m in zf.namelist() if m.startswith("ESC-50-master/audio/") and m.endswith(".wav")]
                zf.extractall(esc_dir, members=members)
            wav_files = sorted(audio_dir.glob("*.wav"))
        except Exception as exc:
            print(f"Warning: could not download/extract ESC-50 ({exc}); using synthetic noise.", flush=True)

    clips: list[np.ndarray] = []
    if wav_files:
        for wav_path in tqdm(wav_files, desc="Loading ESC-50 backgrounds"):
            try:
                audio = _read_wav_as_float32_16k(wav_path)
                rms = float(np.sqrt(np.mean(audio**2))) if audio.size > 0 else 0.0
                if audio.size >= CLIP_SAMPLES and rms > 1e-4:
                    clips.append(audio)
            except (wave.Error, EOFError, ValueError):
                continue

    print(f"Loaded {len(clips)} ESC-50 background noise clip(s).", flush=True)
    return clips


def _load_real_fp_features(
    training_dir: Path,
    skip_download: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Download validation_set_features.npy (11.3 hrs speech+music) and split into train/val windows."""
    feat_path = training_dir / OWW_VAL_FEATURES_FILENAME
    if not feat_path.is_file() and not skip_download:
        training_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading openWakeWord real speech/music validation features (~185 MB)...", flush=True)
        try:
            hf_hub_download(
                repo_id=OWW_FEATURES_DATASET_REPO,
                repo_type="dataset",
                filename=OWW_VAL_FEATURES_FILENAME,
                local_dir=str(training_dir),
            )
        except Exception as exc:
            print(f"Warning: could not download {OWW_VAL_FEATURES_FILENAME} ({exc}).", flush=True)
            return None, None

    if not feat_path.is_file():
        return None, None

    raw = np.load(str(feat_path), mmap_mode="r")
    if raw.ndim != 2 or raw.shape[0] <= 32:
        return None, None

    # Create non-overlapping/strided windows for train negatives and dense 1-step windows for FP/hr val
    split_idx = int(raw.shape[0] * 0.70)
    train_raw = raw[:split_idx]
    val_raw = raw[split_idx:]

    train_windows = np.lib.stride_tricks.sliding_window_view(train_raw, (16, 96))[::4, 0, :, :]
    val_windows = np.lib.stride_tricks.sliding_window_view(val_raw, (16, 96))[:, 0, :, :]

    print(
        f"Loaded real background features: {train_windows.shape[0]} train windows, "
        f"{val_windows.shape[0]} FP validation windows.",
        flush=True,
    )
    return np.asarray(train_windows, dtype=np.float32), np.asarray(val_windows, dtype=np.float32)


def _download_piper_voice(voice_rel_path: str, voices_dir: Path) -> Path:
    """Download a Piper .onnx voice and its .onnx.json config from Hugging Face."""
    voices_dir.mkdir(parents=True, exist_ok=True)
    onnx_local = voices_dir / voice_rel_path
    json_local = voices_dir / f"{voice_rel_path}.json"

    if not onnx_local.is_file():
        onnx_local = Path(
            hf_hub_download(
                repo_id=PIPER_VOICES_REPO,
                filename=voice_rel_path,
                local_dir=str(voices_dir),
            )
        )
    if not json_local.is_file():
        hf_hub_download(
            repo_id=PIPER_VOICES_REPO,
            filename=f"{voice_rel_path}.json",
            local_dir=str(voices_dir),
        )
    return onnx_local


def _load_piper_voices(
    voice_paths: Iterable[str],
    voices_dir: Path,
    label: str,
) -> list[PiperVoice]:
    voices: list[PiperVoice] = []
    for rel_path in voice_paths:
        print(f"Preparing {label} Piper voice: {rel_path}", flush=True)
        local_path = _download_piper_voice(rel_path, voices_dir)
        voices.append(PiperVoice.load(str(local_path)))
    return voices


def _normalize_phonemes_for_voice(
    phonemes: list[str],
    phoneme_id_map: dict[str, list[int]],
) -> list[str]:
    """Recompose NFD combining marks (e.g. 'c' + '\\u0327' -> 'ç') when the voice map expects NFC."""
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


def _synthesize_piper_audio(
    voice: PiperVoice,
    text: str,
    length_scale: float,
    noise_scale: float,
    noise_w_scale: float,
) -> np.ndarray:
    """Synthesize a phrase with Piper and return normalized 16 kHz float32 mono audio."""
    syn_config = SynthesisConfig(
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w_scale=noise_w_scale,
        normalize_audio=True,
    )

    if hasattr(voice, "phonemize") and hasattr(voice, "phonemes_to_ids") and hasattr(voice, "phoneme_ids_to_audio"):
        chunks: list[np.ndarray] = []
        phoneme_id_map = getattr(voice.config, "phoneme_id_map", {}) or {}
        for sentence_phonemes in voice.phonemize(text):
            if not sentence_phonemes:
                continue
            norm_phonemes = _normalize_phonemes_for_voice(sentence_phonemes, phoneme_id_map)
            phoneme_ids = voice.phonemes_to_ids(norm_phonemes)
            audio_result = voice.phoneme_ids_to_audio(phoneme_ids, syn_config)
            chunk = audio_result[0] if isinstance(audio_result, tuple) else audio_result
            chunks.append(np.asarray(chunk, dtype=np.float32))
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        orig_sr = int(voice.config.sample_rate)
    else:
        buf = io.BytesIO()
        sig = inspect.signature(voice.synthesize_wav)
        with wave.open(buf, "wb") as wav_file:
            if "syn_config" in sig.parameters:
                voice.synthesize_wav(text, wav_file, syn_config=syn_config)
            else:
                voice.synthesize_wav(
                    text,
                    wav_file,
                    length_scale=length_scale,
                    noise_scale=noise_scale,
                    noise_w=noise_w_scale,
                )

        buf.seek(0)
        with wave.open(buf, "rb") as wav_file:
            orig_sr = wav_file.getframerate()
            pcm = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
        audio = pcm.astype(np.float32) / 32768.0

    if orig_sr != SAMPLE_RATE and audio.size > 0:
        gcd = math.gcd(orig_sr, SAMPLE_RATE)
        audio = signal.resample_poly(audio, SAMPLE_RATE // gcd, orig_sr // gcd).astype(np.float32)

    return _trim_silence(audio)


def _trim_silence(audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Trim leading and trailing silence while retaining a small natural margin."""
    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    indices = np.flatnonzero(mask)
    pad = int(0.04 * SAMPLE_RATE)
    start = max(0, int(indices[0]) - pad)
    end = min(audio.size, int(indices[-1]) + pad + 1)
    trimmed = audio[start:end]
    peak = float(np.max(np.abs(trimmed)))
    if peak > 1e-6:
        trimmed = trimmed / peak
    return trimmed.astype(np.float32)


def _generate_base_tts_clips(
    de_voices: list[PiperVoice],
    en_voices: list[PiperVoice],
    de_positive_count: int,
    en_positive_count: int,
    de_negative_count: int,
    en_negative_count: int,
    rng: random.Random,
) -> list[SynthesizedClip]:
    """Synthesize diverse German and English positive/negative speech clips."""
    clips: list[SynthesizedClip] = []
    length_scales = (0.74, 0.85, 0.94, 1.0, 1.08, 1.18, 1.32)
    noise_scales = (0.45, 0.60, 0.667, 0.80, 0.92)
    noise_w_scales = (0.50, 0.70, 0.85, 1.0)

    def synthesize_batch(
        voices: list[PiperVoice],
        phrases: tuple[str, ...],
        count: int,
        label: int,
        language: str,
        desc: str,
    ) -> None:
        if count <= 0 or not voices:
            return
        for idx in tqdm(range(count), desc=desc):
            voice = voices[idx % len(voices)]
            phrase = phrases[idx % len(phrases)]
            audio = _synthesize_piper_audio(
                voice=voice,
                text=phrase,
                length_scale=rng.choice(length_scales),
                noise_scale=rng.choice(noise_scales),
                noise_w_scale=rng.choice(noise_w_scales),
            )
            if audio.size >= int(0.15 * SAMPLE_RATE):
                clips.append(SynthesizedClip(audio=audio, label=label, language=language))

    synthesize_batch(
        de_voices,
        POSITIVE_VARIANTS_DE,
        de_positive_count,
        label=1,
        language="de",
        desc="Synthesizing German positives",
    )
    synthesize_batch(
        en_voices,
        POSITIVE_VARIANTS_EN,
        en_positive_count,
        label=1,
        language="en",
        desc="Synthesizing English positives",
    )
    synthesize_batch(
        de_voices,
        NEGATIVE_PHRASES_DE,
        de_negative_count,
        label=0,
        language="de",
        desc="Synthesizing German negatives",
    )
    synthesize_batch(
        en_voices,
        NEGATIVE_PHRASES_EN,
        en_negative_count,
        label=0,
        language="en",
        desc="Synthesizing English negatives",
    )
    return clips


def _augment_into_window(
    clip: SynthesizedClip,
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Embed a speech clip into a 2-second 16 kHz int16 window with real RIR & noise augmentation."""
    audio = clip.audio.copy()

    # Random pitch/tempo micro-stretch via resampling
    rate_factor = rng.uniform(0.88, 1.12)
    new_len = max(int(0.15 * SAMPLE_RATE), int(audio.size * rate_factor))
    if new_len != audio.size:
        audio = signal.resample(audio, new_len).astype(np.float32)

    # Apply real MIT room impulse response (or synthetic echo fallback)
    if rirs and rng.random() < 0.70:
        rir = rng.choice(rirs)
        audio = signal.fftconvolve(audio, rir, mode="full")[: audio.size + min(rir.size, 4800)].astype(np.float32)
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / peak
    elif rng.random() < 0.55:
        delay = rng.randint(int(0.012 * SAMPLE_RATE), int(0.050 * SAMPLE_RATE))
        decay = rng.uniform(0.08, 0.30)
        echoed = np.zeros(audio.size + delay, dtype=np.float32)
        echoed[: audio.size] += audio
        echoed[delay:] += decay * audio
        audio = echoed

    # Subtle mic frequency response coloring (highpass / lowpass)
    if rng.random() < 0.45:
        cutoff = rng.uniform(80.0, 260.0)
        sos = signal.butter(2, cutoff, btype="highpass", fs=SAMPLE_RATE, output="sos")
        audio = signal.sosfilt(sos, audio).astype(np.float32)
    if rng.random() < 0.35:
        cutoff = rng.uniform(4200.0, 7200.0)
        sos = signal.butter(2, cutoff, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        audio = signal.sosfilt(sos, audio).astype(np.float32)

    if audio.size >= CLIP_SAMPLES - 800:
        audio = audio[: CLIP_SAMPLES - 800]

    window = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if clip.label == 1:
        # Align positives near the end of the 2s window (matching streaming inference)
        max_end = CLIP_SAMPLES - rng.randint(400, 3600)
        start = max(0, max_end - audio.size)
    else:
        max_start = max(0, CLIP_SAMPLES - audio.size)
        start = rng.randint(0, max_start) if max_start > 0 else 0

    gain = rng.uniform(0.20, 0.96)
    window[start : start + audio.size] = audio * gain

    # Mix real ESC-50 background noise (with colored noise fallback)
    if rng.random() < 0.85:
        if backgrounds and rng.random() < 0.85:
            bg = rng.choice(backgrounds)
            bg_start = rng.randint(0, bg.size - CLIP_SAMPLES)
            noise_seg = bg[bg_start : bg_start + CLIP_SAMPLES].astype(np.float32)
        else:
            white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32)
            b, a = signal.butter(1, 0.25)
            noise_seg = signal.lfilter(b, a, white).astype(np.float32)

        noise_rms_cur = max(1e-6, float(np.sqrt(np.mean(noise_seg**2))))
        noise_seg = noise_seg / noise_rms_cur
        speech_rms = max(1e-4, float(np.sqrt(np.mean((audio * gain) ** 2))))
        snr_db = rng.uniform(3.0, 26.0)
        target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
        window += noise_seg * target_noise_rms

    window = np.clip(window, -0.99, 0.99)
    return (window * 32767.0).astype(np.int16)


def _generate_noise_windows(
    count: int,
    backgrounds: list[np.ndarray],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Create diverse real environmental noise and synthetic non-speech negative windows."""
    windows = np.zeros((count, CLIP_SAMPLES), dtype=np.int16)
    b, a = signal.butter(1, 0.2)
    for i in range(count):
        if backgrounds and i % 3 != 0:
            bg = rng.choice(backgrounds)
            bg_start = rng.randint(0, bg.size - CLIP_SAMPLES)
            raw = bg[bg_start : bg_start + CLIP_SAMPLES].astype(np.float32)
            peak = float(np.max(np.abs(raw)))
            if peak > 1e-6:
                raw = (raw / peak) * float(rng.uniform(0.05, 0.85))
        else:
            mode = i % 4
            if mode == 0:
                raw = np_rng.normal(0.0, 0.004, size=CLIP_SAMPLES)
            elif mode == 1:
                white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES)
                raw = signal.lfilter(b, a, white) * float(np_rng.uniform(0.005, 0.12))
            elif mode == 2:
                t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
                carrier = signal.lfilter(b, a, np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES))
                mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(np_rng.uniform(2.0, 7.0)) * t))
                raw = carrier * mod * float(np_rng.uniform(0.02, 0.22))
            else:
                t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
                freq = float(np_rng.uniform(50.0, 180.0))
                raw = np.sin(2.0 * np.pi * freq * t) * float(np_rng.uniform(0.01, 0.10))
                raw += np_rng.normal(0.0, 0.01, size=CLIP_SAMPLES)
        windows[i] = (np.clip(raw, -0.99, 0.99) * 32767.0).astype(np.int16)
    return windows


def _build_feature_dataset(
    base_clips: list[SynthesizedClip],
    augmentation_rounds: int,
    german_weight: float,
    english_weight: float,
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
    features_extractor: AudioFeatures,
    seed: int,
    extra_neg_features: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Augment clips, compute embeddings, and optionally append real background speech/music features."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Normalize language positive weights so German receives the highest weight
    max_lang_weight = max(german_weight, english_weight, 1e-6)
    de_sample_weight = float(german_weight / max_lang_weight)
    en_sample_weight = float(english_weight / max_lang_weight) if english_weight > 0 else 0.0

    audio_windows: list[np.ndarray] = []
    labels: list[float] = []
    sample_weights: list[float] = []

    for _ in range(augmentation_rounds):
        for clip in base_clips:
            audio_windows.append(_augment_into_window(clip, rirs, backgrounds, rng, np_rng))
            labels.append(float(clip.label))
            if clip.language == "de":
                sample_weights.append(de_sample_weight if clip.label == 1 else 1.0)
            else:
                sample_weights.append(en_sample_weight if clip.label == 1 else 1.0)

    noise_count = max(64, len(audio_windows) // 4)
    noise_windows = _generate_noise_windows(noise_count, backgrounds, rng, np_rng)
    for row in noise_windows:
        audio_windows.append(row)
        labels.append(0.0)
        sample_weights.append(1.0)

    stacked = np.stack(audio_windows, axis=0)
    batch_size = min(64, max(2, stacked.shape[0]))
    embeddings = features_extractor.embed_clips(stacked, batch_size=batch_size, ncpu=1).astype(np.float32)

    labels_arr = np.asarray(labels, dtype=np.float32)
    weights_arr = np.asarray(sample_weights, dtype=np.float32)

    if extra_neg_features is not None and extra_neg_features.shape[0] > 0:
        embeddings = np.concatenate((embeddings, extra_neg_features), axis=0)
        extra_zeros = np.zeros(extra_neg_features.shape[0], dtype=np.float32)
        extra_ones = np.ones(extra_neg_features.shape[0], dtype=np.float32)
        labels_arr = np.concatenate((labels_arr, extra_zeros), axis=0)
        weights_arr = np.concatenate((weights_arr, extra_ones), axis=0)

    return embeddings, labels_arr, weights_arr


def _average_models(models: list[WakeWordClassifier]) -> WakeWordClassifier:
    """Average state dicts of top-performing checkpoints (mirroring openWakeWord)."""
    averaged = copy.deepcopy(models[0])
    state = averaged.state_dict()
    for key in state:
        state[key] = state[key].float() * 0.0
    for mdl in models:
        mdl_state = mdl.state_dict()
        for key, val in mdl_state.items():
            state[key] += val.float()
    for key in state:
        state[key] /= float(len(models))
    averaged.load_state_dict(state)
    averaged.eval()
    return averaged


def _evaluate_fp_per_hour(
    model: WakeWordClassifier,
    fp_val_windows: Optional[np.ndarray],
    val_hours: float,
    batch_size: int = 2048,
) -> float:
    """Measure false positives per hour on held-out real speech/music windows."""
    if fp_val_windows is None or fp_val_windows.shape[0] == 0 or val_hours <= 0:
        return 0.0
    model.eval()
    fps = 0
    with torch.no_grad():
        for start in range(0, fp_val_windows.shape[0], batch_size):
            xb = torch.from_numpy(fp_val_windows[start : start + batch_size])
            preds = model(xb).squeeze(1)
            fps += int((preds >= 0.5).sum().item())
    return float(fps) / val_hours


def _train_classifier_multistage(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fp_val_windows: Optional[np.ndarray],
    fp_val_hours: float,
    layer_dim: int,
    n_blocks: int,
    stage_epochs: tuple[int, int, int],
    batch_size: int,
    base_lr: float,
    max_negative_weight: float,
    target_fp_per_hour: float,
) -> WakeWordClassifier:
    """Run multi-stage training with hard-example mining, dynamic negative weighting, and checkpoint averaging."""
    device = torch.device("cpu")
    model = WakeWordClassifier(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        layer_dim=layer_dim,
        n_blocks=n_blocks,
    ).to(device)
    bce = nn.BCELoss(reduction="none")

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).unsqueeze(1),
        torch.from_numpy(w_train).unsqueeze(1),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, num_workers=0)
    X_val_t = torch.from_numpy(X_val).to(device)

    # Balance base class exposure before applying negative-weight schedule
    pos_count = max(1, int((y_train == 1.0).sum()))
    neg_count = max(1, int((y_train == 0.0).sum()))
    pos_balance_boost = max(1.0, (neg_count / pos_count) * 0.35)

    checkpoints: list[tuple[WakeWordClassifier, float, float, float]] = []
    cur_neg_weight_max = max_negative_weight
    stage_lrs = (base_lr, base_lr / 3.0, base_lr / 10.0)

    for stage_idx, (epochs, lr) in enumerate(zip(stage_epochs, stage_lrs), start=1):
        if epochs <= 0:
            continue
        print(
            f"\n--- Stage {stage_idx}/3 (epochs={epochs}, lr={lr:.1e}, max_neg_weight={cur_neg_weight_max:.1f}) ---",
            flush=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        neg_schedule = np.linspace(1.0, cur_neg_weight_max, epochs)

        best_stage_fp_hr = float("inf")
        for epoch in range(1, epochs + 1):
            model.train()
            neg_mult = float(neg_schedule[epoch - 1])
            total_loss = 0.0
            total_items = 0

            for xb, yb, wb in loader:
                optimizer.zero_grad()
                preds = model(xb)

                # Hard-example mining (focus on errors & borderline samples like openWakeWord train.py)
                y_flat = yb.squeeze(1)
                p_flat = preds.squeeze(1)
                keep = ((y_flat == 0.0) & (p_flat >= 0.001)) | ((y_flat == 1.0) & (p_flat < 0.999))
                if not torch.any(keep):
                    continue

                preds_k = preds[keep]
                yb_k = yb[keep]
                wb_k = wb[keep].clone()
                wb_k[yb_k == 1.0] *= pos_balance_boost
                wb_k[yb_k == 0.0] *= neg_mult

                loss = (bce(preds_k, yb_k) * wb_k).mean()
                loss.backward()
                optimizer.step()

                count_k = int(keep.sum().item())
                total_loss += float(loss.item()) * count_k
                total_items += count_k

            scheduler.step()

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    val_preds = model(X_val_t).squeeze(1).numpy()

                pos_mask = y_val == 1.0
                neg_mask = y_val == 0.0
                val_recall = float((val_preds[pos_mask] >= 0.5).mean()) if np.any(pos_mask) else 0.0
                val_acc = float(((val_preds >= 0.5) == (y_val == 1.0)).mean())
                fp_hr = _evaluate_fp_per_hour(model, fp_val_windows, fp_val_hours)
                best_stage_fp_hr = min(best_stage_fp_hr, fp_hr)

                checkpoints.append((copy.deepcopy(model), val_acc, val_recall, fp_hr))
                avg_loss = total_loss / max(1, total_items)
                print(
                    f"Stage {stage_idx} Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} | "
                    f"val_acc={val_acc:.3f} | val_recall={val_recall:.3f} | val_fp_hr={fp_hr:.2f}",
                    flush=True,
                )

        if best_stage_fp_hr > target_fp_per_hour:
            cur_neg_weight_max *= 2.0

    # Merge top checkpoints while guarding against degenerate zero-recall checkpoints
    accs = np.array([c[1] for c in checkpoints], dtype=np.float32)
    recalls = np.array([c[2] for c in checkpoints], dtype=np.float32)
    fp_hrs = np.array([c[3] for c in checkpoints], dtype=np.float32)

    viable_mask = recalls >= min(0.5, float(np.max(recalls)))
    if np.any(viable_mask):
        acc_thr = float(np.percentile(accs[viable_mask], 75))
        rec_thr = float(np.percentile(recalls[viable_mask], 75))
        fp_thr = float(np.percentile(fp_hrs[viable_mask], 25))
        selected = [
            mdl
            for (mdl, acc, rec, fp_hr), is_viable in zip(checkpoints, viable_mask)
            if is_viable and acc >= acc_thr and rec >= rec_thr and fp_hr <= fp_thr
        ]
    else:
        selected = []

    if not selected:
        best_idx = int(np.argmax(recalls - 0.05 * fp_hrs))
        selected = [checkpoints[best_idx][0]]

    print(f"Averaging {len(selected)} top checkpoint(s) out of {len(checkpoints)}.", flush=True)
    return _average_models(selected)


def _export_onnx(model: WakeWordClassifier, output_path: Path) -> None:
    """Export trained classifier to a single self-contained ONNX file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy_input = torch.randn(1, model_cpu.input_shape[0], model_cpu.input_shape[1], dtype=torch.float32)

    export_kwargs: dict[str, object] = {
        "input_names": ["input"],
        "output_names": [output_path.stem],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy_input, str(output_path), **export_kwargs)
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)


def _evaluate_exported_onnx(
    output_path: Path,
    melspec_path: Path,
    embedding_path: Path,
    val_clips: list[SynthesizedClip],
    rirs: list[np.ndarray],
    backgrounds: list[np.ndarray],
    seed: int,
) -> None:
    """Verify the exported ONNX model through openWakeWord's streaming inference pipeline."""
    oww = OwwInferenceModel(
        wakeword_models=[str(output_path)],
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
        inference_framework="onnx",
    )
    model_key = next(iter(oww.models.keys()))
    rng = random.Random(seed + 999)
    np_rng = np.random.default_rng(seed + 999)

    results: dict[tuple[int, str], list[float]] = {
        (1, "de"): [],
        (1, "en"): [],
        (0, "de"): [],
        (0, "en"): [],
    }

    for clip in val_clips:
        if (clip.label, clip.language) not in results:
            continue
        window = _augment_into_window(clip, rirs, backgrounds, rng, np_rng)
        oww.reset()
        scores = oww.predict_clip(window, padding=0, chunk_size=1280)
        peak_score = max((float(frame.get(model_key, 0.0)) for frame in scores), default=0.0)
        results[(clip.label, clip.language)].append(peak_score)

    def summarize(scores: list[float]) -> str:
        if not scores:
            return "n/a"
        arr = np.asarray(scores, dtype=np.float32)
        return f"{float((arr >= 0.5).mean()):.3f} (mean_score={float(arr.mean()):.3f}, n={len(scores)})"

    print(f"\nExported model verification ({output_path}):", flush=True)
    print(f"  German positive recall (@0.5):  {summarize(results[(1, 'de')])}", flush=True)
    print(f"  English positive recall (@0.5): {summarize(results[(1, 'en')])}", flush=True)
    print(f"  German negative FP (@0.5):      {summarize(results[(0, 'de')])}", flush=True)
    print(f"  English negative FP (@0.5):     {summarize(results[(0, 'en')])}", flush=True)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic German (primary) & English (secondary) speech and train a high-accuracy openWakeWord ONNX model for 'aiona'."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output ONNX model path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory containing shared openWakeWord ONNX feature models (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=DEFAULT_VOICES_DIR,
        help=f"Cache directory for downloaded Piper voices (default: {DEFAULT_VOICES_DIR})",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=DEFAULT_TRAINING_DIR,
        help=f"Cache directory for RIR, ESC-50 noise, and FP validation datasets (default: {DEFAULT_TRAINING_DIR})",
    )
    parser.add_argument(
        "--german-weight",
        type=float,
        default=0.75,
        help="Sampling and loss weight for German pronunciation (default: 0.75)",
    )
    parser.add_argument(
        "--english-weight",
        type=float,
        default=0.25,
        help="Sampling and loss weight for English pronunciation (default: 0.25)",
    )
    parser.add_argument(
        "--positive-samples",
        type=int,
        default=2000,
        help="Total base TTS positive clips before augmentation rounds (default: 2000)",
    )
    parser.add_argument(
        "--negative-samples",
        type=int,
        default=3000,
        help="Total base TTS adversarial negative clips before augmentation rounds (default: 3000)",
    )
    parser.add_argument(
        "--augmentation-rounds",
        type=int,
        default=6,
        help="Number of augmented 2s windows generated per base TTS clip (default: 6)",
    )
    parser.add_argument(
        "--layer-dim",
        type=int,
        default=128,
        help="Hidden layer dimension of the DNN classifier (default: 128)",
    )
    parser.add_argument(
        "--n-blocks",
        type=int,
        default=2,
        help="Number of FCN blocks in the DNN classifier (default: 2)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Stage 1 epochs; Stage 2 & 3 scale from this (default: 50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training batch size (default: 128)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Stage 1 peak learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--max-negative-weight",
        type=float,
        default=4.0,
        help="Initial max negative loss multiplier ramped during training (default: 4.0)",
    )
    parser.add_argument(
        "--target-fp-per-hour",
        type=float,
        default=0.2,
        help="Target false-positives per hour on real speech/music validation data (default: 0.2)",
    )
    parser.add_argument(
        "--skip-external-datasets",
        action="store_true",
        help="Skip downloading MIT RIR, ESC-50 noise, and validation_set_features.npy (faster offline mode)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    if args.german_weight <= 0 or args.english_weight < 0:
        print("Error: --german-weight must be > 0 and --english-weight must be >= 0.", file=sys.stderr)
        return 2
    if args.german_weight <= args.english_weight:
        print(
            "Error: --german-weight must be greater than --english-weight so German has the highest weight.",
            file=sys.stderr,
        )
        return 2

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    total_weight = args.german_weight + args.english_weight
    de_ratio = args.german_weight / total_weight
    de_pos = max(1, round(args.positive_samples * de_ratio))
    en_pos = max(0, args.positive_samples - de_pos)
    de_neg = max(1, round(args.negative_samples * de_ratio))
    en_neg = max(0, args.negative_samples - de_neg)

    print(
        f"Training high-accuracy 'aiona' wake-word model "
        f"(German weight={args.german_weight:.2f}, English weight={args.english_weight:.2f}, "
        f"positives={args.positive_samples}x{args.augmentation_rounds}, "
        f"negatives={args.negative_samples}x{args.augmentation_rounds})",
        flush=True,
    )

    melspec_path, embedding_path = _ensure_shared_oww_models(args.models_dir)
    de_voices = _load_piper_voices(GERMAN_VOICE_PATHS, args.voices_dir, "German")
    en_voices = _load_piper_voices(ENGLISH_VOICE_PATHS, args.voices_dir, "English") if en_pos > 0 else []

    rirs = _load_mit_rirs(args.training_dir, args.skip_external_datasets)
    backgrounds = _load_esc50_backgrounds(args.training_dir, args.skip_external_datasets)
    real_neg_train, real_fp_val = _load_real_fp_features(args.training_dir, args.skip_external_datasets)

    rng = random.Random(args.seed)
    base_clips = _generate_base_tts_clips(
        de_voices=de_voices,
        en_voices=en_voices,
        de_positive_count=de_pos,
        en_positive_count=en_pos,
        de_negative_count=de_neg,
        en_negative_count=en_neg,
        rng=rng,
    )

    # Split base clips cleanly before augmentation so train and val share no base utterances
    rng.shuffle(base_clips)
    val_split = max(20, len(base_clips) // 5)
    val_clips = base_clips[:val_split]
    train_clips = base_clips[val_split:]

    features_extractor = AudioFeatures(
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
        inference_framework="onnx",
    )

    print("Augmenting and extracting openWakeWord embeddings for training set...", flush=True)
    X_train, y_train, w_train = _build_feature_dataset(
        base_clips=train_clips,
        augmentation_rounds=args.augmentation_rounds,
        german_weight=args.german_weight,
        english_weight=args.english_weight,
        rirs=rirs,
        backgrounds=backgrounds,
        features_extractor=features_extractor,
        seed=args.seed,
        extra_neg_features=real_neg_train,
    )

    print("Augmenting and extracting openWakeWord embeddings for validation set...", flush=True)
    X_val, y_val, _ = _build_feature_dataset(
        base_clips=val_clips,
        augmentation_rounds=max(1, args.augmentation_rounds // 3),
        german_weight=args.german_weight,
        english_weight=args.english_weight,
        rirs=rirs,
        backgrounds=backgrounds,
        features_extractor=features_extractor,
        seed=args.seed + 1,
    )

    fp_val_hours = OWW_VAL_TOTAL_HOURS * 0.30 if real_fp_val is not None else 0.0
    stage_epochs = (
        args.epochs,
        max(1, args.epochs // 2),
        max(1, (args.epochs * 2) // 5),
    )

    print(
        f"Training classifier on {X_train.shape[0]} train / {X_val.shape[0]} val examples...",
        flush=True,
    )
    model = _train_classifier_multistage(
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_val=X_val,
        y_val=y_val,
        fp_val_windows=real_fp_val,
        fp_val_hours=fp_val_hours,
        layer_dim=args.layer_dim,
        n_blocks=args.n_blocks,
        stage_epochs=stage_epochs,
        batch_size=args.batch_size,
        base_lr=args.lr,
        max_negative_weight=args.max_negative_weight,
        target_fp_per_hour=args.target_fp_per_hour,
    )

    _export_onnx(model, args.output)
    _evaluate_exported_onnx(
        output_path=args.output,
        melspec_path=melspec_path,
        embedding_path=embedding_path,
        val_clips=val_clips,
        rirs=rirs,
        backgrounds=backgrounds,
        seed=args.seed,
    )
    print(f"\nSaved custom wake-word model to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
