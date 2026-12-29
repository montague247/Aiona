"""Train a custom openWakeWord ONNX model for the wake phrase 'aiona'.

Synthesizes German (highest weight) and English (lower weight) training and
validation audio via Piper TTS, augments clips acoustically, extracts frozen
openWakeWord speech embeddings, trains a binary DNN classifier with weighted
BCE loss, and exports an openWakeWord-compatible ONNX model.
"""

from __future__ import annotations

import argparse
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

from huggingface_hub import hf_hub_download
import numpy as np
import onnx
import openwakeword
import openwakeword.utils
from openwakeword.model import Model as OwwInferenceModel
from openwakeword.utils import AudioFeatures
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
DEFAULT_OUTPUT_PATH = DEFAULT_MODELS_DIR / "aiona.onnx"

PIPER_VOICES_REPO = "rhasspy/piper-voices"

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

POSITIVE_VARIANTS_DE = ("aiona", "aiona.", "aiona!", "aiona?", "Aiona")
POSITIVE_VARIANTS_EN = ("aiona", "aiona.", "aiona!", "aiona?", "Aiona")

NEGATIVE_PHRASES_DE = (
    "iona",
    "fiona",
    "jona",
    "leona",
    "mona",
    "ramona",
    "corona",
    "persona",
    "anna",
    "johanna",
    "helena",
    "elena",
    "einmal",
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
)

NEGATIVE_PHRASES_EN = (
    "iona",
    "fiona",
    "winona",
    "savannah",
    "daytona",
    "arizona",
    "persona",
    "i own a",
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
        n_blocks: int = 1,
    ) -> None:
        super().__init__()
        self.input_shape = input_shape
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(input_shape[0] * input_shape[1], layer_dim)
        self.relu1 = nn.ReLU()
        self.layernorm1 = nn.LayerNorm(layer_dim)
        self.blocks = nn.ModuleList([self._make_block(layer_dim) for _ in range(n_blocks)])
        self.last_layer = nn.Linear(layer_dim, 1)
        self.last_act = nn.Sigmoid()

    @staticmethod
    def _make_block(layer_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(layer_dim, layer_dim),
            nn.ReLU(),
            nn.LayerNorm(layer_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.layernorm1(self.layer1(self.flatten(x))))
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
    """Synthesize base German and English positive/negative speech clips."""
    clips: list[SynthesizedClip] = []
    length_scales = (0.82, 0.92, 1.0, 1.1, 1.22)
    noise_scales = (0.55, 0.667, 0.85)
    noise_w_scales = (0.6, 0.8, 1.0)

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
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Embed a speech clip into a 2-second 16 kHz int16 window with acoustic variation."""
    audio = clip.audio.copy()

    # Slight random pitch/tempo micro-stretch via resampling
    rate_factor = rng.uniform(0.92, 1.08)
    new_len = max(int(0.15 * SAMPLE_RATE), int(audio.size * rate_factor))
    if new_len != audio.size:
        audio = signal.resample(audio, new_len).astype(np.float32)

    # Light synthetic room echo
    if rng.random() < 0.6:
        delay = rng.randint(int(0.012 * SAMPLE_RATE), int(0.045 * SAMPLE_RATE))
        decay = rng.uniform(0.08, 0.28)
        echoed = np.zeros(audio.size + delay, dtype=np.float32)
        echoed[: audio.size] += audio
        echoed[delay:] += decay * audio
        audio = echoed[: min(echoed.size, CLIP_SAMPLES - 1600)]

    if audio.size >= CLIP_SAMPLES - 800:
        audio = audio[: CLIP_SAMPLES - 800]

    window = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if clip.label == 1:
        # Align positives near the end of the 2s window (matching streaming inference)
        max_end = CLIP_SAMPLES - rng.randint(800, 3200)
        start = max(0, max_end - audio.size)
    else:
        max_start = max(0, CLIP_SAMPLES - audio.size)
        start = rng.randint(0, max_start) if max_start > 0 else 0

    gain = rng.uniform(0.28, 0.95)
    window[start : start + audio.size] = audio * gain

    # Add synthetic ambient/pink-like background noise at realistic SNR
    if rng.random() < 0.85:
        white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES).astype(np.float32)
        b, a = signal.butter(1, 0.25)
        colored = signal.lfilter(b, a, white).astype(np.float32)
        colored /= max(1e-6, float(np.sqrt(np.mean(colored**2))))
        speech_rms = max(1e-4, float(np.sqrt(np.mean((audio * gain) ** 2))))
        snr_db = rng.uniform(6.0, 28.0)
        noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
        window += colored * noise_rms

    window = np.clip(window, -0.99, 0.99)
    return (window * 32767.0).astype(np.int16)


def _generate_noise_windows(count: int, np_rng: np.random.Generator) -> np.ndarray:
    """Create diverse non-speech noise and silence windows as negative examples."""
    windows = np.zeros((count, CLIP_SAMPLES), dtype=np.int16)
    b, a = signal.butter(1, 0.2)
    for i in range(count):
        mode = i % 4
        if mode == 0:
            # Quiet room floor
            raw = np_rng.normal(0.0, 0.004, size=CLIP_SAMPLES)
        elif mode == 1:
            # Colored room/fan noise
            white = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES)
            raw = signal.lfilter(b, a, white) * float(np_rng.uniform(0.005, 0.08))
        elif mode == 2:
            # Amplitude-modulated band-limited noise bursts
            t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
            carrier = np_rng.normal(0.0, 1.0, size=CLIP_SAMPLES)
            carrier = signal.lfilter(b, a, carrier)
            mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * float(np_rng.uniform(2.0, 7.0)) * t))
            raw = carrier * mod * float(np_rng.uniform(0.02, 0.18))
        else:
            # Low-frequency hum + transient clicks
            t = np.linspace(0.0, CLIP_DURATION_SECONDS, CLIP_SAMPLES, endpoint=False)
            freq = float(np_rng.uniform(50.0, 180.0))
            raw = np.sin(2.0 * np.pi * freq * t) * float(np_rng.uniform(0.01, 0.08))
            raw += np_rng.normal(0.0, 0.01, size=CLIP_SAMPLES)
        windows[i] = (np.clip(raw, -0.99, 0.99) * 32767.0).astype(np.int16)
    return windows


def _build_feature_dataset(
    base_clips: list[SynthesizedClip],
    augmentation_rounds: int,
    german_weight: float,
    english_weight: float,
    features_extractor: AudioFeatures,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Augment clips and compute (embeddings, labels, sample_weights, lang_codes)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Normalize language loss weights so German receives the highest weight
    max_lang_weight = max(german_weight, english_weight, 1e-6)
    de_sample_weight = float(german_weight / max_lang_weight)
    en_sample_weight = float(english_weight / max_lang_weight) if english_weight > 0 else 0.0

    audio_windows: list[np.ndarray] = []
    labels: list[float] = []
    sample_weights: list[float] = []
    languages: list[str] = []

    for _ in range(augmentation_rounds):
        for clip in base_clips:
            audio_windows.append(_augment_into_window(clip, rng, np_rng))
            labels.append(float(clip.label))
            if clip.language == "de":
                sample_weights.append(de_sample_weight if clip.label == 1 else 1.0)
            else:
                sample_weights.append(en_sample_weight if clip.label == 1 else 1.0)
            languages.append(clip.language)

    noise_count = max(32, len(audio_windows) // 5)
    noise_windows = _generate_noise_windows(noise_count, np_rng)
    for row in noise_windows:
        audio_windows.append(row)
        labels.append(0.0)
        sample_weights.append(1.0)
        languages.append("noise")

    stacked = np.stack(audio_windows, axis=0)
    batch_size = min(64, max(2, stacked.shape[0]))
    embeddings = features_extractor.embed_clips(stacked, batch_size=batch_size, ncpu=1)

    return (
        embeddings.astype(np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(sample_weights, dtype=np.float32),
        np.asarray(languages),
    )


def _train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> WakeWordClassifier:
    """Train the DNN classifier using weighted BCE loss and keep the best checkpoint."""
    device = torch.device("cpu")
    model = WakeWordClassifier(input_shape=(X_train.shape[1], X_train.shape[2])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    bce = nn.BCELoss(reduction="none")

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).unsqueeze(1),
        torch.from_numpy(w_train).unsqueeze(1),
    )
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, num_workers=0)

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_np = y_val

    best_score = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = (bce(preds, yb) * wb).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t).squeeze(1).numpy()

        pos_mask = y_val_np == 1.0
        neg_mask = y_val_np == 0.0
        pos_recall = float((val_preds[pos_mask] >= 0.5).mean()) if np.any(pos_mask) else 0.0
        neg_fp = float((val_preds[neg_mask] >= 0.5).mean()) if np.any(neg_mask) else 0.0
        # Reward high recall and zero false positives
        composite = pos_recall - 2.0 * neg_fp

        if composite >= best_score:
            best_score = composite
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            avg_loss = total_loss / len(dataset)
            print(
                f"Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} | "
                f"val_recall={pos_recall:.3f} | val_fp_rate={neg_fp:.3f}",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    return model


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
    seed: int,
) -> None:
    """Verify the exported ONNX model through openWakeWord's inference pipeline."""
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
        window = _augment_into_window(clip, rng, np_rng)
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
        description="Generate synthetic German (primary) & English (secondary) speech and train an openWakeWord ONNX model for 'aiona'."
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
        default=240,
        help="Total base TTS positive clips before augmentation rounds (default: 240)",
    )
    parser.add_argument(
        "--negative-samples",
        type=int,
        default=360,
        help="Total base TTS negative clips before augmentation rounds (default: 360)",
    )
    parser.add_argument(
        "--augmentation-rounds",
        type=int,
        default=4,
        help="Number of augmented 2s windows generated per base TTS clip (default: 4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Training epochs (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size (default: 64)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Learning rate (default: 5e-4)",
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
        f"Training 'aiona' wake-word model (German weight={args.german_weight:.2f}, "
        f"English weight={args.english_weight:.2f})",
        flush=True,
    )

    melspec_path, embedding_path = _ensure_shared_oww_models(args.models_dir)
    de_voices = _load_piper_voices(GERMAN_VOICE_PATHS, args.voices_dir, "German")
    en_voices = _load_piper_voices(ENGLISH_VOICE_PATHS, args.voices_dir, "English") if en_pos > 0 else []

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
    val_split = max(10, len(base_clips) // 5)
    val_clips = base_clips[:val_split]
    train_clips = base_clips[val_split:]

    features_extractor = AudioFeatures(
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
        inference_framework="onnx",
    )

    print("Extracting openWakeWord embeddings for training set...", flush=True)
    X_train, y_train, w_train, _ = _build_feature_dataset(
        base_clips=train_clips,
        augmentation_rounds=args.augmentation_rounds,
        german_weight=args.german_weight,
        english_weight=args.english_weight,
        features_extractor=features_extractor,
        seed=args.seed,
    )

    print("Extracting openWakeWord embeddings for validation set...", flush=True)
    X_val, y_val, _, _ = _build_feature_dataset(
        base_clips=val_clips,
        augmentation_rounds=max(1, args.augmentation_rounds // 2),
        german_weight=args.german_weight,
        english_weight=args.english_weight,
        features_extractor=features_extractor,
        seed=args.seed + 1,
    )

    print(
        f"Training classifier on {X_train.shape[0]} train / {X_val.shape[0]} val examples...",
        flush=True,
    )
    model = _train_classifier(
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_val=X_val,
        y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    _export_onnx(model, args.output)
    _evaluate_exported_onnx(
        output_path=args.output,
        melspec_path=melspec_path,
        embedding_path=embedding_path,
        val_clips=val_clips,
        seed=args.seed,
    )
    print(f"\nSaved custom wake-word model to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
