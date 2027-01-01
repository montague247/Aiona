"""Shared models, audio processing, VAD, and profile storage for Aiona speaker service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Optional
import uuid
import wave

import numpy as np
import requests
from scipy.io import wavfile
from scipy.signal import resample_poly
import sherpa_onnx
import sounddevice as sd
from tqdm import tqdm

SAMPLE_RATE = 16_000
CHANNELS = 1
VAD_WINDOW_SAMPLES = 512  # 32 ms at 16 kHz (required by Silero VAD)

DEFAULT_MODEL_ID = "wespeaker-resnet34-lm"
DEFAULT_THRESHOLD = 0.55
DEFAULT_MIN_MARGIN = 0.03
DEFAULT_VAD_THRESHOLD = 0.5

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEAKER_DIR = REPO_ROOT / "models" / "speaker"
DEFAULT_PROFILES_PATH = DEFAULT_SPEAKER_DIR / "profiles.json"
DEFAULT_RECORDINGS_DIR = DEFAULT_SPEAKER_DIR / "recordings"
WAKEWORD_VAD_PATH = REPO_ROOT / "models" / "wakeword" / "silero_vad.onnx"

RELEASE_BASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"
)
SILERO_VAD_URL = (
    "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/silero_vad.onnx"
)


@dataclass(frozen=True)
class SpeakerModelSpec:
    """Metadata for a built-in pre-trained speaker embedding ONNX model."""

    model_id: str
    filename: str
    description: str

    @property
    def download_url(self) -> str:
        return f"{RELEASE_BASE_URL}/{self.filename}"


SPEAKER_MODELS: dict[str, SpeakerModelSpec] = {
    "wespeaker-resnet34-lm": SpeakerModelSpec(
        model_id="wespeaker-resnet34-lm",
        filename="wespeaker_en_voxceleb_resnet34_LM.onnx",
        description="WeSpeaker ResNet34-LM trained on VoxCeleb (~26 MB, fast & accurate default)",
    ),
    "3dspeaker-campplus": SpeakerModelSpec(
        model_id="3dspeaker-campplus",
        filename="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        description="3D-Speaker CAM++ trained on VoxCeleb (~29 MB)",
    ),
    "3dspeaker-eres2net": SpeakerModelSpec(
        model_id="3dspeaker-eres2net",
        filename="3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        description="3D-Speaker ERes2Net trained on VoxCeleb (~26 MB)",
    ),
    "wespeaker-cam++": SpeakerModelSpec(
        model_id="wespeaker-cam++",
        filename="wespeaker_en_voxceleb_CAM++_LM.onnx",
        description="WeSpeaker CAM++-LM trained on VoxCeleb (~29 MB)",
    ),
    "nemo-titanet-small": SpeakerModelSpec(
        model_id="nemo-titanet-small",
        filename="nemo_en_titanet_small.onnx",
        description="NVIDIA NeMo TitaNet-Small (~40 MB)",
    ),
    "nemo-titanet-large": SpeakerModelSpec(
        model_id="nemo-titanet-large",
        filename="nemo_en_titanet_large.onnx",
        description="NVIDIA NeMo TitaNet-Large (~101 MB, highest capacity)",
    ),
    "wespeaker-resnet293-lm": SpeakerModelSpec(
        model_id="wespeaker-resnet293-lm",
        filename="wespeaker_en_voxceleb_resnet293_LM.onnx",
        description="WeSpeaker ResNet293-LM trained on VoxCeleb (~114 MB, heavyweight)",
    ),
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify_speaker_name(name: str) -> str:
    """Convert a speaker display name into a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "speaker"


def get_speaker_id(entry: Optional[dict[str, Any]], fallback_name: str) -> str:
    """Return the persisted unique speaker_id or derive a deterministic fallback slug."""
    if isinstance(entry, dict):
        raw = str(entry.get("speaker_id") or "").strip()
        if raw:
            return raw
    return slugify_speaker_name(fallback_name)


def build_speaker_id_map(profiles_data: dict[str, Any]) -> dict[str, str]:
    """Return {speaker_name: speaker_id} for all speakers in profiles_data."""
    speakers = profiles_data.get("speakers", {})
    return {
        name: get_speaker_id(entry, name)
        for name, entry in speakers.items()
    }


def generate_unique_speaker_id(
    name: str,
    profiles_data: dict[str, Any],
    preferred_id: Optional[str] = None,
) -> str:
    """Generate or validate a unique speaker_id across all entries in profiles_data."""
    existing_ids = {
        get_speaker_id(entry, spk_name).lower()
        for spk_name, entry in profiles_data.get("speakers", {}).items()
    }

    if preferred_id is not None and preferred_id.strip():
        candidate = slugify_speaker_name(preferred_id)
        if candidate.lower() in existing_ids:
            raise ValueError(f"Speaker ID '{candidate}' is already registered.")
        return candidate

    base_slug = slugify_speaker_name(name)
    while True:
        candidate = f"spk_{base_slug}_{uuid.uuid4().hex[:6]}"
        if candidate.lower() not in existing_ids:
            return candidate


def parse_device_arg(device: Optional[str | int]) -> Optional[int | str]:
    """Parse an optional sounddevice index or name."""
    if isinstance(device, str) and device.strip().isdigit():
        return int(device.strip())
    return device


def print_input_devices() -> None:
    """Print available audio input devices reported by sounddevice."""
    devices = sd.query_devices()
    default_input = sd.default.device[0] if sd.default.device else None
    print("Available audio input devices:", flush=True)
    found = False
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        found = True
        marker = " (default)" if idx == default_input else ""
        sr = int(dev.get("default_samplerate", 0))
        print(
            f"  [{idx}] {dev['name']} (channels={dev['max_input_channels']}, {sr} Hz){marker}",
            flush=True,
        )
    if not found:
        print("  (no input devices found)", flush=True)


def download_file(url: str, destination: Path, label: Optional[str] = None) -> Path:
    """Download a file atomically with a progress bar."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f"{destination.name}.part")
    desc = label or destination.name

    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("content-length") or 0)
            with (
                open(tmp_path, "wb") as handle,
                tqdm(
                    total=total_bytes if total_bytes > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {desc}",
                ) as progress,
            ):
                for chunk in response.iter_content(chunk_size=65_536):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    progress.update(len(chunk))
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return destination


def resolve_speaker_model(
    model_spec: str = DEFAULT_MODEL_ID,
    models_dir: Path = DEFAULT_SPEAKER_DIR,
) -> tuple[str, Path, Optional[str]]:
    """Resolve preset ID, release ONNX filename, or local path -> (model_id, path, url)."""
    spec_text = model_spec.strip()
    if spec_text in SPEAKER_MODELS:
        entry = SPEAKER_MODELS[spec_text]
        return entry.model_id, models_dir / entry.filename, entry.download_url

    for entry in SPEAKER_MODELS.values():
        if spec_text == entry.filename or spec_text == Path(entry.filename).stem:
            return entry.model_id, models_dir / entry.filename, entry.download_url

    candidate = Path(spec_text).expanduser()
    if candidate.is_file():
        return candidate.stem, candidate.resolve(), None

    in_models_dir = models_dir / spec_text
    if in_models_dir.is_file():
        return in_models_dir.stem, in_models_dir.resolve(), None

    if spec_text.endswith(".onnx") and "/" not in spec_text and "\\" not in spec_text:
        return Path(spec_text).stem, models_dir / spec_text, f"{RELEASE_BASE_URL}/{spec_text}"

    valid = ", ".join(SPEAKER_MODELS.keys())
    raise ValueError(
        f"Unknown speaker model '{model_spec}'. Choose one of [{valid}] or pass a valid .onnx file path."
    )


def ensure_speaker_model(
    model_spec: str = DEFAULT_MODEL_ID,
    models_dir: Path = DEFAULT_SPEAKER_DIR,
) -> tuple[str, Path]:
    """Ensure the requested speaker embedding ONNX model exists locally."""
    model_id, model_path, download_url = resolve_speaker_model(model_spec, models_dir)
    if not model_path.is_file():
        if download_url is None:
            raise FileNotFoundError(f"Speaker model file not found: {model_path}")
        download_file(download_url, model_path, label=model_path.name)
    return model_id, model_path


def ensure_vad_model(models_dir: Path = DEFAULT_SPEAKER_DIR) -> Path:
    """Locate or download silero_vad.onnx for speech segmentation."""
    local_vad = models_dir / "silero_vad.onnx"
    if local_vad.is_file():
        return local_vad
    if WAKEWORD_VAD_PATH.is_file():
        return WAKEWORD_VAD_PATH
    return download_file(SILERO_VAD_URL, local_vad, label="silero_vad.onnx")


def create_extractor(
    model_path: Path,
    num_threads: int = 2,
    provider: str = "cpu",
) -> sherpa_onnx.SpeakerEmbeddingExtractor:
    """Create and validate a sherpa-onnx SpeakerEmbeddingExtractor."""
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model_path),
        num_threads=num_threads,
        debug=False,
        provider=provider,
    )
    if not config.validate():
        raise ValueError(f"Invalid speaker embedding model config for: {model_path}")
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)


def create_vad(
    vad_model_path: Path,
    threshold: float = DEFAULT_VAD_THRESHOLD,
    min_silence_duration: float = 0.45,
    min_speech_duration: float = 0.30,
    max_speech_duration: float = 15.0,
    buffer_size_in_seconds: float = 60.0,
) -> sherpa_onnx.VoiceActivityDetector:
    """Create a sherpa-onnx Silero VoiceActivityDetector configured for 16 kHz mono audio."""
    silero_cfg = sherpa_onnx.SileroVadModelConfig(
        model=str(vad_model_path),
        threshold=threshold,
        min_silence_duration=min_silence_duration,
        min_speech_duration=min_speech_duration,
        max_speech_duration=max_speech_duration,
        window_size=VAD_WINDOW_SAMPLES,
    )
    vad_cfg = sherpa_onnx.VadModelConfig(
        silero_vad=silero_cfg,
        sample_rate=SAMPLE_RATE,
        num_threads=1,
        provider="cpu",
        debug=False,
    )
    if not vad_cfg.validate():
        raise ValueError(f"Invalid Silero VAD config for: {vad_model_path}")
    return sherpa_onnx.VoiceActivityDetector(
        vad_cfg, buffer_size_in_seconds=buffer_size_in_seconds
    )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or zero vector if norm is 0)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D embedding vectors."""
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    return float(np.dot(a_norm, b_norm))


def compute_rms_dbfs(samples: np.ndarray) -> float:
    """Return RMS signal level in dBFS for float32 audio in [-1, 1]."""
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-6:
        return -120.0
    return float(20.0 * np.log10(rms))


def _pcm_to_float32(data: np.ndarray) -> np.ndarray:
    """Convert raw audio array of common integer/float dtypes into float32 in [-1, 1]."""
    if np.issubdtype(data.dtype, np.floating):
        return np.clip(data.astype(np.float32), -1.0, 1.0)
    if data.dtype == np.uint8:
        return ((data.astype(np.float32) - 128.0) / 128.0).astype(np.float32)
    info = np.iinfo(data.dtype)
    scale = float(max(abs(info.min), abs(info.max)))
    return np.clip(data.astype(np.float32) / scale, -1.0, 1.0)


def load_wav_16k_mono(path: Path) -> np.ndarray:
    """Load a WAV file and convert it to contiguous 16 kHz mono float32 samples."""
    sample_rate, data = wavfile.read(str(path))
    samples = _pcm_to_float32(np.asarray(data))
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE and samples.size > 0:
        gcd = int(np.gcd(int(sample_rate), SAMPLE_RATE))
        up = SAMPLE_RATE // gcd
        down = int(sample_rate) // gcd
        samples = resample_poly(samples, up, down).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def save_wav_16k_mono(path: Path, samples: np.ndarray) -> None:
    """Write 16 kHz mono float32 samples as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm16.tobytes())


def extract_voiced_audio(
    samples: np.ndarray,
    vad_model_path: Path,
    vad_threshold: float = DEFAULT_VAD_THRESHOLD,
    min_silence_duration: float = 0.25,
    min_speech_duration: float = 0.20,
) -> np.ndarray:
    """Return concatenated speech segments extracted via Silero VAD from 16 kHz mono audio."""
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    if audio.size < VAD_WINDOW_SAMPLES:
        return np.empty(0, dtype=np.float32)

    vad = create_vad(
        vad_model_path=vad_model_path,
        threshold=vad_threshold,
        min_silence_duration=min_silence_duration,
        min_speech_duration=min_speech_duration,
        max_speech_duration=30.0,
        buffer_size_in_seconds=max(60.0, audio.size / SAMPLE_RATE + 10.0),
    )

    chunks: list[np.ndarray] = []
    offset = 0
    while offset + VAD_WINDOW_SAMPLES <= audio.size:
        vad.accept_waveform(audio[offset : offset + VAD_WINDOW_SAMPLES])
        offset += VAD_WINDOW_SAMPLES
        while not vad.empty():
            chunks.append(np.asarray(vad.front.samples, dtype=np.float32))
            vad.pop()

    if offset < audio.size:
        tail = np.zeros(VAD_WINDOW_SAMPLES, dtype=np.float32)
        remaining = audio.size - offset
        tail[:remaining] = audio[offset:]
        vad.accept_waveform(tail)

    vad.flush()
    while not vad.empty():
        chunks.append(np.asarray(vad.front.samples, dtype=np.float32))
        vad.pop()

    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def compute_embedding(
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Extract an L2-normalized speaker embedding from 1-D float32 audio samples."""
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=sample_rate, waveform=audio)
    stream.input_finished()
    if not extractor.is_ready(stream):
        duration = audio.size / float(sample_rate)
        raise ValueError(
            f"Audio segment too short ({duration:.2f}s) to extract a speaker embedding."
        )
    embedding = np.asarray(extractor.compute(stream), dtype=np.float32)
    return l2_normalize(embedding)


def resolve_stored_path(path_value: str) -> Path:
    """Resolve a path stored relative to REPO_ROOT or as an absolute path."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def format_stored_path(path: Path) -> str:
    """Format a path relative to REPO_ROOT when possible for portable profiles."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def load_profiles(profiles_path: Path = DEFAULT_PROFILES_PATH) -> dict[str, Any]:
    """Load the speaker profiles JSON store, returning an empty store if missing."""
    if not profiles_path.is_file():
        return {"version": 1, "speakers": {}}
    with open(profiles_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not isinstance(data.get("speakers"), dict):
        raise ValueError(f"Invalid speaker profiles format in {profiles_path}")
    data.setdefault("version", 1)
    return data


def save_profiles(data: dict[str, Any], profiles_path: Path = DEFAULT_PROFILES_PATH) -> None:
    """Persist the speaker profiles JSON store atomically."""
    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = profiles_path.with_name(f"{profiles_path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=False)
        handle.write("\n")
    tmp_path.replace(profiles_path)


def upsert_model_embeddings(
    speaker_entry: dict[str, Any],
    model_id: str,
    vectors: list[np.ndarray],
) -> None:
    """Store normalized sample vectors and their centroid for model_id inside speaker_entry."""
    normalized = [l2_normalize(vec) for vec in vectors]
    centroid = l2_normalize(np.mean(np.stack(normalized, axis=0), axis=0))
    embeddings_map = speaker_entry.setdefault("embeddings", {})
    embeddings_map[model_id] = {
        "dim": int(centroid.size),
        "vectors": [vec.tolist() for vec in normalized],
        "centroid": centroid.tolist(),
        "updated_at": utc_now_iso(),
    }


def recompute_embeddings_from_wavs(
    speaker_name: str,
    speaker_entry: dict[str, Any],
    model_id: str,
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    vad_model_path: Optional[Path] = None,
) -> list[np.ndarray]:
    """Recompute speaker embeddings for model_id from saved enrollment WAV clips."""
    samples_meta = speaker_entry.get("samples", [])
    vectors: list[np.ndarray] = []
    for sample_info in samples_meta:
        wav_rel = sample_info.get("wav")
        if not wav_rel:
            continue
        wav_path = resolve_stored_path(wav_rel)
        if not wav_path.is_file():
            continue
        audio = load_wav_16k_mono(wav_path)
        if vad_model_path is not None:
            voiced = extract_voiced_audio(audio, vad_model_path)
            if voiced.size >= int(0.8 * SAMPLE_RATE):
                audio = voiced
        try:
            vectors.append(compute_embedding(extractor, audio))
        except ValueError as exc:
            print(
                f"Warning: skipping sample '{wav_path.name}' for '{speaker_name}': {exc}",
                file=sys.stderr,
                flush=True,
            )

    if vectors:
        upsert_model_embeddings(speaker_entry, model_id, vectors)
    return vectors


def build_speaker_manager(
    profiles_data: dict[str, Any],
    model_id: str,
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    profiles_path: Optional[Path] = None,
    vad_model_path: Optional[Path] = None,
) -> tuple[sherpa_onnx.SpeakerEmbeddingManager, dict[str, int], list[str]]:
    """Populate a sherpa-onnx SpeakerEmbeddingManager for the requested embedding model.

    Returns (manager, sample_counts_by_speaker, skipped_speakers).
    If a speaker lacks cached vectors for `model_id` but has saved WAVs, embeddings are
    computed automatically and persisted back to `profiles_path` (when provided).
    """
    manager = sherpa_onnx.SpeakerEmbeddingManager(extractor.dim)
    sample_counts: dict[str, int] = {}
    skipped: list[str] = []
    updated = False

    for name, entry in profiles_data.get("speakers", {}).items():
        embeddings_map = entry.get("embeddings", {})
        model_block = embeddings_map.get(model_id)
        vectors: list[np.ndarray] = []

        if model_block and int(model_block.get("dim", 0)) == extractor.dim:
            raw_vectors = model_block.get("vectors") or []
            vectors = [l2_normalize(np.asarray(v, dtype=np.float32)) for v in raw_vectors]
            if not vectors and model_block.get("centroid"):
                vectors = [l2_normalize(np.asarray(model_block["centroid"], dtype=np.float32))]

        if not vectors and entry.get("samples"):
            recomputed = recompute_embeddings_from_wavs(
                speaker_name=name,
                speaker_entry=entry,
                model_id=model_id,
                extractor=extractor,
                vad_model_path=vad_model_path,
            )
            if recomputed:
                vectors = recomputed
                updated = True

        if not vectors:
            skipped.append(name)
            continue

        added = manager.add(name, [vec.tolist() for vec in vectors])
        if not added:
            skipped.append(name)
            continue
        sample_counts[name] = len(vectors)

    if updated and profiles_path is not None:
        save_profiles(profiles_data, profiles_path)

    return manager, sample_counts, skipped


def rank_speakers(
    manager: sherpa_onnx.SpeakerEmbeddingManager,
    embedding: np.ndarray,
) -> list[tuple[str, float]]:
    """Return all registered speakers sorted from highest to lowest similarity score."""
    emb_list = np.asarray(embedding, dtype=np.float32).tolist()
    scored = [(name, float(manager.score(name, emb_list))) for name in manager.all_speakers]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored
