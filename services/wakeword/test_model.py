"""Download an openWakeWord model and wait for wake-word activation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import openwakeword
import openwakeword.utils
from openwakeword.model import Model
import sounddevice as sd

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 1280  # 80 ms frames at 16 kHz (optimal for openWakeWord)
CHANNELS = 1
DEFAULT_THRESHOLD = 0.5
DEFAULT_DEBOUNCE_SECONDS = 2.0

DEFAULT_MODEL_NAME = "hey_jarvis"
MELSPEC_ONNX_FILENAME = "melspectrogram.onnx"
EMBEDDING_ONNX_FILENAME = "embedding_model.onnx"
VAD_ONNX_FILENAME = "silero_vad.onnx"
SHARED_ONNX_FILENAMES = {
    MELSPEC_ONNX_FILENAME,
    EMBEDDING_ONNX_FILENAME,
    VAD_ONNX_FILENAME,
}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "wakeword"


@dataclass(frozen=True)
class WakeWordModelPaths:
    """File paths for the downloaded openWakeWord ONNX assets."""

    display_name: str
    wakeword: Path
    melspectrogram: Path
    embedding: Path
    vad: Path


def _normalize_model_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _format_model_name(name: str) -> str:
    return name.replace("_", " ")


def list_available_models(models_dir: Path = DEFAULT_MODELS_DIR) -> list[str]:
    """Return available pre-trained openWakeWord model names plus local custom ONNX files."""
    models = list(openwakeword.MODELS.keys())
    known_filenames = {
        Path(entry["download_url"]).with_suffix(".onnx").name
        for entry in openwakeword.MODELS.values()
    } | SHARED_ONNX_FILENAMES

    if models_dir.is_dir():
        for path in sorted(models_dir.glob("*.onnx")):
            if path.name not in known_filenames:
                models.append(str(path))

    return models


def select_model_interactively(models_dir: Path = DEFAULT_MODELS_DIR) -> str:
    """Prompt the user to choose a model, defaulting to 'hey jarvis' when none is selected."""
    available = list_available_models(models_dir)
    print("Available wake-word models:", flush=True)
    for idx, model_name in enumerate(available, start=1):
        label = _format_model_name(model_name) if model_name in openwakeword.MODELS else model_name
        suffix = " (default)" if model_name == DEFAULT_MODEL_NAME else ""
        print(f"  {idx}. {label}{suffix}", flush=True)

    default_label = _format_model_name(DEFAULT_MODEL_NAME)
    while True:
        try:
            choice = input(
                f"Select a model [1-{len(available)} or name, default: {default_label}]: "
            ).strip()
        except EOFError:
            print(f"\nNo input provided; using default '{default_label}'.", flush=True)
            return DEFAULT_MODEL_NAME

        if not choice:
            return DEFAULT_MODEL_NAME

        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(available):
                return available[index - 1]
            print(f"Please enter a number between 1 and {len(available)}.", flush=True)
            continue

        try:
            resolve_model_spec(choice, models_dir)
            return choice
        except ValueError as exc:
            print(f"{exc} Please try again.", flush=True)


def resolve_model_spec(
    model_spec: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[Optional[str], Path, str]:
    """Resolve a model name or ONNX path to (pretrained_key, onnx_path, display_name)."""
    candidate_path = Path(model_spec).expanduser()
    if candidate_path.is_file():
        return None, candidate_path, candidate_path.stem

    in_models_dir = models_dir / model_spec
    if in_models_dir.is_file():
        return None, in_models_dir, in_models_dir.stem

    normalized = _normalize_model_name(model_spec)
    local_onnx = models_dir / f"{normalized}.onnx"
    if local_onnx.is_file():
        return None, local_onnx, _format_model_name(normalized)

    if normalized in openwakeword.MODELS:
        onnx_filename = Path(openwakeword.MODELS[normalized]["download_url"]).with_suffix(".onnx").name
        return normalized, models_dir / onnx_filename, _format_model_name(normalized)

    valid_names = ", ".join(_format_model_name(k) for k in openwakeword.MODELS.keys())
    raise ValueError(
        f"Unknown model '{model_spec}'. Choose one of [{valid_names}] or provide an existing .onnx file path."
    )


def _ensure_shared_onnx_models(models_dir: Path) -> tuple[Path, Path, Path]:
    """Ensure melspectrogram, embedding, and Silero VAD ONNX models exist in models_dir."""
    melspec = models_dir / MELSPEC_ONNX_FILENAME
    embedding = models_dir / EMBEDDING_ONNX_FILENAME
    vad = models_dir / VAD_ONNX_FILENAME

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

    return melspec, embedding, vad


def download_wake_word_models(
    model_spec: str = DEFAULT_MODEL_NAME,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> WakeWordModelPaths:
    """Download the requested wake-word and shared feature ONNX models if not already present."""
    models_dir.mkdir(parents=True, exist_ok=True)
    pretrained_key, wakeword_path, display_name = resolve_model_spec(model_spec, models_dir)

    melspec_path = models_dir / MELSPEC_ONNX_FILENAME
    embedding_path = models_dir / EMBEDDING_ONNX_FILENAME
    vad_path = models_dir / VAD_ONNX_FILENAME

    if pretrained_key is not None:
        required = (wakeword_path, melspec_path, embedding_path, vad_path)
        if any(not path.is_file() for path in required):
            openwakeword.utils.download_models(
                model_names=[pretrained_key],
                target_directory=str(models_dir),
            )
    else:
        melspec_path, embedding_path, vad_path = _ensure_shared_onnx_models(models_dir)
        required = (wakeword_path, melspec_path, embedding_path, vad_path)

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required openWakeWord model file(s) after download: {', '.join(missing)}"
        )

    return WakeWordModelPaths(
        display_name=display_name,
        wakeword=wakeword_path,
        melspectrogram=melspec_path,
        embedding=embedding_path,
        vad=vad_path,
    )


def load_wake_word_model(paths: WakeWordModelPaths) -> tuple[Model, str]:
    """Load the wake-word openWakeWord model using the ONNX runtime."""
    model = Model(
        wakeword_models=[str(paths.wakeword)],
        melspec_model_path=str(paths.melspectrogram),
        embedding_model_path=str(paths.embedding),
        inference_framework="onnx",
    )
    model_key = next(iter(model.models.keys()))
    return model, model_key


def wait_for_wake_word(
    model: Model,
    model_key: str,
    display_name: str = _format_model_name(DEFAULT_MODEL_NAME),
    threshold: float = DEFAULT_THRESHOLD,
    debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
    device: Optional[int | str] = None,
    continuous: bool = False,
    audio_archive: str | bool = "auto",
    archive_dir: Path = REPO_ROOT / "data" / "audio_archive",
    archive_pre_roll_seconds: float = 2.0,
) -> Optional[float]:
    """Listen to the microphone until the configured wake word is detected.

    Returns the confidence score of the detection in single-shot mode, or None
    when stopped via KeyboardInterrupt.
    """
    from wakeword.audio_archive import (
        AudioRingBuffer,
        archive_wakeword_match,
        resolve_audio_archive_enabled,
    )

    archive_enabled = resolve_audio_archive_enabled(audio_archive)
    ring_buffer = (
        AudioRingBuffer(
            sample_rate=SAMPLE_RATE,
            chunk_samples=CHUNK_SAMPLES,
            pre_roll_seconds=archive_pre_roll_seconds,
        )
        if archive_enabled
        else None
    )
    print(f"Listening for '{display_name}'... (Press Ctrl+C to stop)", flush=True)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=CHUNK_SAMPLES,
        channels=CHANNELS,
        dtype="int16",
        device=device,
    ) as stream:
        while True:
            frames, overflowed = stream.read(CHUNK_SAMPLES)
            if overflowed:
                print("Warning: audio input buffer overflowed.", file=sys.stderr, flush=True)

            audio_chunk = np.asarray(frames[:, 0], dtype=np.int16)
            if ring_buffer is not None:
                ring_buffer.append(audio_chunk)

            predictions = model.predict(
                audio_chunk,
                threshold={model_key: threshold},
                debounce_time=debounce_seconds,
            )

            for label, raw_score in predictions.items():
                score = float(raw_score)
                if score >= threshold:
                    detected_label = (
                        display_name if label == model_key else _format_model_name(label)
                    )
                    if ring_buffer is not None:
                        archived = archive_wakeword_match(
                            ring_buffer.snapshot(),
                            archive_dir=archive_dir,
                            model_id=model_key,
                            phrase=detected_label,
                            score=score,
                            threshold=threshold,
                            debounce_seconds=debounce_seconds,
                            source="wakeword_cli",
                            sample_rate=SAMPLE_RATE,
                            channels=CHANNELS,
                        )
                        ring_buffer.clear()
                        print(f"Archived match audio: {archived.wav_path}", flush=True)
                    print(f"Detected '{detected_label}' (score={score:.3f})", flush=True)
                    if not continuous:
                        return score
                    model.reset()
                    break


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    available_names = ", ".join(_format_model_name(name) for name in openwakeword.MODELS.keys())
    parser = argparse.ArgumentParser(
        description=(
            "Download an openWakeWord model and wait for wake-word activation. "
            f"Available pre-trained models: {available_names}."
        )
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help=(
            "Pre-trained model name (e.g. 'hey jarvis', 'alexa') or path to a .onnx file. "
            "If omitted, displays an interactive model list defaulting to 'hey jarvis'."
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="model_flag",
        default=None,
        help="Alternative flag to specify the wake-word model name or .onnx path.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory to store downloaded models (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Detection confidence threshold between 0 and 1 (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--debounce",
        type=float,
        default=DEFAULT_DEBOUNCE_SECONDS,
        help=f"Minimum seconds between repeated detections (default: {DEFAULT_DEBOUNCE_SECONDS})",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional sounddevice input device index or name",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Keep listening after activation instead of exiting on first detection",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Run as a headless JSON-lines worker process for service orchestration",
    )
    parser.add_argument(
        "--node-id",
        default="local",
        help="Logical node identifier attached to worker activation events (default: local)",
    )
    parser.add_argument(
        "--room",
        default="default",
        help="Room label attached to worker activation events (default: default)",
    )
    parser.add_argument(
        "--exit-on-stdin-eof",
        action="store_true",
        help="Exit worker mode cleanly when stdin reaches EOF (used by parent supervisors)",
    )
    parser.add_argument(
        "--audio-archive",
        choices=("auto", "on", "off"),
        default="auto",
        help="Archive matching wake-word audio clips and metadata (auto=active only in dev env)",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=REPO_ROOT / "data" / "audio_archive",
        help="Root directory for archived matched audio clips and metadata",
    )
    parser.add_argument(
        "--archive-pre-roll",
        type=float,
        default=2.0,
        help="Seconds of pre-roll audio captured up to each wake-word match (default: 2.0)",
    )
    parser.add_argument(
        "--speaker-id",
        choices=("auto", "on", "off"),
        default="auto",
        help="Identify speaker from wake-word audio in worker mode (auto=enabled when profiles exist)",
    )
    parser.add_argument(
        "--speaker-model",
        default="wespeaker-resnet34-lm",
        help="Speaker embedding model ID for wake-word speaker identification",
    )
    parser.add_argument(
        "--speaker-models-dir",
        type=Path,
        default=REPO_ROOT / "models" / "speaker",
        help="Directory containing speaker ONNX models",
    )
    parser.add_argument(
        "--speaker-profiles",
        type=Path,
        default=REPO_ROOT / "models" / "speaker" / "profiles.json",
        help="Path to speaker profiles JSON store",
    )
    parser.add_argument(
        "--speaker-threshold",
        type=float,
        default=0.55,
        help="Cosine similarity threshold for wake-word speaker identification (default: 0.55)",
    )
    parser.add_argument(
        "--speaker-min-margin",
        type=float,
        default=0.03,
        help="Minimum similarity margin between top-1 and top-2 speakers (default: 0.03)",
    )
    parser.add_argument(
        "--continuous-stt",
        action="store_true",
        help="Keep listening continuously after wake-word detection for VAD + Speaker ID + Whisper STT",
    )
    parser.add_argument(
        "--stt-model",
        default="whisper-large-v3",
        help="sherpa-onnx Whisper, Qwen3-ASR, or Parakeet TDT STT model ID (default: whisper-large-v3)",
    )
    parser.add_argument(
        "--stt-models-dir",
        type=Path,
        default=REPO_ROOT / "models" / "stt",
        help="Directory for downloaded STT models",
    )
    parser.add_argument(
        "--stt-language-candidates",
        default="de,en",
        help="Comma-separated Whisper candidate languages (default: de,en)",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        help="Silero VAD speech detection threshold (default: 0.5)",
    )
    parser.add_argument(
        "--min-speech-seconds",
        type=float,
        default=0.45,
        help="Minimum speech segment duration for STT (default: 0.45)",
    )
    parser.add_argument(
        "--min-silence-seconds",
        type=float,
        default=0.7,
        help="Trailing silence duration ending an utterance (default: 0.7)",
    )
    parser.add_argument(
        "--max-utterance-seconds",
        type=float,
        default=20.0,
        help="Maximum utterance length before forced segmentation (default: 20.0)",
    )
    parser.add_argument(
        "--no-archive-utterances",
        action="store_true",
        help="Disable archiving active-listening STT utterances while keeping wake-word match archiving",
    )
    parser.add_argument(
        "--inactivity-timeout",
        type=float,
        default=60.0,
        help="Seconds of silence before returning from active listening to wake-word standby (default: 60.0)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    if not 0.0 < args.threshold <= 1.0:
        print("Error: --threshold must be in (0, 1].", file=sys.stderr)
        return 2

    if args.model is not None and args.model_flag is not None:
        print("Error: specify the model either positionally or with --model, not both.", file=sys.stderr)
        return 2

    selected_model = args.model if args.model is not None else args.model_flag

    device: Optional[int | str] = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    if args.worker:
        from wakeword.worker import run_wakeword_worker

        return run_wakeword_worker(
            model_spec=selected_model,
            models_dir=args.models_dir,
            threshold=args.threshold,
            debounce_seconds=args.debounce,
            device=device,
            node_id=args.node_id,
            room=args.room,
            exit_on_stdin_eof=args.exit_on_stdin_eof,
            audio_archive=args.audio_archive,
            archive_dir=args.archive_dir,
            archive_pre_roll_seconds=args.archive_pre_roll,
            speaker_id_mode=args.speaker_id,
            speaker_model=args.speaker_model,
            speaker_models_dir=args.speaker_models_dir,
            speaker_profiles_path=args.speaker_profiles,
            speaker_threshold=args.speaker_threshold,
            speaker_min_margin=args.speaker_min_margin,
            continuous_stt=args.continuous_stt,
            stt_model=args.stt_model,
            stt_models_dir=args.stt_models_dir,
            stt_language_candidates=args.stt_language_candidates,
            vad_threshold=args.vad_threshold,
            min_speech_seconds=args.min_speech_seconds,
            min_silence_seconds=args.min_silence_seconds,
            max_utterance_seconds=args.max_utterance_seconds,
            archive_utterances=not args.no_archive_utterances,
            inactivity_timeout_seconds=args.inactivity_timeout,
        )

    try:
        if selected_model is None:
            selected_model = select_model_interactively(args.models_dir)

        paths = download_wake_word_models(selected_model, args.models_dir)
        model, model_key = load_wake_word_model(paths)
        wait_for_wake_word(
            model=model,
            model_key=model_key,
            display_name=paths.display_name,
            threshold=args.threshold,
            debounce_seconds=args.debounce,
            device=device,
            continuous=args.continuous,
            audio_archive=args.audio_archive,
            archive_dir=args.archive_dir,
            archive_pre_roll_seconds=args.archive_pre_roll,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
