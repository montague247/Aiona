"""Download the openWakeWord 'Hey Jarvis' model and wait for wake-word activation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import openwakeword.utils
from openwakeword.model import Model
import sounddevice as sd

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 1280  # 80 ms frames at 16 kHz (optimal for openWakeWord)
CHANNELS = 1
DEFAULT_THRESHOLD = 0.5
DEFAULT_DEBOUNCE_SECONDS = 2.0

WAKEWORD_NAME = "hey_jarvis"
WAKEWORD_ONNX_FILENAME = "hey_jarvis_v0.1.onnx"
MELSPEC_ONNX_FILENAME = "melspectrogram.onnx"
EMBEDDING_ONNX_FILENAME = "embedding_model.onnx"
VAD_ONNX_FILENAME = "silero_vad.onnx"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "openwakeword"


@dataclass(frozen=True)
class WakeWordModelPaths:
    """File paths for the downloaded openWakeWord ONNX assets."""

    wakeword: Path
    melspectrogram: Path
    embedding: Path
    vad: Path


def download_hey_jarvis_models(models_dir: Path = DEFAULT_MODELS_DIR) -> WakeWordModelPaths:
    """Download the 'Hey Jarvis' and shared feature ONNX models if not already present."""
    models_dir.mkdir(parents=True, exist_ok=True)

    paths = WakeWordModelPaths(
        wakeword=models_dir / WAKEWORD_ONNX_FILENAME,
        melspectrogram=models_dir / MELSPEC_ONNX_FILENAME,
        embedding=models_dir / EMBEDDING_ONNX_FILENAME,
        vad=models_dir / VAD_ONNX_FILENAME,
    )

    required = (paths.wakeword, paths.melspectrogram, paths.embedding, paths.vad)
    if any(not path.is_file() for path in required):
        openwakeword.utils.download_models(
            model_names=[WAKEWORD_NAME],
            target_directory=str(models_dir),
        )

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required openWakeWord model file(s) after download: {', '.join(missing)}"
        )

    return paths


def load_hey_jarvis_model(paths: WakeWordModelPaths) -> tuple[Model, str]:
    """Load the 'Hey Jarvis' openWakeWord model using the ONNX runtime."""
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
    threshold: float = DEFAULT_THRESHOLD,
    debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
    device: Optional[int | str] = None,
    continuous: bool = False,
) -> Optional[float]:
    """Listen to the microphone until 'Hey Jarvis' is detected.

    Returns the confidence score of the detection in single-shot mode, or None
    when stopped via KeyboardInterrupt.
    """
    print("Listening for 'Hey Jarvis'... (Press Ctrl+C to stop)", flush=True)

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
            predictions = model.predict(
                audio_chunk,
                threshold={model_key: threshold},
                debounce_time=debounce_seconds,
            )
            score = float(predictions.get(model_key, 0.0))

            if score >= threshold:
                print(f"Detected 'Hey Jarvis' (score={score:.3f})", flush=True)
                if not continuous:
                    return score
                model.reset()


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the openWakeWord 'Hey Jarvis' model and wait for wake-word activation."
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
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    if not 0.0 < args.threshold <= 1.0:
        print("Error: --threshold must be in (0, 1].", file=sys.stderr)
        return 2

    device: Optional[int | str] = args.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    try:
        paths = download_hey_jarvis_models(args.models_dir)
        model, model_key = load_hey_jarvis_model(paths)
        wait_for_wake_word(
            model=model,
            model_key=model_key,
            threshold=args.threshold,
            debounce_seconds=args.debounce,
            device=device,
            continuous=args.continuous,
        )
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
