"""Headless JSON-lines wake-word activation worker for C#/.NET worker supervision."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import sys
import threading
from typing import Any, Optional

import numpy as np
import sounddevice as sd

from wakeword.audio_archive import (
    AudioRingBuffer,
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_PRE_ROLL_SECONDS,
    archive_wakeword_match,
    resolve_audio_archive_enabled,
)
from wakeword.test_model import (
    CHANNELS,
    CHUNK_SAMPLES,
    DEFAULT_DEBOUNCE_SECONDS,
    DEFAULT_MODELS_DIR,
    DEFAULT_MODEL_NAME,
    DEFAULT_THRESHOLD,
    SAMPLE_RATE,
    _format_model_name,
    download_wake_word_models,
    load_wake_word_model,
)


def emit_event(payload: dict[str, Any]) -> None:
    """Write one compact JSON event line to stdout for parent process consumption."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def build_detection_event(
    model_id: str,
    phrase: str,
    score: float,
    node_id: str = "local",
    room: str = "default",
    audio_archive_path: Optional[str] = None,
    meta_archive_path: Optional[str] = None,
    speaker: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Create a wakeword activation payload matching Aiona.Workers JSON contracts."""
    payload: dict[str, Any] = {
        "type": "wakeword_detected",
        "model_id": model_id,
        "phrase": phrase,
        "score": round(float(score), 4),
        "node_id": node_id,
        "room": room,
        "detected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if audio_archive_path:
        payload["audio_archive_path"] = audio_archive_path
    if meta_archive_path:
        payload["meta_archive_path"] = meta_archive_path
    if speaker:
        payload.update(speaker)
    return payload


def parse_control_command(line: str) -> Optional[dict[str, Any]]:
    """Parse a JSON control message received on stdin, ignoring empty or invalid lines."""
    text = line.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_worker_default_model(models_dir: Path = DEFAULT_MODELS_DIR) -> str:
    """Pick custom 'aiona.onnx' when present in models_dir, otherwise fall back to DEFAULT_MODEL_NAME."""
    aiona_onnx = models_dir / "aiona.onnx"
    if aiona_onnx.is_file():
        return "aiona"
    return DEFAULT_MODEL_NAME


def _start_stdin_reader(
    cmd_queue: "queue.Queue[dict[str, Any]]",
    stop_event: threading.Event,
    exit_on_eof: bool,
) -> threading.Thread:
    def _reader() -> None:
        while not stop_event.is_set():
            line = sys.stdin.readline()
            if line == "":
                if exit_on_eof:
                    stop_event.set()
                return
            cmd = parse_control_command(line)
            if cmd is not None:
                cmd_queue.put(cmd)

    thread = threading.Thread(target=_reader, name="wakeword-stdin-reader", daemon=True)
    thread.start()
    return thread


def _create_speaker_identifier(
    mode: str | bool,
    speaker_model: str,
    speaker_models_dir: Path,
    speaker_profiles_path: Path,
    speaker_threshold: float,
    speaker_min_margin: float,
) -> Any:
    try:
        from speaker.wakeword_id import WakewordSpeakerIdentifier, resolve_speaker_id_mode

        if resolve_speaker_id_mode(mode) is False:
            return None
        identifier = WakewordSpeakerIdentifier(
            mode=mode,
            model_id=speaker_model,
            models_dir=speaker_models_dir,
            profiles_path=speaker_profiles_path,
            threshold=speaker_threshold,
            min_margin=speaker_min_margin,
        )
        identifier.initialize()
        return identifier
    except Exception as exc:
        print(f"Warning: unable to initialize wakeword speaker ID: {exc}", file=sys.stderr, flush=True)
        return None


def run_wakeword_worker(
    model_spec: Optional[str] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    threshold: float = DEFAULT_THRESHOLD,
    debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
    device: Optional[int | str] = None,
    node_id: str = "local",
    room: str = "default",
    exit_on_stdin_eof: bool = False,
    audio_archive: str | bool = "auto",
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    archive_pre_roll_seconds: float = DEFAULT_PRE_ROLL_SECONDS,
    speaker_id_mode: str | bool = "auto",
    speaker_model: str = "wespeaker-resnet34-lm",
    speaker_models_dir: Optional[Path] = None,
    speaker_profiles_path: Optional[Path] = None,
    speaker_threshold: float = 0.55,
    speaker_min_margin: float = 0.03,
) -> int:
    """Stream microphone frames through openWakeWord and emit JSON activation lines on stdout."""
    active_spec = model_spec or resolve_worker_default_model(models_dir)
    archive_enabled = resolve_audio_archive_enabled(audio_archive)
    repo_root = Path(__file__).resolve().parents[2]
    spk_dir = speaker_models_dir or (repo_root / "models" / "speaker")
    spk_profiles = speaker_profiles_path or (spk_dir / "profiles.json")
    speaker_identifier = _create_speaker_identifier(
        speaker_id_mode,
        speaker_model,
        spk_dir,
        spk_profiles,
        speaker_threshold,
        speaker_min_margin,
    )
    need_ring_buffer = archive_enabled or (speaker_identifier is not None)
    ring_buffer = (
        AudioRingBuffer(
            sample_rate=SAMPLE_RATE,
            chunk_samples=CHUNK_SAMPLES,
            pre_roll_seconds=archive_pre_roll_seconds,
        )
        if need_ring_buffer
        else None
    )
    stop_event = threading.Event()
    cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    _start_stdin_reader(cmd_queue, stop_event, exit_on_eof=exit_on_stdin_eof)

    try:
        paths = download_wake_word_models(active_spec, models_dir)
        model, model_key = load_wake_word_model(paths)
        emit_event(
            {
                "type": "ready",
                "model_id": active_spec,
                "phrase": paths.display_name,
                "node_id": node_id,
                "room": room,
            }
        )

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=CHUNK_SAMPLES,
            channels=CHANNELS,
            dtype="int16",
            device=device,
        ) as stream:
            while not stop_event.is_set():
                while True:
                    try:
                        cmd = cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    command_name = str(cmd.get("command") or "").strip().lower()
                    if command_name == "stop":
                        stop_event.set()
                        break
                    if command_name == "reset":
                        model.reset()
                        if ring_buffer is not None:
                            ring_buffer.clear()
                    elif command_name == "reload_speakers":
                        if speaker_identifier is not None:
                            speaker_identifier.reload(force=True)
                    elif command_name == "load_model":
                        new_model = str(cmd.get("model") or "").strip()
                        if new_model:
                            try:
                                next_paths = download_wake_word_models(new_model, models_dir)
                                next_model, next_key = load_wake_word_model(next_paths)
                                active_spec = new_model
                                paths = next_paths
                                model, model_key = next_model, next_key
                                if ring_buffer is not None:
                                    ring_buffer.clear()
                                emit_event(
                                    {
                                        "type": "ready",
                                        "model_id": active_spec,
                                        "phrase": paths.display_name,
                                        "node_id": node_id,
                                        "room": room,
                                    }
                                )
                            except Exception as exc:
                                emit_event({"type": "error", "message": f"Failed to load model '{new_model}': {exc}"})

                if stop_event.is_set():
                    break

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
                        phrase = paths.display_name if label == model_key else _format_model_name(label)
                        pre_roll_pcm = ring_buffer.snapshot() if ring_buffer is not None else np.empty(0, dtype=np.int16)
                        speaker_match = (
                            speaker_identifier.identify_pcm16(pre_roll_pcm)
                            if speaker_identifier is not None and pre_roll_pcm.size > 0
                            else None
                        )
                        speaker_payload = speaker_match.to_event_fields() if speaker_match is not None else None

                        wav_archive_path: Optional[str] = None
                        meta_archive_path: Optional[str] = None
                        if archive_enabled and ring_buffer is not None:
                            try:
                                archived = archive_wakeword_match(
                                    pre_roll_pcm,
                                    archive_dir=archive_dir,
                                    model_id=active_spec,
                                    phrase=phrase,
                                    score=score,
                                    threshold=threshold,
                                    debounce_seconds=debounce_seconds,
                                    node_id=node_id,
                                    room=room,
                                    source="wakeword_worker",
                                    sample_rate=SAMPLE_RATE,
                                    channels=CHANNELS,
                                    speaker_id=speaker_match.speaker_id if speaker_match is not None else None,
                                    extra=(
                                        {
                                            "speaker_name": speaker_match.speaker_name,
                                            "speaker_confidence": round(speaker_match.confidence, 4),
                                            "speaker_margin": round(speaker_match.margin, 4),
                                            "speaker_verified": speaker_match.verified,
                                        }
                                        if speaker_match is not None
                                        else None
                                    ),
                                )
                                wav_archive_path = str(archived.wav_path)
                                meta_archive_path = str(archived.metadata_path)
                            except Exception as archive_exc:
                                print(
                                    f"Warning: failed to archive wakeword audio: {archive_exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )

                        if ring_buffer is not None:
                            ring_buffer.clear()

                        emit_event(
                            build_detection_event(
                                model_id=active_spec,
                                phrase=phrase,
                                score=score,
                                node_id=node_id,
                                room=room,
                                audio_archive_path=wav_archive_path,
                                meta_archive_path=meta_archive_path,
                                speaker=speaker_payload,
                            )
                        )
                        model.reset()
                        break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        emit_event({"type": "error", "message": str(exc)})
        return 1

    emit_event({"type": "stopped"})
    return 0
