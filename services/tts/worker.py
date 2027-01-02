"""Headless persistent JSON-Lines TTS worker for Aiona.Host (`python -m tts --worker`)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
from typing import Any, Optional

import numpy as np

# Reserve the original stdout pipe strictly for JSON-Lines messages so third-party
# imports and warning prints cannot corrupt the C#/Python stdio protocol.
_PROTO_STDOUT = sys.stdout
sys.stdout = sys.stderr

from tts.speak import (
    DEFAULT_CHATTERBOX_CACHE,
    DEFAULT_VOICE,
    DEFAULT_VOICES_DIR,
    PiperTtsService,
    adapt_voice_for_language,
)
from wakeword.audio_archive import (
    DEFAULT_ARCHIVE_DIR,
    archive_tts_audio,
    resolve_audio_archive_enabled,
)

CORONA_BAND_COUNT = 24


def _emit(payload: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with lock:
        _PROTO_STDOUT.write(line + "\n")
        _PROTO_STDOUT.flush()


def _compute_corona_telemetry(chunk: np.ndarray, sample_rate: int, turn_id: str) -> dict[str, Any]:
    mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return {
            "type": "telemetry",
            "turn_id": turn_id,
            "level": 0.0,
            "dbfs": -120.0,
            "bands": [0.0] * CORONA_BAND_COUNT,
            "speaking": False,
        }

    rms = float(np.sqrt(np.mean(np.square(mono))))
    dbfs = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    level = round(max(0.0, min(1.0, (dbfs + 55.0) / 45.0)), 4)

    n = min(1024, mono.size)
    window = mono[-n:] * np.hanning(n).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(window))
    freqs = np.fft.rfftfreq(n, d=1.0 / max(1, sample_rate))
    band_edges = np.geomspace(80.0, min(7800.0, sample_rate * 0.48), CORONA_BAND_COUNT + 1)

    bands: list[float] = []
    for idx in range(CORONA_BAND_COUNT):
        mask = (freqs >= band_edges[idx]) & (freqs <= band_edges[idx + 1])
        mag = float(np.mean(spectrum[mask])) if np.any(mask) else 0.0
        scaled = max(0.0, min(1.0, math.log1p(mag * 4.0) / 4.2))
        bands.append(round(scaled, 4))

    return {
        "type": "telemetry",
        "turn_id": turn_id,
        "level": level,
        "dbfs": dbfs,
        "bands": bands,
        "speaking": True,
    }


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent JSON-Lines TTS worker for Aiona.Host.")
    parser.add_argument("--default-voice", default=DEFAULT_VOICE)
    parser.add_argument("--voices-dir", type=Path, default=DEFAULT_VOICES_DIR)
    parser.add_argument("--chatterbox-cache-dir", type=Path, default=DEFAULT_CHATTERBOX_CACHE)
    parser.add_argument("--chatterbox-device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--de-voice", default="de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx")
    parser.add_argument("--en-voice", default="en/en_US/lessac/medium/en_US-lessac-medium.onnx")
    parser.add_argument("--audio-archive", default="auto", choices=("auto", "on", "off"))
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--node-id", default="local")
    parser.add_argument("--room", default="default")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    archive_enabled = resolve_audio_archive_enabled(args.audio_archive)
    emit_lock = threading.Lock()
    cmd_queue: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
    stop_event = threading.Event()
    shutdown_event = threading.Event()
    voices_by_language = {"de": args.de_voice, "en": args.en_voice}

    service = PiperTtsService(
        voices_dir=args.voices_dir,
        chatterbox_cache_dir=args.chatterbox_cache_dir,
        chatterbox_device=args.chatterbox_device,
    )

    def _stdin_reader() -> None:
        try:
            for raw in sys.stdin:
                line = raw.lstrip("\ufeff").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError as exc:
                    _emit(
                        {
                            "type": "error",
                            "turn_id": "",
                            "message": f"Invalid JSON command on stdin: {exc}",
                        },
                        emit_lock,
                    )
                    continue
                if not isinstance(msg, dict):
                    continue
                cmd = str(msg.get("cmd") or "").strip().lower()
                if cmd == "stop":
                    stop_event.set()
                    continue
                if cmd == "shutdown":
                    cmd_queue.put(None)
                    return
                cmd_queue.put(msg)
        finally:
            shutdown_event.set()
            cmd_queue.put(None)

    _emit({"type": "ready", "default_voice": args.default_voice}, emit_lock)

    reader_thread = threading.Thread(target=_stdin_reader, name="tts-stdin-reader", daemon=True)
    reader_thread.start()

    try:
        while True:
            msg = cmd_queue.get()
            if msg is None:
                break

            cmd = str(msg.get("cmd") or "").strip().lower()
            if cmd != "speak":
                continue

            turn_id = str(msg.get("turn_id") or "")
            text = str(msg.get("text") or "").strip()
            voice_spec = str(msg.get("voice") or args.default_voice).strip() or args.default_voice
            language = str(msg.get("language") or "").strip().lower()

            if not text:
                _emit(
                    {
                        "type": "done",
                        "turn_id": turn_id,
                        "voice": voice_spec,
                        "duration_sec": 0.0,
                        "completed": True,
                    },
                    emit_lock,
                )
                continue

            stop_event.clear()
            effective_voice = adapt_voice_for_language(
                voice_spec,
                language,
                voices_by_language=voices_by_language,
            )

            try:
                sys.stderr.write(
                    f"[tts-worker] Synthesizing turn={turn_id} voice={effective_voice} chars={len(text)}\n"
                )
                sys.stderr.flush()
                synthesized_capture: dict[str, Any] = {}

                def _capture_synthesized(audio: np.ndarray, sample_rate: int, resolved_id: str) -> None:
                    synthesized_capture["audio"] = audio
                    synthesized_capture["sample_rate"] = sample_rate
                    synthesized_capture["voice"] = resolved_id

                speak_kwargs: dict[str, Any] = {
                    "text": text,
                    "voice_spec": effective_voice,
                    "stop_event": stop_event,
                    "on_audio_chunk": lambda chunk, sr, tid=turn_id: _emit(
                        _compute_corona_telemetry(chunk, sr, tid),
                        emit_lock,
                    ),
                }
                if archive_enabled:
                    speak_kwargs["on_audio_synthesized"] = _capture_synthesized

                info = service.speak(**speak_kwargs)
                duration_sec = float(info.get("duration_sec", 0.0))
                completed = bool(info.get("completed", True))
                resolved_voice = str(info.get("voice", effective_voice))

                audio_archive_path: Optional[str] = None
                meta_archive_path: Optional[str] = None
                captured_audio = synthesized_capture.get("audio")
                if archive_enabled and isinstance(captured_audio, np.ndarray) and captured_audio.size > 0:
                    try:
                        archived = archive_tts_audio(
                            captured_audio,
                            archive_dir=args.archive_dir,
                            voice_id=resolved_voice,
                            text=text,
                            language=language,
                            sample_rate=int(synthesized_capture.get("sample_rate", 24_000)),
                            node_id=args.node_id,
                            room=args.room,
                            source="tts_worker",
                            extra={
                                "turn_id": turn_id,
                                "completed": completed,
                                "synthesized_duration_sec": round(duration_sec, 4),
                            },
                        )
                        audio_archive_path = str(archived.wav_path)
                        meta_archive_path = str(archived.metadata_path)
                    except Exception as archive_exc:
                        sys.stderr.write(f"[tts-worker] Warning: failed to archive TTS audio: {archive_exc}\n")
                        sys.stderr.flush()

                sys.stderr.write(
                    f"[tts-worker] Finished turn={turn_id} voice={resolved_voice} duration={duration_sec:.2f}s completed={completed}\n"
                )
                sys.stderr.flush()
                _emit(
                    {
                        "type": "telemetry",
                        "turn_id": turn_id,
                        "level": 0.0,
                        "dbfs": -120.0,
                        "bands": [0.0] * CORONA_BAND_COUNT,
                        "speaking": False,
                    },
                    emit_lock,
                )
                done_payload: dict[str, Any] = {
                    "type": "done",
                    "turn_id": turn_id,
                    "voice": resolved_voice,
                    "duration_sec": duration_sec,
                    "completed": completed,
                }
                if audio_archive_path is not None:
                    done_payload["audio_archive_path"] = audio_archive_path
                if meta_archive_path is not None:
                    done_payload["meta_archive_path"] = meta_archive_path
                _emit(done_payload, emit_lock)
            except Exception as exc:
                _emit(
                    {
                        "type": "telemetry",
                        "turn_id": turn_id,
                        "level": 0.0,
                        "dbfs": -120.0,
                        "bands": [0.0] * CORONA_BAND_COUNT,
                        "speaking": False,
                    },
                    emit_lock,
                )
                _emit(
                    {
                        "type": "error",
                        "turn_id": turn_id,
                        "message": str(exc),
                    },
                    emit_lock,
                )
    finally:
        service.close()

    return 0
