"""Headless JSON-lines wake-word & continuous active-listening STT worker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Optional

import numpy as np
import sounddevice as sd

# Reserve the original stdout pipe strictly for JSON-Lines protocol events.
_PROTO_STDOUT = sys.stdout
sys.stdout = sys.stderr

from wakeword.audio_archive import (
    AudioRingBuffer,
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_PRE_ROLL_SECONDS,
    archive_utterance_match,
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

VAD_WINDOW_SAMPLES = 512
POST_WAKEWORD_GUARD_SECONDS = 0.20
_EMPTY_TRANSCRIPT_RE = re.compile(
    r"^[\s\[\]().,!?*_~-]*$|^\[(?:blank_audio|music|silence|applause)\]$",
    re.IGNORECASE,
)
_EMIT_LOCK = threading.Lock()


def emit_event(payload: dict[str, Any]) -> None:
    """Write one compact JSON event line to stdout atomically for parent supervision."""
    line = json.dumps(payload, ensure_ascii=True) + "\n"
    with _EMIT_LOCK:
        _PROTO_STDOUT.write(line)
        _PROTO_STDOUT.flush()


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


def build_transcript_event(
    text: str,
    detected_language: str,
    duration_ms: int,
    inference_ms: int,
    node_id: str = "local",
    room: str = "default",
    audio_archive_path: Optional[str] = None,
    meta_archive_path: Optional[str] = None,
    speaker: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Create an STT utterance payload matching Aiona.Workers JSON contracts."""
    payload: dict[str, Any] = {
        "type": "stt_transcript",
        "text": text,
        "detected_language": detected_language,
        "duration_ms": int(duration_ms),
        "inference_ms": int(inference_ms),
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


def is_blank_transcript(text: str) -> bool:
    """Return True when STT output is empty or Whisper non-speech markup."""
    stripped = (text or "").strip()
    return not stripped or bool(_EMPTY_TRANSCRIPT_RE.match(stripped))


def parse_control_command(line: str) -> Optional[dict[str, Any]]:
    """Parse a JSON control message received on stdin, ignoring empty or invalid lines."""
    text = line.lstrip("\ufeff").strip()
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


def _create_vad_and_stt(
    *,
    repo_root: Path,
    speaker_models_dir: Path,
    stt_model: str,
    stt_models_dir: Optional[Path],
    stt_language_candidates: str,
    vad_threshold: float,
    min_silence_seconds: float,
    min_speech_seconds: float,
    max_utterance_seconds: float,
) -> tuple[Any, Any]:
    from speaker.common import create_vad, ensure_vad_model
    from ui.stt import create_stt_engine

    vad_path = ensure_vad_model(speaker_models_dir)
    vad = create_vad(
        vad_model_path=vad_path,
        threshold=vad_threshold,
        min_silence_duration=min_silence_seconds,
        min_speech_duration=min_speech_seconds,
        max_speech_duration=max_utterance_seconds,
        buffer_size_in_seconds=max(30.0, max_utterance_seconds + 15.0),
    )
    stt_dir = stt_models_dir or (repo_root / "models" / "stt")
    stt_engine = create_stt_engine(
        model_id=stt_model,
        models_dir=stt_dir,
        language="",
        language_candidates=stt_language_candidates,
        num_threads=4,
    )
    return vad, stt_engine


def _start_utterance_consumer(
    *,
    utt_queue: "queue.Queue[Optional[np.ndarray]]",
    stop_event: threading.Event,
    stt_engine: Any,
    speaker_identifier: Any,
    stt_model: str,
    node_id: str,
    room: str,
    archive_active: bool,
    archive_dir: Path,
    speaker_threshold: float,
    active_mode_getter: Any,
) -> threading.Thread:
    def _consumer() -> None:
        while not stop_event.is_set():
            try:
                seg = utt_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if seg is None:
                return

            if not active_mode_getter():
                continue

            try:
                pcm16 = np.clip(seg * 32767.0, -32768.0, 32767.0).astype(np.int16)
                speaker_match = (
                    speaker_identifier.identify_pcm16(pcm16)
                    if speaker_identifier is not None and pcm16.size > 0
                    else None
                )
                speaker_payload = speaker_match.to_event_fields() if speaker_match is not None else None

                stt_result = stt_engine.transcribe(seg)
                transcript = stt_result.text.strip()
                if is_blank_transcript(transcript):
                    continue

                detected_lang = stt_result.language or "en"
                wav_path_str: Optional[str] = None
                meta_path_str: Optional[str] = None
                if archive_active:
                    try:
                        archived = archive_utterance_match(
                            pcm16,
                            archive_dir=archive_dir,
                            model_id=stt_model,
                            transcript=transcript,
                            language=detected_lang,
                            score=speaker_match.confidence if speaker_match is not None else 1.0,
                            threshold=speaker_threshold if speaker_match is not None else 0.0,
                            node_id=node_id,
                            room=room,
                            source="stt_worker",
                            sample_rate=SAMPLE_RATE,
                            channels=CHANNELS,
                            speaker_id=speaker_match.speaker_id if speaker_match is not None else None,
                            extra={
                                "stt_inference_ms": stt_result.inference_ms,
                                **(
                                    {
                                        "speaker_name": speaker_match.speaker_name,
                                        "speaker_confidence": round(speaker_match.confidence, 4),
                                        "speaker_margin": round(speaker_match.margin, 4),
                                        "speaker_verified": speaker_match.verified,
                                    }
                                    if speaker_match is not None
                                    else {}
                                ),
                            },
                        )
                        wav_path_str = str(archived.wav_path)
                        meta_path_str = str(archived.metadata_path)
                    except Exception as archive_exc:
                        print(
                            f"Warning: failed to archive utterance audio: {archive_exc}",
                            file=sys.stderr,
                            flush=True,
                        )

                emit_event(
                    build_transcript_event(
                        text=transcript,
                        detected_language=detected_lang,
                        duration_ms=int(round(stt_result.audio_duration_sec * 1000)),
                        inference_ms=stt_result.inference_ms,
                        node_id=node_id,
                        room=room,
                        audio_archive_path=wav_path_str,
                        meta_archive_path=meta_path_str,
                        speaker=speaker_payload,
                    )
                )
            except Exception as exc:
                emit_event({"type": "error", "message": f"STT processing failed: {exc}"})

    thread = threading.Thread(target=_consumer, name="wakeword-stt-consumer", daemon=True)
    thread.start()
    return thread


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
    continuous_stt: bool = False,
    stt_model: str = "whisper-large-v3",
    stt_models_dir: Optional[Path] = None,
    stt_language_candidates: str = "de,en",
    vad_threshold: float = 0.5,
    min_speech_seconds: float = 0.45,
    min_silence_seconds: float = 0.7,
    max_utterance_seconds: float = 20.0,
    archive_utterances: bool = True,
    inactivity_timeout_seconds: float = 60.0,
) -> int:
    """Stream microphone frames for wakeword standby and continuous active STT listening."""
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

    vad = None
    stt_engine = None
    utt_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=16)
    state_lock = threading.Lock()
    listening_mode = "standby"
    last_activity_mono = time.monotonic()
    ignore_vad_until = 0.0
    tts_active = False

    def _is_active() -> bool:
        with state_lock:
            return listening_mode == "active"

    if continuous_stt:
        try:
            vad, stt_engine = _create_vad_and_stt(
                repo_root=repo_root,
                speaker_models_dir=spk_dir,
                stt_model=stt_model,
                stt_models_dir=stt_models_dir,
                stt_language_candidates=stt_language_candidates,
                vad_threshold=vad_threshold,
                min_silence_seconds=min_silence_seconds,
                min_speech_seconds=min_speech_seconds,
                max_utterance_seconds=max_utterance_seconds,
            )
            _start_utterance_consumer(
                utt_queue=utt_queue,
                stop_event=(stop_event := threading.Event()),
                stt_engine=stt_engine,
                speaker_identifier=speaker_identifier,
                stt_model=stt_model,
                node_id=node_id,
                room=room,
                archive_active=archive_enabled and archive_utterances,
                archive_dir=archive_dir,
                speaker_threshold=speaker_threshold,
                active_mode_getter=_is_active,
            )
        except Exception as exc:
            emit_event({"type": "error", "message": f"Failed to initialize continuous STT: {exc}"})
            return 1
    else:
        stop_event = threading.Event()

    cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    _start_stdin_reader(cmd_queue, stop_event, exit_on_eof=exit_on_stdin_eof)

    min_stt_samples = int(max(0.2, min_speech_seconds) * SAMPLE_RATE)
    max_seg_samples = int(max(2.0, max_utterance_seconds) * SAMPLE_RATE)
    ww_accum = np.empty(0, dtype=np.int16)
    last_speech_heartbeat = 0.0

    def _switch_to_standby(model: Any, reason: str) -> None:
        nonlocal listening_mode, ww_accum
        with state_lock:
            if listening_mode == "standby":
                return
            listening_mode = "standby"
        if vad is not None:
            vad.reset()
        ww_accum = np.empty(0, dtype=np.int16)
        if ring_buffer is not None:
            ring_buffer.clear()
        model.reset()
        emit_event({"type": "mode_changed", "mode": "standby", "reason": reason})

    def _switch_to_active(reason: str) -> None:
        nonlocal listening_mode, last_activity_mono, ignore_vad_until, ww_accum
        if not continuous_stt or vad is None:
            return
        with state_lock:
            listening_mode = "active"
        last_activity_mono = time.monotonic()
        ignore_vad_until = last_activity_mono + POST_WAKEWORD_GUARD_SECONDS
        vad.reset()
        ww_accum = np.empty(0, dtype=np.int16)
        emit_event({"type": "mode_changed", "mode": "active", "reason": reason})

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
                "continuous_stt": continuous_stt,
            }
        )

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=VAD_WINDOW_SAMPLES,
            channels=CHANNELS,
            dtype="float32",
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
                        if vad is not None:
                            vad.reset()
                        if ring_buffer is not None:
                            ring_buffer.clear()
                        ww_accum = np.empty(0, dtype=np.int16)
                    elif command_name == "reload_speakers":
                        if speaker_identifier is not None:
                            speaker_identifier.reload(force=True)
                    elif command_name == "set_tts_active":
                        tts_active = bool(cmd.get("active", False))
                        if tts_active and vad is not None:
                            vad.reset()
                    elif command_name == "set_mode":
                        req_mode = str(cmd.get("mode") or "").strip().lower()
                        if req_mode == "standby":
                            _switch_to_standby(model, "host command")
                        elif req_mode in {"active", "activelistening"}:
                            _switch_to_active("host command")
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
                                ww_accum = np.empty(0, dtype=np.int16)
                                emit_event(
                                    {
                                        "type": "ready",
                                        "model_id": active_spec,
                                        "phrase": paths.display_name,
                                        "node_id": node_id,
                                        "room": room,
                                        "continuous_stt": continuous_stt,
                                    }
                                )
                            except Exception as exc:
                                emit_event({"type": "error", "message": f"Failed to load model '{new_model}': {exc}"})

                if stop_event.is_set():
                    break

                frames, overflowed = stream.read(VAD_WINDOW_SAMPLES)
                if overflowed:
                    print("Warning: audio input buffer overflowed.", file=sys.stderr, flush=True)

                chunk_f32 = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
                now = time.monotonic()

                if tts_active:
                    if vad is not None:
                        vad.reset()
                    ww_accum = np.empty(0, dtype=np.int16)
                    last_activity_mono = now
                    continue

                if not _is_active():
                    pcm16 = np.clip(chunk_f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)
                    ww_accum = np.concatenate((ww_accum, pcm16)) if ww_accum.size else pcm16
                    while ww_accum.size >= CHUNK_SAMPLES:
                        ww_chunk = ww_accum[:CHUNK_SAMPLES]
                        ww_accum = ww_accum[CHUNK_SAMPLES:]
                        if ring_buffer is not None:
                            ring_buffer.append(ww_chunk)

                        predictions = model.predict(
                            ww_chunk,
                            threshold={model_key: threshold},
                            debounce_time=debounce_seconds,
                        )

                        matched = False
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
                                _switch_to_active(f"wake word '{phrase}'")
                                matched = True
                                break
                        if matched:
                            break
                    continue

                # Active continuous listening mode -> Silero VAD -> STT + Speaker + Archive
                if vad is None:
                    _switch_to_standby(model, "vad unavailable")
                    continue

                if now < ignore_vad_until:
                    vad.reset()
                    continue

                vad.accept_waveform(chunk_f32)
                if vad.is_speech_detected():
                    last_activity_mono = now
                    if (now - last_speech_heartbeat) >= 0.75:
                        last_speech_heartbeat = now
                        emit_event({"type": "speech_activity", "node_id": node_id, "room": room})

                while not vad.empty():
                    seg = vad.front
                    seg_samples = np.asarray(seg.samples, dtype=np.float32)
                    vad.pop()
                    if seg_samples.size > max_seg_samples:
                        seg_samples = seg_samples[-max_seg_samples:]
                    if seg_samples.size >= min_stt_samples:
                        last_activity_mono = now
                        try:
                            utt_queue.put_nowait(seg_samples)
                        except queue.Full:
                            print("Warning: STT utterance queue full; dropped segment.", file=sys.stderr, flush=True)

                if inactivity_timeout_seconds > 0 and (now - last_activity_mono) >= inactivity_timeout_seconds:
                    _switch_to_standby(model, f"{inactivity_timeout_seconds:g}s inactivity timeout")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        emit_event({"type": "error", "message": str(exc)})
        return 1
    finally:
        stop_event.set()
        try:
            utt_queue.put_nowait(None)
        except queue.Full:
            pass

    emit_event({"type": "stopped"})
    return 0
