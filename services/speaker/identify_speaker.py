"""Continuous speaker identification testing service for Aiona."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np
import sherpa_onnx
import sounddevice as sd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speaker.common import (
    CHANNELS,
    DEFAULT_MIN_MARGIN,
    DEFAULT_MODEL_ID,
    DEFAULT_PROFILES_PATH,
    DEFAULT_SPEAKER_DIR,
    DEFAULT_THRESHOLD,
    DEFAULT_VAD_THRESHOLD,
    SAMPLE_RATE,
    SPEAKER_MODELS,
    VAD_WINDOW_SAMPLES,
    build_speaker_manager,
    compute_embedding,
    create_extractor,
    create_vad,
    ensure_speaker_model,
    ensure_vad_model,
    load_profiles,
    load_wav_16k_mono,
    parse_device_arg,
    print_input_devices,
    rank_speakers,
)

DEFAULT_MIN_SPEECH_SECONDS = 1.0
DEFAULT_WINDOW_SECONDS = 3.0
DEFAULT_HOP_SECONDS = 1.0
DEFAULT_MIN_SILENCE_SECONDS = 0.45
MAX_FINAL_SEGMENT_SECONDS = 12.0


@dataclass(frozen=True)
class IdentificationResult:
    """Result of matching a speech segment against registered speakers."""

    speaker: Optional[str]
    best_candidate: Optional[str]
    best_score: float
    second_candidate: Optional[str]
    second_score: float
    margin: float
    duration_sec: float
    scores: list[tuple[str, float]]
    is_final: bool

    @property
    def matched(self) -> bool:
        return self.speaker is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "stage": "final" if self.is_final else "live",
            "speaker": self.speaker,
            "best_candidate": self.best_candidate,
            "best_score": round(self.best_score, 4),
            "second_candidate": self.second_candidate,
            "second_score": round(self.second_score, 4),
            "margin": round(self.margin, 4),
            "duration_sec": round(self.duration_sec, 3),
            "scores": {name: round(score, 4) for name, score in self.scores},
        }


def classify_segment(
    samples: np.ndarray,
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    manager: sherpa_onnx.SpeakerEmbeddingManager,
    threshold: float,
    min_margin: float,
    is_final: bool,
) -> Optional[IdentificationResult]:
    """Extract an embedding from audio samples and score against registered speakers."""
    audio = np.asarray(samples, dtype=np.float32)
    duration_sec = audio.size / float(SAMPLE_RATE)
    try:
        embedding = compute_embedding(extractor, audio)
    except ValueError:
        return None

    ranked = rank_speakers(manager, embedding)
    if not ranked:
        return None

    best_name, best_score = ranked[0]
    if len(ranked) > 1:
        second_name, second_score = ranked[1]
        margin = best_score - second_score
    else:
        second_name, second_score = None, 0.0
        margin = best_score

    margin_ok = len(ranked) == 1 or margin >= min_margin
    identified = best_name if (best_score >= threshold and margin_ok) else None

    return IdentificationResult(
        speaker=identified,
        best_candidate=best_name,
        best_score=best_score,
        second_candidate=second_name,
        second_score=second_score,
        margin=margin,
        duration_sec=duration_sec,
        scores=ranked,
        is_final=is_final,
    )


def format_result_line(
    result: IdentificationResult,
    threshold: float,
    top_k: int = 3,
) -> str:
    """Format a human-readable identification log line."""
    now_str = datetime.now().strftime("%H:%M:%S")
    stage = "FINAL" if result.is_final else "LIVE "
    top_scores = ", ".join(f"{name}:{score:.3f}" for name, score in result.scores[:top_k])

    if result.matched:
        margin_part = (
            f", margin=+{result.margin:.3f}"
            if result.second_candidate is not None
            else ""
        )
        return (
            f"[{now_str}] [{stage}] Speaker: {result.speaker} "
            f"(score={result.best_score:.3f}{margin_part}, {result.duration_sec:.1f}s) "
            f"| [{top_scores}]"
        )

    reason = (
        f"score={result.best_score:.3f} < {threshold:.2f}"
        if result.best_score < threshold
        else f"margin=+{result.margin:.3f} ambiguous vs {result.second_candidate}"
    )
    best_label = result.best_candidate or "none"
    return (
        f"[{now_str}] [{stage}] Unknown speaker "
        f"(closest={best_label}, {reason}, {result.duration_sec:.1f}s) "
        f"| [{top_scores}]"
    )


def _emit_result(result: IdentificationResult, threshold: float, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict()), flush=True)
    else:
        print(format_result_line(result, threshold), flush=True)


def identify_audio_file(
    audio_path: Path,
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    manager: sherpa_onnx.SpeakerEmbeddingManager,
    vad_model_path: Path,
    threshold: float,
    min_margin: float,
    vad_threshold: float,
    min_speech_seconds: float,
    min_silence_seconds: float,
    as_json: bool = False,
) -> list[IdentificationResult]:
    """Run VAD segmentation and speaker identification on a WAV file."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    samples = load_wav_16k_mono(audio_path)
    duration_sec = samples.size / float(SAMPLE_RATE)
    vad = create_vad(
        vad_model_path=vad_model_path,
        threshold=vad_threshold,
        min_silence_duration=min_silence_seconds,
        min_speech_duration=min(0.3, min_speech_seconds),
        max_speech_duration=MAX_FINAL_SEGMENT_SECONDS,
        buffer_size_in_seconds=max(60.0, duration_sec + 10.0),
    )

    results: list[IdentificationResult] = []
    min_speech_samples = int(min_speech_seconds * SAMPLE_RATE)

    def _drain_vad_queue() -> None:
        while not vad.empty():
            seg = vad.front
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            vad.pop()
            if seg_samples.size < min_speech_samples:
                continue
            res = classify_segment(
                samples=seg_samples,
                extractor=extractor,
                manager=manager,
                threshold=threshold,
                min_margin=min_margin,
                is_final=True,
            )
            if res is not None:
                results.append(res)
                _emit_result(res, threshold, as_json)

    offset = 0
    while offset + VAD_WINDOW_SAMPLES <= samples.size:
        vad.accept_waveform(samples[offset : offset + VAD_WINDOW_SAMPLES])
        offset += VAD_WINDOW_SAMPLES
        _drain_vad_queue()

    if offset < samples.size:
        tail = np.zeros(VAD_WINDOW_SAMPLES, dtype=np.float32)
        tail[: samples.size - offset] = samples[offset:]
        vad.accept_waveform(tail)

    vad.flush()
    _drain_vad_queue()

    # Fallback when file contains valid speech too short/continuous for VAD splits
    if not results and samples.size >= min_speech_samples:
        res = classify_segment(
            samples=samples,
            extractor=extractor,
            manager=manager,
            threshold=threshold,
            min_margin=min_margin,
            is_final=True,
        )
        if res is not None:
            results.append(res)
            _emit_result(res, threshold, as_json)

    return results


def listen_continuously(
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    manager: sherpa_onnx.SpeakerEmbeddingManager,
    vad_model_path: Path,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
    vad_threshold: float = DEFAULT_VAD_THRESHOLD,
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    hop_seconds: float = DEFAULT_HOP_SECONDS,
    min_silence_seconds: float = DEFAULT_MIN_SILENCE_SECONDS,
    device: Optional[int | str] = None,
    once: bool = False,
    disable_live_updates: bool = False,
    as_json: bool = False,
) -> Optional[IdentificationResult]:
    """Listen continuously to the microphone and identify speakers on live/completed speech."""
    vad = create_vad(
        vad_model_path=vad_model_path,
        threshold=vad_threshold,
        min_silence_duration=min_silence_seconds,
        min_speech_duration=min(0.25, min_speech_seconds),
        max_speech_duration=MAX_FINAL_SEGMENT_SECONDS,
        buffer_size_in_seconds=60.0,
    )

    min_speech_samples = int(min_speech_seconds * SAMPLE_RATE)
    window_samples = int(max(min_speech_seconds, window_seconds) * SAMPLE_RATE)
    max_final_samples = int(MAX_FINAL_SEGMENT_SECONDS * SAMPLE_RATE)
    last_live_eval_at = 0.0

    if not as_json:
        print(
            f"Listening continuously for speakers ({', '.join(manager.all_speakers)})... "
            "(Press Ctrl+C to stop)",
            flush=True,
        )

    def _drain_final_segments() -> Optional[IdentificationResult]:
        while not vad.empty():
            seg = vad.front
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            vad.pop()
            if seg_samples.size < min_speech_samples:
                continue
            if seg_samples.size > max_final_samples:
                seg_samples = seg_samples[-max_final_samples:]
            res = classify_segment(
                samples=seg_samples,
                extractor=extractor,
                manager=manager,
                threshold=threshold,
                min_margin=min_margin,
                is_final=True,
            )
            if res is not None:
                _emit_result(res, threshold, as_json)
                if once and res.matched:
                    return res
        return None

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=VAD_WINDOW_SAMPLES,
        channels=CHANNELS,
        dtype="float32",
        device=device,
    ) as stream:
        while True:
            frames, overflowed = stream.read(VAD_WINDOW_SAMPLES)
            if overflowed:
                print("Warning: audio input buffer overflowed.", file=sys.stderr, flush=True)

            chunk = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
            vad.accept_waveform(chunk)

            if not disable_live_updates and vad.is_speech_detected():
                now = time.monotonic()
                if now - last_live_eval_at >= hop_seconds:
                    active_samples = np.asarray(vad.current_segment.samples, dtype=np.float32)
                    if active_samples.size >= min_speech_samples:
                        last_live_eval_at = now
                        eval_slice = (
                            active_samples[-window_samples:]
                            if active_samples.size > window_samples
                            else active_samples
                        )
                        live_res = classify_segment(
                            samples=eval_slice,
                            extractor=extractor,
                            manager=manager,
                            threshold=threshold,
                            min_margin=min_margin,
                            is_final=False,
                        )
                        if live_res is not None:
                            _emit_result(live_res, threshold, as_json)
                            if once and live_res.matched:
                                return live_res

            matched_final = _drain_final_segments()
            if matched_final is not None:
                return matched_final

            if not vad.is_speech_detected():
                last_live_eval_at = 0.0


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    model_choices = ", ".join(SPEAKER_MODELS.keys())
    parser = argparse.ArgumentParser(
        description=(
            "Continuously identify registered speakers from microphone audio (or test a WAV file). "
            f"Built-in embedding models: {model_choices}."
        )
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Speaker embedding model preset or .onnx path (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_SPEAKER_DIR,
        help=f"Directory for speaker ONNX models and data (default: {DEFAULT_SPEAKER_DIR}).",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=DEFAULT_PROFILES_PATH,
        help=f"Path to speaker profiles JSON store (default: {DEFAULT_PROFILES_PATH}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Cosine similarity threshold for a positive match (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=DEFAULT_MIN_MARGIN,
        help=(
            "Minimum score margin above second-best speaker when >=2 speakers exist "
            f"(default: {DEFAULT_MIN_MARGIN})."
        ),
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=DEFAULT_VAD_THRESHOLD,
        help=f"Silero VAD speech probability threshold in (0, 1) (default: {DEFAULT_VAD_THRESHOLD}).",
    )
    parser.add_argument(
        "--min-speech-seconds",
        type=float,
        default=DEFAULT_MIN_SPEECH_SECONDS,
        help=f"Minimum voiced duration before scoring (default: {DEFAULT_MIN_SPEECH_SECONDS}).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help=f"Rolling speech window length for live updates (default: {DEFAULT_WINDOW_SECONDS}).",
    )
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=DEFAULT_HOP_SECONDS,
        help=f"Seconds between live updates while speech continues (default: {DEFAULT_HOP_SECONDS}).",
    )
    parser.add_argument(
        "--min-silence-seconds",
        type=float,
        default=DEFAULT_MIN_SILENCE_SECONDS,
        help=f"Silence duration required to close an utterance (default: {DEFAULT_MIN_SILENCE_SECONDS}).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional sounddevice input device index or name.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Test speaker identification on a WAV file instead of live microphone input.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit as soon as a registered speaker is confidently identified.",
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="Only emit final utterance identifications when speech pauses (skip live interim lines).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit each identification event as a JSON line.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    if not -1.0 <= args.threshold <= 1.0:
        print("Error: --threshold must be in [-1.0, 1.0].", file=sys.stderr)
        return 2
    if args.min_margin < 0.0:
        print("Error: --min-margin must be >= 0.0.", file=sys.stderr)
        return 2
    if not 0.0 < args.vad_threshold < 1.0:
        print("Error: --vad-threshold must be in (0, 1).", file=sys.stderr)
        return 2
    if args.min_speech_seconds <= 0.0 or args.hop_seconds <= 0.0:
        print("Error: --min-speech-seconds and --hop-seconds must be > 0.", file=sys.stderr)
        return 2

    if args.list_devices:
        print_input_devices()
        return 0

    try:
        profiles_data = load_profiles(args.profiles)
        if not profiles_data.get("speakers"):
            print(
                f"No speakers registered in {args.profiles}. "
                "Run './scripts/register_speaker.sh' first.",
                file=sys.stderr,
            )
            return 1

        model_id, model_path = ensure_speaker_model(args.model, args.models_dir)
        vad_path = ensure_vad_model(args.models_dir)
        extractor = create_extractor(model_path)

        manager, sample_counts, skipped = build_speaker_manager(
            profiles_data=profiles_data,
            model_id=model_id,
            extractor=extractor,
            profiles_path=args.profiles,
            vad_model_path=vad_path,
        )
        if skipped:
            print(
                f"Warning: skipped speaker(s) without compatible embeddings/recordings: {', '.join(skipped)}",
                file=sys.stderr,
                flush=True,
            )
        if manager.num_speakers == 0:
            print(
                f"No usable speaker embeddings available for model '{model_id}'. "
                "Re-register speakers or run register_speaker.py --recompute.",
                file=sys.stderr,
            )
            return 1

        if not args.json:
            enrolled_summary = ", ".join(
                f"{name} ({sample_counts[name]})" for name in sorted(sample_counts)
            )
            print("=== Aiona Speaker Identification ===", flush=True)
            print(f"Model:     {model_id} (dim={extractor.dim})", flush=True)
            print(
                f"Settings:  threshold={args.threshold:.2f}, min_margin={args.min_margin:.2f}, "
                f"vad={args.vad_threshold:.2f}",
                flush=True,
            )
            print(f"Speakers:  {enrolled_summary}", flush=True)

        if args.audio_file is not None:
            identify_audio_file(
                audio_path=args.audio_file,
                extractor=extractor,
                manager=manager,
                vad_model_path=vad_path,
                threshold=args.threshold,
                min_margin=args.min_margin,
                vad_threshold=args.vad_threshold,
                min_speech_seconds=args.min_speech_seconds,
                min_silence_seconds=args.min_silence_seconds,
                as_json=args.json,
            )
        else:
            listen_continuously(
                extractor=extractor,
                manager=manager,
                vad_model_path=vad_path,
                threshold=args.threshold,
                min_margin=args.min_margin,
                vad_threshold=args.vad_threshold,
                min_speech_seconds=args.min_speech_seconds,
                window_seconds=args.window_seconds,
                hop_seconds=args.hop_seconds,
                min_silence_seconds=args.min_silence_seconds,
                device=parse_device_arg(args.device),
                once=args.once,
                disable_live_updates=args.no_live,
                as_json=args.json,
            )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if not args.json:
            print("\nStopped.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
