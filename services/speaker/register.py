"""Guided CLI & interactive speaker enrollment service for Aiona."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Optional

import numpy as np
import sounddevice as sd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speaker.common import (
    CHANNELS,
    DEFAULT_MODEL_ID,
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECORDINGS_DIR,
    DEFAULT_SPEAKER_DIR,
    DEFAULT_VAD_THRESHOLD,
    SAMPLE_RATE,
    SPEAKER_MODELS,
    VAD_WINDOW_SAMPLES,
    compute_embedding,
    compute_rms_dbfs,
    cosine_similarity,
    create_extractor,
    create_vad,
    ensure_speaker_model,
    ensure_vad_model,
    extract_voiced_audio,
    format_stored_path,
    generate_unique_speaker_id,
    get_speaker_id,
    load_profiles,
    load_wav_16k_mono,
    parse_device_arg,
    print_input_devices,
    recompute_embeddings_from_wavs,
    resolve_stored_path,
    save_profiles,
    save_wav_16k_mono,
    upsert_model_embeddings,
    utc_now_iso,
)

DEFAULT_NUM_SAMPLES = 4
DEFAULT_MIN_SPEECH_SECONDS = 2.5
DEFAULT_MAX_RECORD_SECONDS = 12.0
DEFAULT_TRAILING_SILENCE_SECONDS = 0.75
MIN_ACCEPTABLE_SPEECH_SECONDS = 1.2
MIN_RMS_DBFS = -55.0
SELF_CONSISTENCY_WARN_THRESHOLD = 0.50
CROSS_SPEAKER_WARN_THRESHOLD = 0.65

PROMPTS_EN = [
    "Hello Aiona, today I am calibrating my voice profile for reliable speaker recognition.",
    "The quick brown fox jumps over the lazy dog near the quiet riverbank.",
    "Please set a reminder for tomorrow morning at nine o'clock and check today's weather.",
    "Numbers zero one two three four five six seven eight nine help capture crisp pronunciation.",
    "Speaking in my normal everyday tone makes recognition accurate even with background sound.",
]

PROMPTS_DE = [
    "Hallo Aiona, heute kalibriere ich mein Stimmprofil für eine sichere Sprechererkennung.",
    "Bitte stell einen Timer auf zehn Minuten und sag mir, wie das Wetter morgen wird.",
    "Zwölf große Boxkämpfer jagen Viktor quer über den großen Sylter Deich.",
    "Die Zahlen null eins zwei drei vier fünf sechs sieben acht neun klingen klar und deutlich.",
    "Wenn ich in meiner normalen Alltagssprache spreche, erkennt mich das System besonders gut.",
]

PROMPTS_FR = [
    "Bonjour Aiona, je calibre aujourd'hui mon profil vocal pour une reconnaissance fiable.",
    "Règle un minuteur pour demain matin à neuf heures et vérifie la météo du jour.",
]

PROMPTS_ES = [
    "Hola Aiona, hoy estoy calibrando mi perfil de voz para una identificación precisa.",
    "Por favor pon una alarma para mañana a las nueve y revisa el clima de hoy.",
]

_LANGUAGE_PROMPTS: dict[str, list[str]] = {
    "en": PROMPTS_EN,
    "de": PROMPTS_DE,
    "fr": PROMPTS_FR,
    "es": PROMPTS_ES,
}

_ASK_NAME_PROMPTS: dict[str, str] = {
    "en": "Enter speaker name to register (e.g. Dirk): ",
    "de": "Bitte gib den Sprechernamen für die Registrierung ein (z. B. Dirk): ",
    "fr": "Entrez le nom du locuteur à enregistrer (ex. Dirk) : ",
    "es": "Introduce el nombre del hablante a registrar (ej. Dirk): ",
    "mixed": "Enter speaker name / Sprechername (e.g. Dirk): ",
}


def _select_prompts(language: str, count: int) -> list[str]:
    norm = (language or "mixed").strip().lower()
    if norm in _LANGUAGE_PROMPTS:
        pool = _LANGUAGE_PROMPTS[norm]
    else:
        pool = []
        for idx in range(max(len(PROMPTS_EN), len(PROMPTS_DE))):
            if idx < len(PROMPTS_DE):
                pool.append(PROMPTS_DE[idx])
            if idx < len(PROMPTS_EN):
                pool.append(PROMPTS_EN[idx])
    return [pool[i % len(pool)] for i in range(count)]


def _render_vu_meter(dbfs: float, voiced_sec: float, target_sec: float, speech_active: bool) -> str:
    clamped = max(-60.0, min(0.0, dbfs))
    filled = int(round(((clamped + 60.0) / 60.0) * 16))
    bar = "#" * filled + "." * (16 - filled)
    state = "VOICE" if speech_active else "....."
    return f"\r  [{bar}] {dbfs:5.1f} dBFS | {state} | Speech: {voiced_sec:4.1f}s / {target_sec:.1f}s"


def _record_guided_sample(
    sample_idx: int,
    total_samples: int,
    prompt_text: str,
    vad_model_path: Path,
    vad_threshold: float,
    min_speech_seconds: float,
    max_record_seconds: float,
    device: Optional[int | str],
    no_wait: bool,
) -> Optional[np.ndarray]:
    """Guide the user to speak a single sample and return raw 16 kHz float32 audio."""
    print(f"\n--- Sample {sample_idx}/{total_samples} ---", flush=True)
    print(f'Suggested phrase (or speak freely): "{prompt_text}"', flush=True)

    if not no_wait:
        try:
            answer = input("Press [Enter] when ready to record (or 'q' to cancel): ").strip().lower()
        except EOFError:
            return None
        if answer in {"q", "quit", "exit"}:
            return None

    vad = create_vad(
        vad_model_path=vad_model_path,
        threshold=vad_threshold,
        min_silence_duration=DEFAULT_TRAILING_SILENCE_SECONDS,
        min_speech_duration=0.25,
        max_speech_duration=max_record_seconds,
        buffer_size_in_seconds=max_record_seconds + 10.0,
    )

    raw_chunks: list[np.ndarray] = []
    voiced_samples = 0
    saw_speech_end = False
    is_tty = sys.stdout.isatty()
    start_time = time.monotonic()

    print(
        f"Listening... speak naturally for ~{min_speech_seconds:.1f}s and pause when done.",
        flush=True,
    )

    try:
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
                    print("\nWarning: audio input buffer overflowed.", file=sys.stderr, flush=True)

                chunk = np.ascontiguousarray(frames[:, 0], dtype=np.float32)
                raw_chunks.append(chunk)
                vad.accept_waveform(chunk)

                speech_active = vad.is_speech_detected()
                while not vad.empty():
                    seg = vad.front
                    voiced_samples += len(seg.samples)
                    vad.pop()
                    saw_speech_end = True

                active_len = len(vad.current_segment.samples) if speech_active else 0
                current_voiced_sec = (voiced_samples + active_len) / float(SAMPLE_RATE)
                elapsed = time.monotonic() - start_time

                if is_tty:
                    dbfs = compute_rms_dbfs(chunk)
                    sys.stdout.write(
                        _render_vu_meter(dbfs, current_voiced_sec, min_speech_seconds, speech_active)
                    )
                    sys.stdout.flush()

                if saw_speech_end and not speech_active and current_voiced_sec >= min_speech_seconds:
                    break
                if elapsed >= max_record_seconds:
                    break
    except KeyboardInterrupt:
        if is_tty:
            sys.stdout.write("\n")
        print("Recording stopped early.", flush=True)
    else:
        if is_tty:
            sys.stdout.write("\n")

    if not raw_chunks:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(raw_chunks), dtype=np.float32)


def _list_registered_speakers(profiles_path: Path, model_id: str) -> int:
    data = load_profiles(profiles_path)
    speakers = data.get("speakers", {})
    if not speakers:
        print(f"No speakers registered yet ({profiles_path}).", flush=True)
        return 0

    print(f"Registered speakers in {profiles_path}:", flush=True)
    for name, entry in sorted(speakers.items()):
        speaker_id = get_speaker_id(entry, name)
        samples = entry.get("samples", [])
        total_dur = sum(float(s.get("duration_sec", 0.0)) for s in samples)
        emb_models = list((entry.get("embeddings") or {}).keys())
        model_status = "ready" if model_id in emb_models else "needs recompute"
        models_str = ", ".join(emb_models) if emb_models else "none"
        print(
            f"  - {name} (id={speaker_id}): {len(samples)} sample(s), {total_dur:.1f}s total | "
            f"models=[{models_str}] ({model_id}: {model_status})",
            flush=True,
        )
    return 0


def _remove_speaker(name: str, profiles_path: Path, keep_recordings: bool) -> int:
    data = load_profiles(profiles_path)
    speakers = data.get("speakers", {})
    if name not in speakers:
        print(f"Speaker '{name}' is not registered.", file=sys.stderr)
        return 1

    entry = speakers.pop(name)
    save_profiles(data, profiles_path)

    if not keep_recordings:
        for sample_info in entry.get("samples", []):
            wav_rel = sample_info.get("wav")
            if not wav_rel:
                continue
            wav_path = resolve_stored_path(wav_rel)
            if wav_path.is_file():
                wav_path.unlink()
                parent = wav_path.parent
                if parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()

    print(f"Removed speaker '{name}' from {profiles_path}.", flush=True)
    return 0


def _recompute_all_speakers(
    profiles_path: Path,
    model_spec: str,
    models_dir: Path,
) -> int:
    data = load_profiles(profiles_path)
    speakers = data.get("speakers", {})
    if not speakers:
        print(f"No speakers found in {profiles_path}.", flush=True)
        return 0

    model_id, model_path = ensure_speaker_model(model_spec, models_dir)
    vad_path = ensure_vad_model(models_dir)
    extractor = create_extractor(model_path)

    updated = 0
    for name, entry in speakers.items():
        vectors = recompute_embeddings_from_wavs(
            speaker_name=name,
            speaker_entry=entry,
            model_id=model_id,
            extractor=extractor,
            vad_model_path=vad_path,
        )
        if vectors:
            updated += 1
            print(f"  Recomputed '{name}': {len(vectors)} embedding(s) for {model_id}", flush=True)
        else:
            print(
                f"  Skipped '{name}': no saved WAV recordings available.",
                file=sys.stderr,
                flush=True,
            )

    save_profiles(data, profiles_path)
    print(f"Updated {updated}/{len(speakers)} speaker(s) in {profiles_path}.", flush=True)
    return 0


def _warn_if_close_to_existing_speaker(
    candidate_centroid: np.ndarray,
    current_name: str,
    profiles_data: dict[str, Any],
    model_id: str,
) -> None:
    for other_name, entry in profiles_data.get("speakers", {}).items():
        if other_name == current_name:
            continue
        model_block = (entry.get("embeddings") or {}).get(model_id)
        if not model_block or not model_block.get("centroid"):
            continue
        other_centroid = np.asarray(model_block["centroid"], dtype=np.float32)
        if other_centroid.size != candidate_centroid.size:
            continue
        sim = cosine_similarity(candidate_centroid, other_centroid)
        if sim >= CROSS_SPEAKER_WARN_THRESHOLD:
            print(
                f"Warning: voice profile is very similar to existing speaker '{other_name}' "
                f"(cosine={sim:.3f} >= {CROSS_SPEAKER_WARN_THRESHOLD:.2f}).",
                file=sys.stderr,
                flush=True,
            )


def _save_speaker_enrollment(
    profiles_data: dict[str, Any],
    profiles_path: Path,
    recordings_dir: Path,
    speaker_name: str,
    mode: str,
    model_id: str,
    extractor: Any,
    vad_model_path: Path,
    captured_clips: list[np.ndarray],
    save_audio: bool,
    requested_speaker_id: Optional[str] = None,
    language: str = "mixed",
    emit_json: bool = False,
) -> dict[str, Any]:
    """Persist captured voiced audio clips and computed embeddings into profiles_data."""
    speakers = profiles_data.setdefault("speakers", {})
    now = utc_now_iso()

    if mode == "replace" or speaker_name not in speakers:
        if mode == "replace" and speaker_name in speakers:
            prev_id = get_speaker_id(speakers[speaker_name], speaker_name)
            prev_dir = recordings_dir / prev_id
            if prev_dir.is_dir():
                shutil.rmtree(prev_dir)
            resolved_id = (
                generate_unique_speaker_id(
                    speaker_name,
                    {"speakers": {k: v for k, v in speakers.items() if k != speaker_name}},
                    preferred_id=requested_speaker_id,
                )
                if requested_speaker_id
                else prev_id
            )
        else:
            resolved_id = generate_unique_speaker_id(speaker_name, profiles_data, preferred_id=requested_speaker_id)

        speaker_rec_dir = recordings_dir / resolved_id
        if speaker_rec_dir.is_dir():
            shutil.rmtree(speaker_rec_dir)
        entry: dict[str, Any] = {
            "speaker_id": resolved_id,
            "language": language,
            "created_at": now,
            "updated_at": now,
            "samples": [],
            "embeddings": {},
        }
        start_index = 1
    else:
        entry = speakers[speaker_name]
        resolved_id = entry.setdefault("speaker_id", get_speaker_id(entry, speaker_name))
        entry["language"] = language
        entry["updated_at"] = now
        speaker_rec_dir = recordings_dir / resolved_id
        existing_samples = entry.setdefault("samples", [])
        start_index = len(existing_samples) + 1

    new_vectors: list[np.ndarray] = []
    for offset, voiced_audio in enumerate(captured_clips):
        sample_num = start_index + offset
        duration_sec = round(float(voiced_audio.size) / float(SAMPLE_RATE), 3)
        sample_record: dict[str, Any] = {
            "duration_sec": duration_sec,
            "recorded_at": now,
        }
        if save_audio:
            wav_path = speaker_rec_dir / f"sample_{sample_num:03d}.wav"
            save_wav_16k_mono(wav_path, voiced_audio)
            sample_record["wav"] = format_stored_path(wav_path)

        entry.setdefault("samples", []).append(sample_record)
        new_vectors.append(compute_embedding(extractor, voiced_audio))

    existing_model_block = (entry.get("embeddings") or {}).get(model_id)
    if mode == "append" and existing_model_block and int(existing_model_block.get("dim", 0)) == extractor.dim:
        prior_vectors = [
            np.asarray(v, dtype=np.float32) for v in existing_model_block.get("vectors", [])
        ]
        all_vectors = prior_vectors + new_vectors
    else:
        prior_recomputed = recompute_embeddings_from_wavs(
            speaker_name=speaker_name,
            speaker_entry={**entry, "samples": entry.get("samples", [])[:-len(captured_clips)]},
            model_id=model_id,
            extractor=extractor,
            vad_model_path=vad_model_path,
        ) if mode == "append" else []
        all_vectors = prior_recomputed + new_vectors

    upsert_model_embeddings(entry, model_id, all_vectors)

    centroid = np.asarray(entry["embeddings"][model_id]["centroid"], dtype=np.float32)
    _warn_if_close_to_existing_speaker(centroid, speaker_name, profiles_data, model_id)

    speakers[speaker_name] = entry
    save_profiles(profiles_data, profiles_path)

    consistency_scores = [cosine_similarity(v, centroid) for v in all_vectors]
    avg_consistency = float(np.mean(consistency_scores)) if consistency_scores else 1.0
    result_payload = {
        "status": "registered",
        "speaker_id": resolved_id,
        "name": speaker_name,
        "language": language,
        "model_id": model_id,
        "samples": len(all_vectors),
        "consistency": round(avg_consistency, 4),
        "profiles_path": str(profiles_path),
    }

    if emit_json:
        print(json.dumps(result_payload, ensure_ascii=True), flush=True)
    else:
        print("\n=== Registration Complete ===", flush=True)
        print(f"Speaker:          {speaker_name}", flush=True)
        print(f"Speaker ID:       {resolved_id}", flush=True)
        print(f"Language:         {language}", flush=True)
        print(f"Model:            {model_id} (dim={extractor.dim})", flush=True)
        print(f"Total samples:    {len(all_vectors)}", flush=True)
        print(f"Profile tightness:{avg_consistency: .3f} (mean sample-to-centroid cosine)", flush=True)
        print(f"Profiles file:    {profiles_path}", flush=True)
        if save_audio:
            print(f"Saved recordings: {speaker_rec_dir}", flush=True)
    return result_payload


def _prompt_speaker_name(
    requested_name: Optional[str],
    profiles_data: dict[str, Any],
    replace_flag: bool,
    append_flag: bool,
    language: str = "mixed",
) -> Optional[tuple[str, str]]:
    """Resolve speaker name and collision handling mode ('new', 'append', or 'replace')."""
    speakers = profiles_data.get("speakers", {})
    ask_prompt = _ASK_NAME_PROMPTS.get(language, _ASK_NAME_PROMPTS["en"])

    while True:
        if requested_name is not None:
            name = requested_name.strip()
            requested_name = None
        else:
            try:
                name = input(ask_prompt).strip()
            except EOFError:
                return None

        if not name:
            print("Speaker name cannot be empty.", flush=True)
            continue

        if name not in speakers:
            return name, "new"

        if replace_flag:
            return name, "replace"
        if append_flag:
            return name, "append"

        existing_count = len(speakers[name].get("samples", []))
        print(
            f"Speaker '{name}' already exists with {existing_count} registered sample(s).",
            flush=True,
        )
        try:
            choice = input(
                "Choose [a]ppend new samples, [r]eplace profile, [n]ew name, or [c]ancel [a]: "
            ).strip().lower()
        except EOFError:
            return None

        if choice in {"", "a", "append"}:
            return name, "append"
        if choice in {"r", "replace"}:
            return name, "replace"
        if choice in {"n", "new"}:
            continue
        return None


def _enroll_from_files(
    files: list[Path],
    vad_model_path: Path,
    vad_threshold: float,
    extractor: Any,
) -> list[np.ndarray]:
    """Load, VAD-trim, and validate enrollment WAV files."""
    clips: list[np.ndarray] = []
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        raw = load_wav_16k_mono(path)
        voiced = extract_voiced_audio(raw, vad_model_path, vad_threshold=vad_threshold)
        candidate = voiced if voiced.size >= int(0.8 * SAMPLE_RATE) else raw
        duration = candidate.size / float(SAMPLE_RATE)
        if duration < 0.8:
            raise ValueError(f"Audio file '{path}' contains too little speech ({duration:.2f}s).")
        compute_embedding(extractor, candidate)  # Validate extractor readiness
        clips.append(candidate)
        print(f"Accepted file '{path.name}' ({duration:.2f}s audio).", flush=True)
    return clips


def _enroll_interactively(
    num_samples: int,
    language: str,
    min_speech_seconds: float,
    max_record_seconds: float,
    vad_model_path: Path,
    vad_threshold: float,
    extractor: Any,
    device: Optional[int | str],
    no_wait: bool,
) -> Optional[list[np.ndarray]]:
    """Run the guided interactive multi-sample microphone enrollment loop."""
    prompts = _select_prompts(language, num_samples)
    accepted_clips: list[np.ndarray] = []
    accepted_embeddings: list[np.ndarray] = []

    print(
        f"\nWe will capture {num_samples} short voice sample(s) (~{min_speech_seconds:.1f}s+ speech each).",
        flush=True,
    )
    print(
        "Tip: Speak clearly at normal volume from your usual microphone distance.",
        flush=True,
    )

    idx = 0
    while idx < num_samples:
        raw_audio = _record_guided_sample(
            sample_idx=idx + 1,
            total_samples=num_samples,
            prompt_text=prompts[idx],
            vad_model_path=vad_model_path,
            vad_threshold=vad_threshold,
            min_speech_seconds=min_speech_seconds,
            max_record_seconds=max_record_seconds,
            device=device,
            no_wait=no_wait,
        )
        if raw_audio is None:
            print("Registration cancelled.", flush=True)
            return None

        voiced = extract_voiced_audio(raw_audio, vad_model_path, vad_threshold=vad_threshold)
        voiced_sec = voiced.size / float(SAMPLE_RATE)
        rms_dbfs = compute_rms_dbfs(voiced if voiced.size else raw_audio)
        peak = float(np.max(np.abs(raw_audio))) if raw_audio.size else 0.0

        if voiced_sec < MIN_ACCEPTABLE_SPEECH_SECONDS:
            print(
                f"Rejected: only {voiced_sec:.1f}s of clear speech detected "
                f"(need >= {MIN_ACCEPTABLE_SPEECH_SECONDS:.1f}s). Please speak a bit longer.",
                flush=True,
            )
            continue

        if rms_dbfs <= MIN_RMS_DBFS:
            print(
                f"Rejected: microphone signal too quiet ({rms_dbfs:.1f} dBFS <= {MIN_RMS_DBFS:.1f} dBFS).",
                flush=True,
            )
            continue

        if peak >= 0.99:
            print("Note: signal clipped slightly; try moving slightly back from the mic.", flush=True)

        emb = compute_embedding(extractor, voiced)
        if accepted_embeddings:
            similarities = [cosine_similarity(emb, prev) for prev in accepted_embeddings]
            mean_sim = float(np.mean(similarities))
            if mean_sim < SELF_CONSISTENCY_WARN_THRESHOLD:
                print(
                    f"Warning: this sample sounds quite different from your previous sample(s) "
                    f"(mean cosine={mean_sim:.3f} < {SELF_CONSISTENCY_WARN_THRESHOLD:.2f}).",
                    flush=True,
                )
                try:
                    choice = input("Keep this sample or re-record? [k/R]: ").strip().lower()
                except EOFError:
                    choice = "r"
                if choice not in {"k", "keep"}:
                    continue
            consistency_msg = f", self-consistency={mean_sim:.3f}"
        else:
            consistency_msg = ""

        print(
            f"Captured sample {idx + 1}/{num_samples} "
            f"({voiced_sec:.1f}s speech, {rms_dbfs:.1f} dBFS{consistency_msg}).",
            flush=True,
        )
        accepted_clips.append(voiced)
        accepted_embeddings.append(emb)
        idx += 1

    return accepted_clips


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    model_choices = ", ".join(SPEAKER_MODELS.keys())
    parser = argparse.ArgumentParser(
        description=(
            "Guided speaker registration for Aiona speaker identification. "
            f"Built-in embedding models: {model_choices}."
        )
    )
    parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Speaker name to register (prompted interactively if omitted).",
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
        "--recordings-dir",
        type=Path,
        default=DEFAULT_RECORDINGS_DIR,
        help=f"Directory to store enrollment WAV clips (default: {DEFAULT_RECORDINGS_DIR}).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help=f"Number of guided voice samples to capture (default: {DEFAULT_NUM_SAMPLES}).",
    )
    parser.add_argument(
        "--min-speech-seconds",
        type=float,
        default=DEFAULT_MIN_SPEECH_SECONDS,
        help=f"Target voiced speech seconds per sample (default: {DEFAULT_MIN_SPEECH_SECONDS}).",
    )
    parser.add_argument(
        "--max-record-seconds",
        type=float,
        default=DEFAULT_MAX_RECORD_SECONDS,
        help=f"Maximum recording timeout per sample (default: {DEFAULT_MAX_RECORD_SECONDS}).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=DEFAULT_VAD_THRESHOLD,
        help=f"Silero VAD probability threshold in (0, 1) (default: {DEFAULT_VAD_THRESHOLD}).",
    )
    parser.add_argument(
        "--language",
        choices=("mixed", "de", "en", "fr", "es"),
        default="mixed",
        help="Prompt language for guided speech samples and prompts (default: mixed).",
    )
    parser.add_argument(
        "--speaker-id",
        default=None,
        help="Explicit unique speaker_id (auto-generated if omitted).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit final registration summary as JSON for programmatic callers.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional sounddevice input device index or name.",
    )
    parser.add_argument(
        "--from-files",
        nargs="+",
        type=Path,
        default=None,
        help="Register speaker non-interactively from one or more existing WAV files.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="If speaker already exists, append new samples instead of prompting.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="If speaker already exists, replace their profile instead of prompting.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Start recording each sample immediately without waiting for Enter.",
    )
    parser.add_argument(
        "--no-save-audio",
        action="store_true",
        help="Store embeddings only in profiles.json without keeping WAV recordings.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List currently registered speakers and exit.",
    )
    parser.add_argument(
        "--remove",
        metavar="NAME",
        default=None,
        help="Remove a registered speaker and exit.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute embeddings from saved WAV recordings for --model and exit.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    if args.append and args.replace:
        print("Error: --append and --replace cannot be used together.", file=sys.stderr)
        return 2
    if args.samples < 1:
        print("Error: --samples must be >= 1.", file=sys.stderr)
        return 2
    if not 0.0 < args.vad_threshold < 1.0:
        print("Error: --vad-threshold must be in (0, 1).", file=sys.stderr)
        return 2

    if args.list_devices:
        print_input_devices()
        return 0

    try:
        if args.list:
            return _list_registered_speakers(args.profiles, args.model)
        if args.remove is not None:
            return _remove_speaker(args.remove, args.profiles, keep_recordings=args.no_save_audio)
        if args.recompute:
            return _recompute_all_speakers(args.profiles, args.model, args.models_dir)

        model_id, model_path = ensure_speaker_model(args.model, args.models_dir)
        vad_path = ensure_vad_model(args.models_dir)
        extractor = create_extractor(model_path)
        profiles_data = load_profiles(args.profiles)

        print("=== Aiona Speaker Registration ===", flush=True)
        print(f"Embedding model:  {model_id} (dim={extractor.dim})", flush=True)
        existing_names = sorted(profiles_data.get("speakers", {}).keys())
        print(
            f"Registered now:   {', '.join(existing_names) if existing_names else '(none)'}",
            flush=True,
        )

        resolved = _prompt_speaker_name(
            args.name,
            profiles_data,
            args.replace,
            args.append,
            language=args.language,
        )
        if resolved is None:
            print("Registration cancelled.", flush=True)
            return 0
        speaker_name, mode = resolved

        if args.from_files:
            captured_clips = _enroll_from_files(
                files=args.from_files,
                vad_model_path=vad_path,
                vad_threshold=args.vad_threshold,
                extractor=extractor,
            )
        else:
            device = parse_device_arg(args.device)
            captured_clips = _enroll_interactively(
                num_samples=args.samples,
                language=args.language,
                min_speech_seconds=args.min_speech_seconds,
                max_record_seconds=args.max_record_seconds,
                vad_model_path=vad_path,
                vad_threshold=args.vad_threshold,
                extractor=extractor,
                device=device,
                no_wait=args.no_wait,
            )
            if not captured_clips:
                return 0

        _save_speaker_enrollment(
            profiles_data=profiles_data,
            profiles_path=args.profiles,
            recordings_dir=args.recordings_dir,
            speaker_name=speaker_name,
            mode=mode,
            model_id=model_id,
            extractor=extractor,
            vad_model_path=vad_path,
            captured_clips=captured_clips,
            save_audio=not args.no_save_audio,
            requested_speaker_id=args.speaker_id,
            language=args.language,
            emit_json=args.json,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
