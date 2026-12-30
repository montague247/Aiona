"""Persistent JSON-line worker process for Chatterbox Multilingual V3 TTS.

Intended to run inside the isolated `.venv_chatterbox` environment (which pins
`torch==2.6.0` and `chatterbox-tts` from `resemble-ai/chatterbox` master) so it
never conflicts with the main `.venv` PyTorch/ONNX stack.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional
import wave

import numpy as np


def _resolve_device(requested: str) -> str:
    import torch

    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size > 0:
        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16.tobytes())
    return float(audio.size) / float(sample_rate) if sample_rate > 0 else 0.0


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Chatterbox Multilingual V3 worker")
    parser.add_argument("--device", default="auto", help="Execution device: auto, mps, cuda, cpu")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face cache directory")
    parser.add_argument("--t3-model", default="v3", help="Multilingual T3 checkpoint (default: v3)")
    args = parser.parse_args(argv)

    if args.cache_dir:
        cache_path = str(Path(args.cache_dir).expanduser().resolve())
        os.environ.setdefault("HF_HUB_CACHE", cache_path)
        os.environ.setdefault("HF_HOME", cache_path)

    model = None
    active_device: Optional[str] = None

    def _ensure_model():
        nonlocal model, active_device
        if model is not None:
            return model
        # Redirect model-load prints to stderr so stdout carries strictly JSON lines.
        with contextlib.redirect_stdout(sys.stderr):
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            active_device = _resolve_device(args.device)
            try:
                model = ChatterboxMultilingualTTS.from_pretrained(
                    device=active_device,
                    t3_model=args.t3_model,
                )
            except Exception as exc:
                if active_device != "cpu" and args.device == "auto":
                    print(
                        f"Chatterbox load on '{active_device}' failed ({exc}); falling back to 'cpu'.",
                        file=sys.stderr,
                        flush=True,
                    )
                    active_device = "cpu"
                    model = ChatterboxMultilingualTTS.from_pretrained(
                        device="cpu",
                        t3_model=args.t3_model,
                    )
                else:
                    raise
        return model

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = str(req.get("cmd", "")).strip().lower()

            if cmd == "ping":
                _emit({"ok": True, "device": active_device or _resolve_device(args.device), "loaded": model is not None})
            elif cmd == "preload":
                _ensure_model()
                _emit({"ok": True, "device": active_device, "t3_model": args.t3_model})
            elif cmd == "languages":
                with contextlib.redirect_stdout(sys.stderr):
                    from chatterbox.mtl_tts import SUPPORTED_LANGUAGES
                _emit({"ok": True, "languages": dict(SUPPORTED_LANGUAGES)})
            elif cmd == "synthesize":
                text = str(req.get("text", "")).strip()
                if not text:
                    raise ValueError("Cannot synthesize empty text.")
                out_path = Path(str(req["output_wav"]))
                lang_id = str(req.get("language_id") or "en").strip().lower()
                prompt_wav = req.get("audio_prompt_path")
                if prompt_wav:
                    prompt_path = str(Path(str(prompt_wav)).expanduser().resolve())
                    if not Path(prompt_path).is_file():
                        raise FileNotFoundError(f"Reference audio prompt not found: {prompt_path}")
                else:
                    prompt_path = None

                exaggeration = float(req.get("exaggeration", 0.5))
                cfg_weight = float(req.get("cfg_weight", 0.5))
                temperature = float(req.get("temperature", 0.8))

                tts_model = _ensure_model()
                with contextlib.redirect_stdout(sys.stderr):
                    wav_tensor = tts_model.generate(
                        text=text,
                        language_id=lang_id,
                        audio_prompt_path=prompt_path,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        temperature=temperature,
                    )
                audio_np = wav_tensor.squeeze(0).detach().cpu().float().numpy()
                sample_rate = int(tts_model.sr)
                duration_sec = _write_wav_pcm16(out_path, audio_np, sample_rate)
                _emit(
                    {
                        "ok": True,
                        "sample_rate": sample_rate,
                        "duration_sec": round(duration_sec, 3),
                        "device": active_device,
                        "language_id": lang_id,
                    }
                )
            elif cmd == "quit":
                _emit({"ok": True})
                break
            else:
                _emit({"ok": False, "error": f"Unknown command '{cmd}'."})
        except Exception as exc:
            _emit({"ok": False, "error": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
