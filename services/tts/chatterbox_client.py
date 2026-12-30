"""Subprocess bridge to run Chatterbox Multilingual V3 inside its isolated venv."""

from __future__ import annotations

import atexit
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any, Optional
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHATTERBOX_VENV = REPO_ROOT / ".venv_chatterbox"
DEFAULT_CHATTERBOX_CACHE = REPO_ROOT / "models" / "chatterbox"
WORKER_SCRIPT = Path(__file__).resolve().parent / "chatterbox_worker.py"

CHATTERBOX_SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}


def resolve_chatterbox_python(venv_dir: Path = DEFAULT_CHATTERBOX_VENV) -> Optional[Path]:
    """Return Python executable containing ChatterboxMultilingualTTS, or None if not installed."""
    candidate = venv_dir / "bin" / "python"
    if candidate.is_file():
        return candidate
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: F401

        return Path(sys.executable)
    except Exception:
        return None


def is_chatterbox_installed(venv_dir: Path = DEFAULT_CHATTERBOX_VENV) -> bool:
    """Return True if the isolated Chatterbox environment or package is present."""
    return resolve_chatterbox_python(venv_dir) is not None


def is_chatterbox_v3_cached(cache_dir: Path = DEFAULT_CHATTERBOX_CACHE) -> bool:
    """Return True if the v3 safetensors checkpoint is already cached locally."""
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.rglob("t3_mtl23ls_v3.safetensors"))


def parse_chatterbox_voice_spec(voice_spec: str) -> Optional[tuple[str, str]]:
    """Parse 'chatterbox-v3:de' or 'chatterbox:en' -> ('v3', lang_id), else None."""
    spec = voice_spec.strip()
    lower = spec.lower()
    if not lower.startswith("chatterbox"):
        return None

    t3_model = "v3"
    lang = "en"
    if ":" in lower:
        head, tail = lower.split(":", 1)
        if tail.strip():
            lang = tail.strip()
    else:
        head = lower

    if "v2" in head:
        t3_model = "v2"
    elif "v3" in head:
        t3_model = "v3"

    if lang not in CHATTERBOX_SUPPORTED_LANGUAGES:
        supported = ", ".join(sorted(CHATTERBOX_SUPPORTED_LANGUAGES.keys()))
        raise ValueError(
            f"Unsupported Chatterbox language '{lang}' in '{voice_spec}'. Supported: [{supported}]."
        )
    return t3_model, lang


class ChatterboxWorkerClient:
    """Manages a warm persistent Chatterbox worker subprocess for low-latency synthesis."""

    def __init__(
        self,
        venv_dir: Path = DEFAULT_CHATTERBOX_VENV,
        cache_dir: Path = DEFAULT_CHATTERBOX_CACHE,
        device: str = "auto",
        t3_model: str = "v3",
    ) -> None:
        self.venv_dir = venv_dir
        self.cache_dir = cache_dir
        self.device = device
        self.t3_model = t3_model
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        atexit.register(self.close)

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        python_exe = resolve_chatterbox_python(self.venv_dir)
        if python_exe is None:
            raise RuntimeError(
                "Chatterbox Multilingual V3 is not installed. "
                "Run './scripts/install_chatterbox.sh' first."
            )

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(python_exe),
            str(WORKER_SCRIPT),
            "--device",
            self.device,
            "--cache-dir",
            str(self.cache_dir),
            "--t3-model",
            self.t3_model,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        return self._proc

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_process()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                raw_reply = proc.stdout.readline()
            except BrokenPipeError as exc:
                self._terminate_locked()
                raise RuntimeError(f"Chatterbox worker pipe closed: {exc}") from exc

            if not raw_reply:
                rc = proc.poll()
                self._terminate_locked()
                raise RuntimeError(f"Chatterbox worker exited unexpectedly (code={rc}).")

            data = json.loads(raw_reply)
            if not data.get("ok"):
                raise RuntimeError(str(data.get("error") or "Chatterbox worker failed."))
            return data

    def synthesize(
        self,
        text: str,
        language_id: str = "en",
        audio_prompt_path: Optional[Path | str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
    ) -> tuple[np.ndarray, int]:
        """Synthesize text via Chatterbox Multilingual V3 and return (float32 mono audio, sample_rate)."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)

        try:
            self._request(
                {
                    "cmd": "synthesize",
                    "text": text,
                    "language_id": language_id,
                    "output_wav": str(wav_path),
                    "audio_prompt_path": str(audio_prompt_path) if audio_prompt_path else None,
                    "exaggeration": exaggeration,
                    "cfg_weight": cfg_weight,
                    "temperature": temperature,
                }
            )
            with wave.open(str(wav_path), "rb") as handle:
                sample_rate = handle.getframerate()
                pcm = np.frombuffer(
                    handle.readframes(handle.getnframes()), dtype=np.int16
                )
                audio = (pcm.astype(np.float32) / 32768.0).reshape(-1)
            return np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate)
        finally:
            if wav_path.exists():
                wav_path.unlink()

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def close(self) -> None:
        """Stop the background Chatterbox worker subprocess cleanly."""
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
            self._terminate_locked()
