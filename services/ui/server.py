"""HTTP & Server-Sent Events server exposing the Aiona testing UI and control API."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
from typing import Any
from urllib.parse import urlparse

from ui.engine import AionaUiEngine

WEB_ROOT = Path(__file__).resolve().parent / "web"


def create_http_server(
    engine: AionaUiEngine,
    host: str,
    port: int,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given engine instance."""

    class UiRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Suppress noisy default HTTP access logs; debug log tracks domain events.
            return

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object.")
            return parsed

        def _serve_static(self, rel_path: str) -> None:
            clean = "index.html" if rel_path in {"", "/"} else rel_path.lstrip("/")
            candidate = (WEB_ROOT / clean).resolve()
            if not str(candidate).startswith(str(WEB_ROOT.resolve())) or not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            mime, _ = mimetypes.guess_type(str(candidate))
            content = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _serve_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            sub = engine.subscribe()
            try:
                initial = json.dumps(engine.get_state()).encode("utf-8")
                self.wfile.write(b"event: state\ndata: " + initial + b"\n\n")
                self.wfile.flush()

                while True:
                    try:
                        payload = sub.get(timeout=5.0)
                        data = json.dumps(payload).encode("utf-8")
                        self.wfile.write(b"event: state\ndata: " + data + b"\n\n")
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                engine.unsubscribe(sub)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, engine.get_state())
                return
            if parsed.path == "/api/events":
                self._serve_sse()
                return
            if parsed.path == "/api/ollama/refresh":
                self._send_json(HTTPStatus.OK, engine.refresh_ollama_status())
                return
            self._serve_static(parsed.path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json_body()
                if parsed.path == "/api/mode":
                    state = engine.set_mode(str(body.get("mode", "")))
                elif parsed.path == "/api/chat":
                    state = engine.submit_text_prompt(
                        text=str(body.get("text", "")),
                        speaker=body.get("speaker"),
                    )
                elif parsed.path == "/api/chat/clear":
                    state = engine.clear_chat()
                elif parsed.path == "/api/logs/clear":
                    state = engine.clear_logs()
                elif parsed.path == "/api/tts/test":
                    state = engine.test_tts(
                        text=str(body.get("text", "")),
                        voice=body.get("voice"),
                        length_scale=body.get("length_scale"),
                    )
                elif parsed.path == "/api/tts/stop":
                    state = engine.stop_tts()
                elif parsed.path == "/api/tts/settings":
                    state = engine.set_tts_settings(
                        voice=body.get("voice"),
                        length_scale=body.get("length_scale"),
                        play_audio=body.get("play_audio"),
                        pinned=body.get("pinned"),
                        chatterbox_audio_prompt=body.get("chatterbox_audio_prompt"),
                        chatterbox_prompt_lang=body.get("chatterbox_prompt_lang"),
                        chatterbox_exaggeration=body.get("chatterbox_exaggeration"),
                        chatterbox_cfg_weight=body.get("chatterbox_cfg_weight"),
                        chatterbox_temperature=body.get("chatterbox_temperature"),
                    )
                elif parsed.path == "/api/ollama/model":
                    state = engine.set_ollama_model(str(body.get("model", "")))
                elif parsed.path == "/api/ollama/refresh":
                    engine.refresh_ollama_status()
                    state = engine.get_state()
                elif parsed.path == "/api/wakeword/model":
                    state = engine.set_wakeword_model(str(body.get("model", "")))
                elif parsed.path == "/api/register/start":
                    state = engine.start_registration(
                        name=str(body.get("name", "")),
                        num_samples=body.get("samples"),
                        language=body.get("language"),
                        collision_mode=str(body.get("collision_mode", "append")),
                    )
                elif parsed.path == "/api/register/capture":
                    state = engine.trigger_registration_sample()
                elif parsed.path == "/api/register/warning":
                    state = engine.resolve_registration_warning(bool(body.get("keep", False)))
                elif parsed.path == "/api/register/cancel":
                    state = engine.cancel_registration()
                elif parsed.path == "/api/speakers/remove":
                    state = engine.remove_speaker(str(body.get("name", "")))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})
                    return

                self._send_json(HTTPStatus.OK, state)
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), UiRequestHandler)
    server.daemon_threads = True
    return server
