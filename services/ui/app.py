"""CLI launcher for the Aiona testing UI service."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import webbrowser
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.config import DEFAULT_UI_CONFIG_PATH, load_ui_config, normalize_ui_type
from ui.engine import AionaUiEngine
from ui.server import create_http_server


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the Aiona Voice & Speaker Testing UI."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_UI_CONFIG_PATH,
        help=f"Path to UI configuration JSON (default: {DEFAULT_UI_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--ui",
        choices=("web", "pyside6", "desktop"),
        default=None,
        help="UI frontend to launch ('web' or 'pyside6'/'desktop'; defaults to config/ui.json).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Override bind host from config/ui.json.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override bind port from config/ui.json (use 0 for ephemeral port).",
    )
    parser.add_argument(
        "--wakeword",
        default=None,
        help="Override wakeword model name or .onnx path.",
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help="Override local Ollama model name.",
    )
    parser.add_argument(
        "--tts-voice",
        default=None,
        help="Override default Piper TTS voice preset or path.",
    )
    parser.add_argument(
        "--active",
        action="store_true",
        help="Start directly in active mode instead of standby.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the UI URL in a web browser.",
    )
    parser.add_argument(
        "--no-mic",
        action="store_true",
        help="Disable microphone capture (useful for text/TTS/Ollama/CI testing).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    config = load_ui_config(args.config)

    if args.ui is not None:
        config = replace(config, ui=replace(config.ui, type=normalize_ui_type(args.ui)))
    if args.host is not None:
        config = replace(config, server=replace(config.server, host=args.host))
    if args.port is not None:
        config = replace(config, server=replace(config.server, port=args.port))
    if args.no_browser:
        config = replace(config, server=replace(config.server, open_browser=False))
    if args.wakeword is not None:
        config = replace(config, wakeword=replace(config.wakeword, model=args.wakeword))
    if args.ollama_model is not None:
        config = replace(config, ollama=replace(config.ollama, model=args.ollama_model))
    if args.tts_voice is not None:
        config = replace(config, tts=replace(config.tts, voice=args.tts_voice))
    if args.active:
        config = replace(config, session=replace(config.session, start_in_standby=False))

    engine = AionaUiEngine(config=config, enable_mic=not args.no_mic)
    if config.ui.type == "pyside6":
        from ui.desktop import run_pyside6_ui

        return run_pyside6_ui(engine)

    server = create_http_server(engine, host=config.server.host, port=config.server.port)
    actual_port = server.server_address[1]
    url = f"http://{config.server.host}:{actual_port}"

    engine.start()
    print(f"Aiona Testing UI running at {url} (Press Ctrl+C to stop)", flush=True)
    if config.server.open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Aiona Testing UI...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        engine.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
