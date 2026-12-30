"""CLI entry point for `python -m speaker`."""

from __future__ import annotations

import sys

from speaker.identify_speaker import main as identify_main
from speaker.register_speaker import main as register_main


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "register":
        return register_main(args[1:])
    if args and args[0] == "identify":
        return identify_main(args[1:])
    return identify_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
