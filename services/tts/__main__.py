"""CLI entry point for `python -m tts`."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    if "--worker" in sys.argv[1:]:
        from tts.worker import main as worker_main

        raise SystemExit(worker_main([arg for arg in sys.argv[1:] if arg != "--worker"]))

    from tts.speak import main

    raise SystemExit(main())
