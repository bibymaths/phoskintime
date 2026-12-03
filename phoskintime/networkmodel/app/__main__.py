"""``python -m phoskintime.networkmodel.app`` (and ``phoskintime app``): start the guided app and open it in the browser."""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    """Start the app for a workspace; stop with Ctrl+C.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    from phoskintime.networkmodel.app.backend import DEFAULT_MAX_UPLOAD_BYTES
    from phoskintime.networkmodel.app.server import serve

    p = argparse.ArgumentParser(prog="python -m phoskintime.networkmodel.app",
                                description="PhosKinTime's guided app in the browser (local only, 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; 0: a free port)")
    p.add_argument("--workspace", type=Path, default=Path.cwd(),
                   help="folder for the app's projects and runs; nothing is written outside it (default: here)")
    p.add_argument("--max-upload-mb", type=float, default=DEFAULT_MAX_UPLOAD_BYTES / 2**20,
                   help="largest accepted upload in MB (default 200)")
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    args = p.parse_args(argv)
    return serve(port=args.port, open_browser=not args.no_browser, workspace=args.workspace,
                 max_upload_bytes=int(args.max_upload_mb * 2**20))


if __name__ == "__main__":
    raise SystemExit(main())
