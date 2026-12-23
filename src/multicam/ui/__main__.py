"""CLI launcher for the live-only Smart Hallway Focus Mode UI.

Examples:
    python -m multicam.ui --db outputs/live.db
    python -m multicam.ui --db outputs/live.db --port 8765 --stale-seconds 2.0
"""
from __future__ import annotations

import argparse
import socket

import uvicorn

from ..focus_store import DEFAULT_STALE_SECONDS, LiveFocusStore
from .app import create_app


def _find_free_port(host: str, preferred: int) -> int:
    for port in (preferred, *range(8765, 8800)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Hallway Live Focus Mode Web UI")
    parser.add_argument("--db", default="outputs/live.db", help="Path to live WAL SQLite database")
    parser.add_argument(
        "--stale-seconds",
        type=float,
        default=DEFAULT_STALE_SECONDS,
        help="Show NO SIGNAL if a camera frame is older than this many seconds (default: 2.0)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    args = parser.parse_args()

    store = LiveFocusStore(args.db, stale_seconds=args.stale_seconds)
    port = _find_free_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is unavailable on this machine; using port {port} instead.")

    app = create_app(store)
    print(f"Smart Hallway LIVE Focus Mode UI running at http://{args.host}:{port} ({store.source_name})")
    uvicorn.run(app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
