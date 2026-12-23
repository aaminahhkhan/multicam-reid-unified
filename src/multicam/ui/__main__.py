"""CLI launcher for the Smart Hallway Focus Mode UI.

Examples:
    python -m multicam.ui --demo
    python -m multicam.ui --db outputs/events.db --videos four_camera_test/videos
"""
from __future__ import annotations

import argparse
import socket

import uvicorn

from ..focus_store import DemoFocusStore, SqliteFocusStore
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
    parser = argparse.ArgumentParser(description="Smart Hallway Focus Mode Web UI")
    parser.add_argument("--db", default=None, help="Path to EventLog SQLite database")
    parser.add_argument("--videos", default=None, help="Optional folder containing camera videos")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic 4-camera hallway demo data")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    args = parser.parse_args()

    if args.db and not args.demo:
        store = SqliteFocusStore(args.db, videos_dir=args.videos)
    else:
        store = DemoFocusStore()

    port = _find_free_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is unavailable on this machine; using port {port} instead.")

    app = create_app(store)
    print(f"Smart Hallway Focus Mode UI running at http://{args.host}:{port} ({store.source_name})")
    uvicorn.run(app, host=args.host, port=port, log_level="info")


if __name__ == "__main__":
    main()
