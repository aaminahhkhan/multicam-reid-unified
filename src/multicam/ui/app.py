"""FastAPI server for the live-only Smart Hallway Focus Mode UI.

Reads strictly from `live_frames`, incremental `observations`, and `id_corrections`
(`timestamp <= frame.timestamp`) in the WAL SQLite DB via `LiveFocusStore`.
Never serves saved videos, never uses future rows, and never sends an unblurred
frame in focus mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from ..focus_render import (
    DEFAULT_RECENT_TRAIL_SECONDS,
    SHAPE_SYMBOLS,
    format_global_id,
    is_confirmed_status,
    plain_status_label,
    render_live_focus_frame,
    style_for_id,
)
from ..focus_store import LiveFocusStore

STATIC_DIR = Path(__file__).parent / "static"


def create_app(store: LiveFocusStore | None = None) -> FastAPI:
    active_store: LiveFocusStore = store if store is not None else LiveFocusStore("outputs/live.db")
    app = FastAPI(title="Smart Hallway — Live Focus Mode", version="0.3.0")
    app.state.store = active_store

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    def get_state():
        s: LiveFocusStore = app.state.store
        return s.snapshot_state()

    @app.get("/api/detections")
    def get_detections(camera_id: str = Query(...)):
        s: LiveFocusStore = app.state.store
        pkt = s.get_live_frame(camera_id)
        if pkt is None or not pkt.online or pkt.frame is None:
            return {
                "camera_id": camera_id,
                "online": False,
                "timestamp": pkt.timestamp if pkt is not None else None,
                "age_seconds": pkt.age_seconds if pkt is not None else None,
                "width": 0,
                "height": 0,
                "detections": [],
            }
        h, w = pkt.frame.shape[:2]
        items = []
        for obs in pkt.observations:
            x1, y1, x2, y2 = obs.bbox
            style = style_for_id(obs.global_id)
            items.append({
                "local_id": obs.local_id,
                "global_id": obs.global_id,
                "label": format_global_id(obs.global_id),
                "status": obs.status,
                "confirmed": is_confirmed_status(obs.status),
                "color_name": style.name,
                "hex_color": style.hex_color,
                "shape": style.shape,
                "shape_symbol": SHAPE_SYMBOLS.get(style.shape, "●"),
                "status_label": plain_status_label(obs.status, obs.confidence),
                "confidence": round(float(obs.confidence), 3),
                "bbox_norm": [
                    round(max(0.0, min(1.0, x1 / max(1, w))), 4),
                    round(max(0.0, min(1.0, y1 / max(1, h))), 4),
                    round(max(0.0, min(1.0, x2 / max(1, w))), 4),
                    round(max(0.0, min(1.0, y2 / max(1, h))), 4),
                ],
            })
        return {
            "camera_id": camera_id,
            "online": True,
            "timestamp": pkt.timestamp,
            "age_seconds": pkt.age_seconds,
            "width": w,
            "height": h,
            "detections": items,
        }

    @app.get("/api/trail")
    def get_trail(
        focus_id: int = Query(...),
        camera_id: str | None = Query(None),
        full_trail: bool = Query(False),
    ):
        s: LiveFocusStore = app.state.store
        return s.trail_snapshot(focus_id, active_camera=camera_id, full_trail=full_trail)

    @app.get("/api/frame")
    def get_frame(
        camera_id: str = Query(...),
        focus_id: int | None = Query(None),
        blur_method: Literal["blur", "grey", "both"] = Query("blur"),
        show_trail: bool = Query(True),
        full_trail: bool = Query(False),
    ):
        s: LiveFocusStore = app.state.store
        pkt = s.get_live_frame(camera_id)
        if pkt is None or not pkt.online or pkt.frame is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})

        resolved_focus: int | None = None
        trail_pts: list[tuple[float, float, float]] = []
        if focus_id is not None:
            resolved_focus = s._resolve_canonical_id(focus_id, pkt.timestamp)
            if show_trail:
                window = None if full_trail else DEFAULT_RECENT_TRAIL_SECONDS
                raw_trail = s.trail_for_camera(
                    resolved_focus, camera_id, pkt.timestamp, window_seconds=window
                )
                trail_pts = [(p["t"], p["x"], p["y"]) for p in raw_trail]

        rendered = render_live_focus_frame(
            pkt.frame,
            pkt.observations,
            focus_global_id=resolved_focus,
            trail_points=trail_pts,
            blur_method=blur_method,
            boxes_valid=pkt.boxes_valid,
            show_trail=show_trail,
        )

        ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return Response(status_code=500, headers={"Cache-Control": "no-store"})
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Timestamp": f"{pkt.timestamp:.3f}",
            },
        )

    return app
