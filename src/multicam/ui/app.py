"""FastAPI server for the live-only Smart Hallway Focus Mode UI.

Reads strictly from `live_frames` and past `observations` (`timestamp <= frame.timestamp`)
in the WAL SQLite database via `LiveFocusStore`. Never serves saved video files, never
uses future rows, never exports MP4s, and never sends an unblurred frame in focus mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from ..focus_render import (
    SHAPE_SYMBOLS,
    compute_camera_transition,
    draw_trail,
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
    app = FastAPI(title="Smart Hallway — Live Focus Mode", version="0.2.0")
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
    ):
        s: LiveFocusStore = app.state.store
        return s.trail_snapshot(focus_id, active_camera=camera_id)

    @app.get("/api/frame")
    def get_frame(
        camera_id: str = Query(...),
        focus_id: int | None = Query(None),
        blur_method: Literal["blur", "grey", "both"] = Query("blur"),
        show_trail: bool = Query(True),
    ):
        s: LiveFocusStore = app.state.store
        pkt = s.get_live_frame(camera_id)
        # Missing or stale (> stale_seconds) camera -> NO SIGNAL and NO image
        if pkt is None or not pkt.online or pkt.frame is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})

        trail_pts: list[tuple[float, float, float]] = []
        jump_note: str | None = None
        if focus_id is not None:
            if show_trail:
                raw_trail = s.trail_for_camera(focus_id, camera_id, pkt.timestamp)
                trail_pts = [(p["t"], p["x"], p["y"]) for p in raw_trail]
            has_confirmed = any(
                o.global_id is not None
                and int(o.global_id) == int(focus_id)
                and is_confirmed_status(o.status)
                for o in pkt.observations
            )
            if has_confirmed:
                past_obs = s._fetch_observations_up_to(pkt.timestamp, global_id=focus_id)
                trans = compute_camera_transition(past_obs, focus_id, camera_id, pkt.timestamp)
                if trans is not None:
                    jump_note = trans["note"]

        rendered = render_live_focus_frame(
            pkt.frame,
            pkt.observations,
            focus_global_id=focus_id,
            trail_points=trail_pts,
            blur_method=blur_method,
            show_trail=show_trail,
            jump_note=jump_note,
        )

        # In overview mode, also draw past-only trails (<= pkt.timestamp) for IDs seen in this camera
        if focus_id is None and show_trail:
            past_cam = s._fetch_observations_up_to(pkt.timestamp, camera_id=camera_id)
            seen_ids = sorted({o.global_id for o in past_cam if o.global_id is not None})
            for gid in seen_ids:
                pts = [
                    (o.timestamp, (o.bbox[0] + o.bbox[2]) / 2.0, o.bbox[3])
                    for o in past_cam
                    if o.global_id == gid
                ]
                if len(pts) >= 2:
                    draw_trail(rendered, pts, style_for_id(gid))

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
