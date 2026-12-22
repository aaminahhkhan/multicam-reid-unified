"""FastAPI server for the Smart Hallway Focus Mode UI."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..focus_render import (
    SHAPE_SYMBOLS,
    export_focus_video,
    format_global_id,
    plain_status_label,
    render_focus_frame,
    style_for_id,
)
from ..focus_store import DemoFocusStore, FocusDataStore

STATIC_DIR = Path(__file__).parent / "static"


class ExportRequest(BaseModel):
    camera_id: str
    focus_id: int
    blur_method: Literal["blur", "grey", "both"] = "blur"
    show_trail: bool = True
    output_dir: str = "outputs/focus_exports"


def create_app(store: FocusDataStore | None = None) -> FastAPI:
    active_store: FocusDataStore = store if store is not None else DemoFocusStore()
    app = FastAPI(title="Smart Hallway — Focus Mode", version="0.1.0")
    app.state.store = active_store

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    def get_state():
        s: FocusDataStore = app.state.store
        t_min, t_max = s.time_range()
        return {
            "source_name": s.source_name,
            "is_demo": s.is_demo,
            "cameras": s.list_cameras(),
            "time_min": t_min,
            "time_max": t_max,
            "identities": s.list_identities(),
        }

    @app.get("/api/detections")
    def get_detections(
        camera_id: str = Query(...),
        t: float = Query(0.0),
    ):
        s: FocusDataStore = app.state.store
        if camera_id not in s.list_cameras():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        frame = s.frame_at(camera_id, t)
        h, w = frame.shape[:2]
        obs_list = s.observations_at(camera_id, t)
        items = []
        for obs in obs_list:
            x1, y1, x2, y2 = obs.bbox
            style = style_for_id(obs.global_id)
            items.append({
                "local_id": obs.local_id,
                "global_id": obs.global_id,
                "label": format_global_id(obs.global_id),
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
        return {"camera_id": camera_id, "t": t, "width": w, "height": h, "detections": items}

    @app.get("/api/trail")
    def get_trail(
        focus_id: int = Query(...),
        t: float = Query(0.0),
        camera_id: str | None = Query(None),
        window_seconds: float | None = Query(None, ge=1.0, le=3600.0),
    ):
        s: FocusDataStore = app.state.store
        trails = s.trail_for(focus_id, t, window_seconds=window_seconds)
        # Active camera is where this person is currently visible, if any
        visible_in = [cam for cam in s.list_cameras()
                      if any(o.global_id == focus_id for o in s.observations_at(cam, t))]
        current_cam = camera_id or (visible_in[0] if visible_in else None)
        transitions = s.transitions_for(focus_id, current_cam, t)
        style = style_for_id(focus_id)
        return {
            "focus_id": focus_id,
            "label": format_global_id(focus_id),
            "color_name": style.name,
            "hex_color": style.hex_color,
            "shape": style.shape,
            "shape_symbol": SHAPE_SYMBOLS.get(style.shape, "●"),
            "t": t,
            "visible_in": visible_in,
            "trails": trails,
            "came_from": transitions["came_from"],
            "next_camera": transitions["next_camera"],
            "camera_history": transitions.get("camera_history", []),
            "last_seen": transitions.get("last_seen"),
        }

    @app.get("/api/frame")
    def get_frame(
        camera_id: str = Query(...),
        t: float = Query(0.0),
        focus_id: int | None = Query(None),
        blur_method: Literal["blur", "grey", "both"] = Query("blur"),
        show_trail: bool = Query(True),
        window_seconds: float | None = Query(None, ge=1.0, le=3600.0),
    ):
        s: FocusDataStore = app.state.store
        if camera_id not in s.list_cameras():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        raw = s.frame_at(camera_id, t)
        obs_list = s.observations_at(camera_id, t)
        trail_pts: list[tuple[float, float, float]] = []
        jump_note: str | None = None
        if focus_id is not None:
            if show_trail:
                raw_trail = s.trail_for(focus_id, t, window_seconds=window_seconds).get(camera_id, [])
                trail_pts = [(p["t"], p["x"], p["y"]) for p in raw_trail]
            trans = s.transitions_for(focus_id, camera_id, t)
            if trans["came_from"] and any(o.global_id == focus_id for o in obs_list):
                jump_note = trans["came_from"]["note"]
        rendered = render_focus_frame(
            raw,
            obs_list,
            focus_global_id=focus_id,
            trail_points=trail_pts,
            blur_others=True,
            blur_method=blur_method,
            show_trail=show_trail,
            camera_label=None,
            jump_note=jump_note,
        )
        # In overview mode, draw stored trails up to `t` for any ID that has appeared in this camera
        if focus_id is None and show_trail:
            from ..focus_render import draw_trail
            for ident in s.list_identities():
                gid = ident["global_id"]
                if camera_id not in ident["cameras"]:
                    continue
                raw_trail = s.trail_for(gid, t, window_seconds=window_seconds).get(camera_id, [])
                if len(raw_trail) >= 2:
                    pts = [(p["t"], p["x"], p["y"]) for p in raw_trail]
                    draw_trail(rendered, pts, style_for_id(gid))
        ok, buf = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode frame")
        return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/export")
    def export_clip(req: ExportRequest):
        s: FocusDataStore = app.state.store
        if req.camera_id not in s.list_cameras():
            raise HTTPException(status_code=404, detail=f"Unknown camera: {req.camera_id}")
        vp = s.camera_video_path(req.camera_id)
        if vp is None:
            return {
                "exported": False,
                "message": "No source video file is attached to this camera (demo mode uses synthetic frames).",
            }
        out_path = Path(req.output_dir) / f"{req.camera_id}_focus_{format_global_id(req.focus_id)}.mp4"
        saved = export_focus_video(
            vp,
            out_path,
            s.observations_series(req.camera_id),
            req.focus_id,
            camera_id=req.camera_id,
            blur_method=req.blur_method,
            show_trail=req.show_trail,
        )
        return {
            "exported": True,
            "path": str(saved),
            "message": f"Exported blurred focus video to {saved}",
        }

    return app
