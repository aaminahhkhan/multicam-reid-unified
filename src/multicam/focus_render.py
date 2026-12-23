"""Focus-mode rendering, privacy blurring, and accessible cross-camera trail drawing.

Implements F1 (Focus mode: blur everyone except the selected person) and
F2 (Cross-camera trail with colour + shape + text label, never colour alone).
Uses the colour-blind-safe Okabe-Ito palette so trails and IDs remain distinct
for operators with colour-vision deficiencies.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# Okabe-Ito colour-blind-safe palette (BGR for OpenCV, hex for the web UI).
@dataclass(frozen=True)
class IdentityStyle:
    name: str
    hex_color: str
    bgr: tuple[int, int, int]
    shape: str  # circle | square | triangle | diamond | cross | hexagon | star | plus


IDENTITY_STYLES: tuple[IdentityStyle, ...] = (
    IdentityStyle("Orange", "#E69F00", (0, 159, 230), "circle"),
    IdentityStyle("Sky Blue", "#56B4E9", (233, 180, 86), "square"),
    IdentityStyle("Bluish Green", "#009E73", (115, 158, 0), "triangle"),
    IdentityStyle("Yellow", "#F0E442", (66, 228, 240), "diamond"),
    IdentityStyle("Blue", "#0072B2", (178, 114, 0), "cross"),
    IdentityStyle("Vermillion", "#D55E00", (0, 94, 213), "hexagon"),
    IdentityStyle("Reddish Purple", "#CC79A7", (167, 121, 204), "star"),
    IdentityStyle("White", "#FFFFFF", (255, 255, 255), "plus"),
)

SHAPE_SYMBOLS: dict[str, str] = {
    "circle": "●",
    "square": "■",
    "triangle": "▲",
    "diamond": "◆",
    "cross": "✖",
    "hexagon": "⬢",
    "star": "★",
    "plus": "✚",
}


def style_for_id(global_id: int | None) -> IdentityStyle:
    """Deterministic accessible style (colour + shape) for a global ID."""
    if global_id is None:
        return IdentityStyle("Grey", "#BDBDBD", (189, 189, 189), "circle")
    return IDENTITY_STYLES[abs(int(global_id)) % len(IDENTITY_STYLES)]


def format_global_id(global_id: int | None) -> str:
    if global_id is None:
        return "Unsure"
    return f"G{int(global_id):04d}"


def plain_status_label(status: str, confidence: float | None = None) -> str:
    """Plain-language status label for the operator UI."""
    lower = (status or "").strip().lower()
    if lower in {"confirmed", "matched", "assigned", "overlap_linked"}:
        return "Likely same person"
    if lower in {"tentative", "pending", "uncertain", "conflict", "unassigned"}:
        return "Unsure: please check"
    if confidence is not None:
        return "Likely same person" if confidence >= 0.75 else "Unsure: please check"
    return "Unsure: please check"


def _clip_bbox(bbox: Sequence[float], width: int, height: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = (int(round(v)) for v in bbox[:4])
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def foot_point(bbox: Sequence[float]) -> tuple[float, float]:
    """Bottom-centre foot point of a person bounding box."""
    x1, _, x2, y2 = (float(v) for v in bbox[:4])
    return ((x1 + x2) / 2.0, y2)


def blur_region(
    frame: np.ndarray,
    bbox: Sequence[float],
    method: str = "blur",
    ksize: int = 51,
) -> None:
    """Blur and/or grey out a person region in place for privacy in focus mode."""
    h, w = frame.shape[:2]
    clipped = _clip_bbox(bbox, w, h)
    if clipped is None:
        return
    x1, y1, x2, y2 = clipped
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return

    mode = (method or "blur").lower()
    if mode not in {"blur", "grey", "gray", "both"}:
        mode = "blur"

    if mode in {"blur", "both"}:
        k = max(3, int(ksize))
        if k % 2 == 0:
            k += 1
        # Keep kernel bounded cleanly for very small ROIs
        rh, rw = roi.shape[:2]
        kx = max(3, min(k, rw | 1))
        ky = max(3, min(k, rh | 1))
        roi = cv2.GaussianBlur(roi, (kx, ky), 0)
    if mode in {"grey", "gray", "both"}:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Slight darkening so the focused person stands out clearly
        roi = (roi.astype(np.float32) * 0.65).astype(np.uint8)

    frame[y1:y2, x1:x2] = roi


def draw_shape_marker(
    frame: np.ndarray,
    center: tuple[int, int],
    shape: str,
    color: tuple[int, int, int],
    size: int = 7,
    outline: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Draw a high-contrast geometric marker (black halo + filled colour)."""
    cx, cy = int(center[0]), int(center[1])
    s = max(3, int(size))

    def _poly(pts: np.ndarray) -> None:
        cv2.fillConvexPoly(frame, pts, color)
        cv2.polylines(frame, [pts], True, outline, 1, cv2.LINE_AA)

    if shape == "circle":
        cv2.circle(frame, (cx, cy), s, color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), s, outline, 1, cv2.LINE_AA)
    elif shape == "square":
        pts = np.array([[cx - s, cy - s], [cx + s, cy - s], [cx + s, cy + s], [cx - s, cy + s]], np.int32)
        _poly(pts)
    elif shape == "triangle":
        pts = np.array([[cx, cy - s - 1], [cx - s, cy + s], [cx + s, cy + s]], np.int32)
        _poly(pts)
    elif shape == "diamond":
        pts = np.array([[cx, cy - s - 1], [cx + s + 1, cy], [cx, cy + s + 1], [cx - s - 1, cy]], np.int32)
        _poly(pts)
    elif shape == "hexagon":
        angles = np.linspace(0, 2 * np.pi, 7)[:-1]
        pts = np.array([[cx + int(round(s * np.cos(a))), cy + int(round(s * np.sin(a)))] for a in angles], np.int32)
        _poly(pts)
    elif shape == "cross":
        t = max(2, s // 2)
        cv2.line(frame, (cx - s, cy - s), (cx + s, cy + s), outline, t + 2, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy + s), (cx + s, cy - s), outline, t + 2, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy - s), (cx + s, cy + s), color, t, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy + s), (cx + s, cy - s), color, t, cv2.LINE_AA)
    elif shape == "plus":
        t = max(2, s // 2)
        cv2.line(frame, (cx - s, cy), (cx + s, cy), outline, t + 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - s), (cx, cy + s), outline, t + 2, cv2.LINE_AA)
        cv2.line(frame, (cx - s, cy), (cx + s, cy), color, t, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - s), (cx, cy + s), color, t, cv2.LINE_AA)
    else:  # star fallback (5-pointed approximated as crisp diamond+cross)
        pts = np.array([[cx, cy - s - 2], [cx + s + 2, cy], [cx, cy + s + 2], [cx - s - 2, cy]], np.int32)
        _poly(pts)
        cv2.circle(frame, (cx, cy), max(2, s // 2), outline, 1, cv2.LINE_AA)


@dataclass(frozen=True)
class ObservationRecord:
    """Minimal sighting record needed for focus mode and trail drawing."""
    timestamp: float
    camera_id: str
    local_id: int
    global_id: int | None
    bbox: tuple[float, float, float, float]
    status: str = "confirmed"
    confidence: float = 1.0


DEFAULT_TRAIL_GAP_SECONDS = 2.0


class TrailTracker:
    """Keeps foot-point trails per (camera_id, global_id).

    When `ttl_seconds` is None (default), the full path is retained across the
    entire clip instead of expiring after a short window.
    """

    def __init__(self, max_points: int | None = None, ttl_seconds: float | None = None):
        self.max_points = max(2, int(max_points)) if max_points is not None else None
        self.ttl_seconds = float(ttl_seconds) if ttl_seconds is not None else None
        self._trails: dict[tuple[str, int], deque[tuple[float, float, float]]] = {}

    def update(self, camera_id: str, global_id: int | None, timestamp: float, bbox: Sequence[float]) -> None:
        if global_id is None:
            return
        key = (camera_id, int(global_id))
        trail = self._trails.setdefault(key, deque(maxlen=self.max_points))
        fx, fy = foot_point(bbox)
        trail.append((float(timestamp), fx, fy))
        self._prune(trail, timestamp)

    def _prune(self, trail: deque[tuple[float, float, float]], now: float) -> None:
        if self.ttl_seconds is None:
            return
        cutoff = now - self.ttl_seconds
        while trail and trail[0][0] < cutoff:
            trail.popleft()

    def get(self, camera_id: str, global_id: int, now: float | None = None) -> list[tuple[float, float, float]]:
        trail = self._trails.get((camera_id, int(global_id)))
        if not trail:
            return []
        if now is not None:
            self._prune(trail, now)
        return list(trail)

    def clear(self) -> None:
        self._trails.clear()


def split_trail_segments(
    points: Sequence[tuple[float, float, float] | tuple[float, float]],
    gap_seconds: float | None = DEFAULT_TRAIL_GAP_SECONDS,
) -> list[list[tuple[int, int]]]:
    """Split trail points into continuous polyline segments, breaking across long gaps."""
    if not points:
        return []
    segments: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    prev_t: float | None = None
    for p in points:
        coord = (int(round(p[-2])), int(round(p[-1])))
        cur_t = float(p[0]) if len(p) >= 3 else None
        if (
            current
            and gap_seconds is not None
            and prev_t is not None
            and cur_t is not None
            and (cur_t - prev_t) > gap_seconds
        ):
            segments.append(current)
            current = []
        current.append(coord)
        prev_t = cur_t
    if current:
        segments.append(current)
    return segments


def draw_trail(
    frame: np.ndarray,
    points: Sequence[tuple[float, float, float] | tuple[float, float]],
    style: IdentityStyle,
    label: str | None = None,
    *,
    gap_seconds: float | None = DEFAULT_TRAIL_GAP_SECONDS,
) -> np.ndarray:
    """Draw a persistent trail polyline with black halo, breaking lines across long gaps."""
    segments = split_trail_segments(points, gap_seconds=gap_seconds)
    if not segments:
        return frame
    total_segs = len(segments)
    for seg_idx, coords in enumerate(segments):
        n = len(coords)
        for i in range(1, n):
            # Older segments stay clearly visible; latest segment is slightly bolder.
            recency = (seg_idx + (i / max(1, n - 1))) / max(1, total_segs)
            thickness = max(2, int(round(2 + 2 * recency)))
            cv2.line(frame, coords[i - 1], coords[i], (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.line(frame, coords[i - 1], coords[i], style.bgr, thickness, cv2.LINE_AA)
        # Mark start of each segment and end of the latest segment with the person's shape
        draw_shape_marker(frame, coords[0], style.shape, style.bgr, size=4)
        if n >= 2 and seg_idx < total_segs - 1:
            draw_shape_marker(frame, coords[-1], style.shape, style.bgr, size=5)
    last_pt = segments[-1][-1]
    draw_shape_marker(frame, last_pt, style.shape, style.bgr, size=7)
    if label:
        draw_label_badge(frame, label, last_pt[0] + 10, last_pt[1] - 4, style)
    return frame


def draw_label_badge(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    style: IdentityStyle,
    font_scale: float = 0.55,
) -> None:
    """High-contrast black pill badge with coloured text and shape marker."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    marker_space = 16
    box_w = marker_space + tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    bx = max(0, min(int(x), max(0, w - box_w)))
    by = max(0, min(int(y) - box_h, max(0, h - box_h)))
    cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), cv2.FILLED)
    cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), style.bgr, 1)
    draw_shape_marker(frame, (bx + pad_x + 5, by + box_h // 2), style.shape, style.bgr, size=5)
    cv2.putText(
        frame,
        text,
        (bx + marker_space + pad_x, by + pad_y + th),
        font,
        font_scale,
        style.bgr,
        thickness,
        cv2.LINE_AA,
    )


CONFIRMED_STATUSES = frozenset({"confirmed", "matched", "assigned", "overlap_linked"})


def is_confirmed_status(status: str | None) -> bool:
    """Return True only when a detection status is explicitly confirmed."""
    return (status or "").strip().lower() in CONFIRMED_STATUSES


def blur_whole_frame(
    frame: np.ndarray,
    method: str = "blur",
    ksize: int = 51,
) -> np.ndarray:
    """Blur and/or grey out the entire frame for strict privacy in live focus mode."""
    out = frame.copy()
    h, w = out.shape[:2]
    blur_region(out, (0, 0, w, h), method=method, ksize=ksize)
    return out


def render_live_focus_frame(
    frame: np.ndarray,
    observations: Sequence[ObservationRecord],
    focus_global_id: int | None = None,
    trail_points: Sequence[tuple[float, float, float] | tuple[float, float]] = (),
    *,
    blur_method: str = "blur",
    blur_ksize: int = 51,
    show_trail: bool = True,
    jump_note: str | None = None,
) -> np.ndarray:
    """Render one live camera frame.

    In focus mode (`focus_global_id is not None`):
    - Blurs the **entire** frame first (background + all other people + unconfirmed boxes).
    - Keeps sharp **only** confirmed boxes matching `focus_global_id` from this exact frame.
    - Pending, uncertain, tentative, unassigned, or missing -> returns a fully blurred frame.
    """
    h, w = frame.shape[:2]

    if focus_global_id is not None:
        confirmed_focused = [
            obs for obs in observations
            if obs.global_id is not None
            and int(obs.global_id) == int(focus_global_id)
            and is_confirmed_status(obs.status)
        ]

        sharp_crops: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        for obs in confirmed_focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is not None:
                x1, y1, x2, y2 = clipped
                sharp_crops.append((clipped, frame[y1:y2, x1:x2].copy()))

        # Blur the WHOLE frame so no unblurred pixels ever leave the server in focus mode.
        out = blur_whole_frame(frame, method=blur_method, ksize=blur_ksize)

        for (x1, y1, x2, y2), crop in sharp_crops:
            out[y1:y2, x1:x2] = crop

        style = style_for_id(focus_global_id)
        if show_trail and trail_points:
            draw_trail(out, trail_points, style)

        for obs in confirmed_focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 5)
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 3)
            label = f"{format_global_id(obs.global_id)}  L{obs.local_id}"
            draw_label_badge(out, label, x1, max(24, y1 - 4), style, font_scale=0.6)
    else:
        out = frame.copy()
        for obs in observations:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            style = style_for_id(obs.global_id)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 2)
            label = f"{format_global_id(obs.global_id)} L{obs.local_id}"
            draw_label_badge(out, label, x1, max(24, y1 - 4), style, font_scale=0.5)

    if jump_note:
        cv2.rectangle(out, (0, 0), (w, 28), (18, 52, 86), cv2.FILLED)
        cv2.putText(out, jump_note, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def render_focus_frame(
    frame: np.ndarray,
    observations: Sequence[ObservationRecord],
    focus_global_id: int | None = None,
    trail_points: Sequence[tuple[float, float, float] | tuple[float, float]] = (),
    *,
    blur_others: bool = True,
    blur_method: str = "blur",
    blur_ksize: int = 51,
    show_trail: bool = True,
    camera_label: str | None = None,
    jump_note: str | None = None,
) -> np.ndarray:
    """Render one camera frame in overview or focus mode.

    In focus mode (`focus_global_id is not None`):
    - Every other person in the frame is blurred/greyed out first.
    - The focused person is left sharp, outlined with colour + shape + text badge.
    - Their trail is drawn behind their foot point if `show_trail` is True.
    """
    out = frame.copy()
    h, w = out.shape[:2]

    if focus_global_id is not None:
        focused: list[ObservationRecord] = []
        others: list[ObservationRecord] = []
        for obs in observations:
            if obs.global_id is not None and int(obs.global_id) == int(focus_global_id):
                focused.append(obs)
            else:
                others.append(obs)

        # Preserve the focused person's original pixels before blurring others so
        # overlapping bystander boxes can NEVER blur the selected person.
        sharp_crops: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        for obs in focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is not None:
                x1, y1, x2, y2 = clipped
                sharp_crops.append((clipped, out[y1:y2, x1:x2].copy()))

        if blur_others:
            for obs in others:
                blur_region(out, obs.bbox, method=blur_method, ksize=blur_ksize)

        for (x1, y1, x2, y2), crop in sharp_crops:
            out[y1:y2, x1:x2] = crop

        style = style_for_id(focus_global_id)
        if show_trail and trail_points:
            draw_trail(out, trail_points, style)

        for obs in focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 5)
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 3)
            label = f"{format_global_id(obs.global_id)}  L{obs.local_id}"
            draw_label_badge(out, label, x1, max(24, y1 - 4), style, font_scale=0.6)
    else:
        for obs in observations:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            style = style_for_id(obs.global_id)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 2)
            label = f"{format_global_id(obs.global_id)} L{obs.local_id}"
            draw_label_badge(out, label, x1, max(24, y1 - 4), style, font_scale=0.5)

    # Top header bar with high-contrast text
    if camera_label:
        cv2.rectangle(out, (0, 0), (w, 30), (0, 0, 0), cv2.FILLED)
        cv2.putText(out, camera_label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if jump_note:
        banner_y = 32 if camera_label else 0
        cv2.rectangle(out, (0, banner_y), (w, banner_y + 28), (18, 52, 86), cv2.FILLED)
        cv2.putText(out, jump_note, (10, banner_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def compute_camera_transition(
    observations: Iterable[ObservationRecord],
    focus_global_id: int,
    current_camera: str,
    current_time: float,
) -> dict | None:
    """Find the most recent sighting of `focus_global_id` in another camera before `current_time`."""
    prev: ObservationRecord | None = None
    for obs in observations:
        if obs.global_id is None or int(obs.global_id) != int(focus_global_id):
            continue
        if obs.camera_id == current_camera:
            continue
        if obs.timestamp > current_time:
            continue
        if prev is None or obs.timestamp > prev.timestamp:
            prev = obs
    if prev is None:
        return None
    gap = max(0, int(round(current_time - prev.timestamp)))
    return {
        "from_camera": prev.camera_id,
        "from_timestamp": prev.timestamp,
        "seconds_ago": gap,
        "note": f"came from {prev.camera_id}, {gap} s ago",
    }


def find_next_camera(
    observations: Iterable[ObservationRecord],
    focus_global_id: int,
    current_camera: str,
    current_time: float,
) -> dict | None:
    """Find the next camera where `focus_global_id` appears after `current_time`."""
    nxt: ObservationRecord | None = None
    for obs in observations:
        if obs.global_id is None or int(obs.global_id) != int(focus_global_id):
            continue
        if obs.camera_id == current_camera:
            continue
        if obs.timestamp <= current_time:
            continue
        if nxt is None or obs.timestamp < nxt.timestamp:
            nxt = obs
    if nxt is None:
        return None
    in_sec = max(0, int(round(nxt.timestamp - current_time)))
    return {
        "to_camera": nxt.camera_id,
        "to_timestamp": nxt.timestamp,
        "in_seconds": in_sec,
        "note": f"next seen in {nxt.camera_id} in {in_sec} s",
    }


def compute_camera_history(
    observations: Iterable[ObservationRecord],
    focus_global_id: int,
    current_time: float,
    gap_seconds: float = DEFAULT_TRAIL_GAP_SECONDS,
) -> tuple[list[dict], dict | None]:
    """Build chronological camera-visit history and last-seen info up to `current_time`."""
    matching = [
        obs for obs in observations
        if obs.global_id is not None
        and int(obs.global_id) == int(focus_global_id)
        and obs.timestamp <= current_time
    ]
    if not matching:
        return [], None
    matching.sort(key=lambda r: (r.timestamp, r.camera_id))

    history: list[dict] = []
    for obs in matching:
        if (
            history
            and history[-1]["camera_id"] == obs.camera_id
            and (obs.timestamp - history[-1]["exit_time"]) <= gap_seconds
        ):
            history[-1]["exit_time"] = round(obs.timestamp, 2)
            history[-1]["sightings"] += 1
        else:
            history.append({
                "camera_id": obs.camera_id,
                "enter_time": round(obs.timestamp, 2),
                "exit_time": round(obs.timestamp, 2),
                "sightings": 1,
            })

    last_rec = matching[-1]
    seconds_ago = max(0.0, round(current_time - last_rec.timestamp, 1))
    last_seen = {
        "camera_id": last_rec.camera_id,
        "timestamp": round(last_rec.timestamp, 2),
        "seconds_ago": seconds_ago,
    }
    return history, last_seen


def export_focus_video(
    input_video: str | Path,
    output_video: str | Path,
    observations_by_time: Sequence[tuple[float, list[ObservationRecord]]],
    focus_global_id: int,
    *,
    camera_id: str,
    blur_method: str = "blur",
    show_trail: bool = True,
    max_frames: int | None = None,
) -> Path:
    """Export an MP4 with focus mode applied so 100% of other labelled people are blurred."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open input video: {input_video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open output video writer: {out_path}")

    tracker = TrailTracker()
    sorted_obs = sorted(observations_by_time, key=lambda item: item[0])
    idx = 0
    frame_no = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_no / fps
            while idx + 1 < len(sorted_obs) and abs(sorted_obs[idx + 1][0] - t) <= abs(sorted_obs[idx][0] - t):
                idx += 1
            obs_list: list[ObservationRecord] = []
            if sorted_obs and abs(sorted_obs[idx][0] - t) <= 1.0:
                obs_list = sorted_obs[idx][1]
            for obs in obs_list:
                if obs.global_id is not None and int(obs.global_id) == int(focus_global_id):
                    tracker.update(camera_id, obs.global_id, t, obs.bbox)
            rendered = render_focus_frame(
                frame,
                obs_list,
                focus_global_id=focus_global_id,
                trail_points=tracker.get(camera_id, focus_global_id, now=t),
                blur_others=True,
                blur_method=blur_method,
                show_trail=show_trail,
                camera_label=f"{camera_id} | Focus {format_global_id(focus_global_id)}",
            )
            writer.write(rendered)
            frame_no += 1
            if max_frames is not None and frame_no >= max_frames:
                break
    finally:
        cap.release()
        writer.release()
    return out_path
