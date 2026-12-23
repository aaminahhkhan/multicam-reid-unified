"""Live Focus Mode rendering, strict server-side blur, trails, and camera history.

Implements F1 (Focus mode: blur the whole frame except the selected confirmed person)
and F2 (accessible short recent trail + past-only camera transitions/history).
Uses the colour-blind-safe Okabe-Ito palette with colour + shape + text labels.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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

CONFIRMED_STATUSES = frozenset({"confirmed", "matched", "assigned", "overlap_linked"})
DEFAULT_TRAIL_GAP_SECONDS = 2.0
DEFAULT_RECENT_TRAIL_SECONDS = 5.0
DEFAULT_OVERLAP_GRACE_SECONDS = 2.0
DEFAULT_MAX_HISTORY = 10


def style_for_id(global_id: int | None) -> IdentityStyle:
    """Deterministic accessible style (colour + shape) for a global ID."""
    if global_id is None:
        return IdentityStyle("Grey", "#BDBDBD", (189, 189, 189), "circle")
    return IDENTITY_STYLES[abs(int(global_id)) % len(IDENTITY_STYLES)]


def format_global_id(global_id: int | None) -> str:
    if global_id is None:
        return "Unsure"
    return f"G{int(global_id):04d}"


def is_confirmed_status(status: str | None) -> bool:
    """Return True only when a detection status is explicitly confirmed."""
    return (status or "").strip().lower() in CONFIRMED_STATUSES


def plain_status_label(status: str, confidence: float | None = None) -> str:
    """Plain-language status label for the operator UI."""
    lower = (status or "").strip().lower()
    if lower in CONFIRMED_STATUSES:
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
    """Blur and/or grey out a region in place for privacy in focus mode."""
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
        rh, rw = roi.shape[:2]
        kx = max(3, min(k, rw | 1))
        ky = max(3, min(k, rh | 1))
        roi = cv2.GaussianBlur(roi, (kx, ky), 0)
    if mode in {"grey", "gray", "both"}:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        roi = (roi.astype(np.float32) * 0.65).astype(np.uint8)

    frame[y1:y2, x1:x2] = roi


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


def draw_shape_marker(
    frame: np.ndarray,
    center: tuple[int, int],
    shape: str,
    color: tuple[int, int, int],
    size: int = 5,
    outline: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Draw a crisp geometric marker (black outline + filled Okabe-Ito colour)."""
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
    else:  # star fallback
        pts = np.array([[cx, cy - s - 2], [cx + s + 2, cy], [cx, cy + s + 2], [cx - s - 2, cy]], np.int32)
        _poly(pts)
        cv2.circle(frame, (cx, cy), max(2, s // 2), outline, 1, cv2.LINE_AA)


@dataclass(frozen=True)
class ObservationRecord:
    """Minimal sighting record needed for focus mode, trails, and history."""
    timestamp: float
    camera_id: str
    local_id: int
    global_id: int | None
    bbox: tuple[float, float, float, float]
    status: str = "confirmed"
    confidence: float = 1.0


class TrailTracker:
    """Bounded foot-point trail buffer per (camera_id, global_id)."""

    def __init__(self, max_points: int | None = 120, ttl_seconds: float | None = None):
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
    """Split trail points into continuous segments, breaking across long gaps."""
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
    *,
    gap_seconds: float | None = DEFAULT_TRAIL_GAP_SECONDS,
    thickness: int = 2,
) -> np.ndarray:
    """Draw a clean, thin trail line breaking across long gaps."""
    segments = split_trail_segments(points, gap_seconds=gap_seconds)
    if not segments:
        return frame
    t = max(1, int(thickness))
    for coords in segments:
        for i in range(1, len(coords)):
            cv2.line(frame, coords[i - 1], coords[i], (0, 0, 0), t + 1, cv2.LINE_AA)
            cv2.line(frame, coords[i - 1], coords[i], style.bgr, t, cv2.LINE_AA)
    last_pt = segments[-1][-1]
    draw_shape_marker(frame, last_pt, style.shape, style.bgr, size=4)
    return frame


def choose_tag_position(
    bbox: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    box_w: int,
    box_h: int,
) -> tuple[int, int]:
    """Place a small ID tag outside the head area.

    1. Prefer directly above the box (`y1 - box_h - 2`).
    2. If there is no room above, place directly below (`y2 + 2`).
    3. Only as a last resort (box touches both top and bottom), place at the bottom-left inside.
    """
    x1, y1, _x2, y2 = bbox
    bx = max(0, min(x1, max(0, frame_w - box_w)))
    if y1 - box_h - 2 >= 0:
        by = y1 - box_h - 2
    elif y2 + 2 + box_h <= frame_h:
        by = y2 + 2
    else:
        by = max(0, frame_h - box_h - 2)
    return bx, by


def draw_label_badge(
    frame: np.ndarray,
    text: str,
    bbox: tuple[int, int, int, int],
    style: IdentityStyle,
    font_scale: float = 0.42,
) -> None:
    """Small high-contrast tag (shape + text) positioned so it never covers the head."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 4, 2
    marker_space = 12
    box_w = marker_space + tw + 2 * pad_x
    box_h = th + baseline + 2 * pad_y

    bx, by = choose_tag_position(bbox, w, h, box_w, box_h)
    cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), cv2.FILLED)
    cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), style.bgr, 1)
    draw_shape_marker(frame, (bx + pad_x + 4, by + box_h // 2), style.shape, style.bgr, size=3)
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


DEFAULT_BLUR_PAD_RATIO = 0.2
DEFAULT_BG_BLUR_KSIZE = 9
DEFAULT_BG_DIM_FACTOR = 0.72


def pad_bbox(
    bbox: Sequence[float],
    width: int,
    height: int,
    pad_ratio: float = DEFAULT_BLUR_PAD_RATIO,
) -> tuple[int, int, int, int] | None:
    """Expand a bbox by `pad_ratio` (default 20%) on each side and clip to frame bounds."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw <= 0 or bh <= 0:
        return None
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio
    return _clip_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def light_blur_dim_frame(
    frame: np.ndarray,
    ksize: int = DEFAULT_BG_BLUR_KSIZE,
    dim: float = DEFAULT_BG_DIM_FACTOR,
) -> np.ndarray:
    """Apply a light blur and gentle dim so the room stays readable while hardening privacy."""
    h, w = frame.shape[:2]
    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1
    kx = max(3, min(k, w | 1))
    ky = max(3, min(k, h | 1))
    blurred = cv2.GaussianBlur(frame, (kx, ky), 0)
    factor = max(0.1, min(1.0, float(dim)))
    return np.clip(blurred.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def render_live_focus_frame(
    frame: np.ndarray,
    observations: Sequence[ObservationRecord],
    focus_global_id: int | None = None,
    trail_points: Sequence[tuple[float, float, float] | tuple[float, float]] = (),
    *,
    blur_method: str = "blur",
    blur_ksize: int = 51,
    blur_pad_ratio: float = DEFAULT_BLUR_PAD_RATIO,
    bg_blur_ksize: int = DEFAULT_BG_BLUR_KSIZE,
    bg_dim_factor: float = DEFAULT_BG_DIM_FACTOR,
    boxes_valid: bool = True,
    show_trail: bool = True,
) -> np.ndarray:
    """Render one clean live camera frame.

    In focus mode (`focus_global_id is not None`):
    - If detection data is missing/invalid (`boxes_valid=False`), blurs the whole frame strongly.
    - Otherwise applies a light blur/dim to the background so the room stays readable.
    - Strongly blurs every other detected person (all statuses) and any unconfirmed match
      with ~20% padding around each box.
    - Keeps sharp ONLY confirmed boxes matching `focus_global_id` from this exact frame.
    """
    h, w = frame.shape[:2]

    if focus_global_id is not None:
        if not boxes_valid:
            return blur_whole_frame(frame, method=blur_method, ksize=blur_ksize)

        confirmed_focused: list[ObservationRecord] = []
        to_blur: list[ObservationRecord] = []
        for obs in observations:
            if (
                obs.global_id is not None
                and int(obs.global_id) == int(focus_global_id)
                and is_confirmed_status(obs.status)
            ):
                confirmed_focused.append(obs)
            else:
                to_blur.append(obs)

        sharp_crops: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        for obs in confirmed_focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is not None:
                x1, y1, x2, y2 = clipped
                sharp_crops.append((clipped, frame[y1:y2, x1:x2].copy()))

        # Light blur/dim on the background so the hallway stays readable.
        out = light_blur_dim_frame(frame, ksize=bg_blur_ksize, dim=bg_dim_factor)

        # Strongly blur every other person (and any unconfirmed target box) with ~20% padding.
        for obs in to_blur:
            padded = pad_bbox(obs.bbox, w, h, pad_ratio=blur_pad_ratio)
            if padded is not None:
                blur_region(out, padded, method=blur_method, ksize=blur_ksize)

        # Restore sharp pixels for confirmed focused target so padded bystander blurs never clip them.
        for (x1, y1, x2, y2), crop in sharp_crops:
            out[y1:y2, x1:x2] = crop

        style = style_for_id(focus_global_id)
        if show_trail and trail_points:
            draw_trail(out, trail_points, style, thickness=2)

        for obs in confirmed_focused:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 2)
            draw_label_badge(out, format_global_id(obs.global_id), clipped, style)
    else:
        out = frame.copy()
        for obs in observations:
            clipped = _clip_bbox(obs.bbox, w, h)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            style = style_for_id(obs.global_id)
            cv2.rectangle(out, (x1, y1), (x2, y2), style.bgr, 1)
            draw_label_badge(out, format_global_id(obs.global_id), clipped, style)

    return out


def compute_camera_transition(
    observations: Iterable[ObservationRecord],
    focus_global_id: int,
    current_camera: str,
    current_time: float,
    overlap_grace_seconds: float = DEFAULT_OVERLAP_GRACE_SECONDS,
) -> dict | None:
    """Find the previous camera the person really left before appearing in `current_camera`.

    With overlapping cameras, a sighting in another camera within `overlap_grace_seconds`
    of `current_time` (or overlapping the current visit in `current_camera`) is NOT a move,
    and we never report `"0 s ago"`.
    """
    matching = [
        obs for obs in observations
        if obs.global_id is not None
        and int(obs.global_id) == int(focus_global_id)
        and obs.timestamp <= current_time
    ]
    if not matching:
        return None

    # Last sighting time per camera up to `current_time`
    last_by_cam: dict[str, float] = {}
    for obs in matching:
        prev_t = last_by_cam.get(obs.camera_id)
        if prev_t is None or obs.timestamp > prev_t:
            last_by_cam[obs.camera_id] = obs.timestamp

    # Find the most recent camera the person has actually LEFT (no recent overlap).
    best_cam: str | None = None
    best_ts: float = float("-inf")
    for cam, last_ts in last_by_cam.items():
        if cam == current_camera:
            continue
        elapsed = current_time - last_ts
        if elapsed < overlap_grace_seconds:
            continue
        if last_ts > best_ts:
            best_cam = cam
            best_ts = last_ts

    if best_cam is None:
        return None
    gap = max(1, int(round(current_time - best_ts)))
    return {
        "from_camera": best_cam,
        "from_timestamp": best_ts,
        "seconds_ago": gap,
        "note": f"came from {best_cam}, {gap} s ago",
    }


def compute_camera_history(
    observations: Iterable[ObservationRecord],
    focus_global_id: int,
    current_time: float,
    gap_seconds: float = DEFAULT_TRAIL_GAP_SECONDS,
    max_entries: int = DEFAULT_MAX_HISTORY,
) -> tuple[list[dict], dict | None]:
    """Build capped chronological camera-change history and last-seen info up to `current_time`.

    With overlapping cameras, simultaneous sightings across multiple cameras do NOT
    create alternating A -> B -> A -> B entries; a new camera entry is recorded only
    after the person has really left the previous camera (> `gap_seconds`).
    """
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
    last_seen_cam: dict[str, float] = {}
    current_cam: str | None = None

    for obs in matching:
        ts = obs.timestamp
        cam = obs.camera_id
        last_seen_cam[cam] = ts

        if current_cam is None:
            current_cam = cam
            history.append({
                "camera_id": cam,
                "enter_time": round(ts, 2),
                "exit_time": round(ts, 2),
                "sightings": 1,
            })
            continue

        if cam == current_cam:
            if (ts - history[-1]["exit_time"]) <= gap_seconds:
                history[-1]["exit_time"] = round(ts, 2)
                history[-1]["sightings"] += 1
            else:
                history.append({
                    "camera_id": cam,
                    "enter_time": round(ts, 2),
                    "exit_time": round(ts, 2),
                    "sightings": 1,
                })
            continue

        # Person seen in another camera `cam`: only record a move if they have
        # genuinely left `current_cam` (no sighting within `gap_seconds`).
        prev_last = last_seen_cam.get(current_cam, float("-inf"))
        if (ts - prev_last) > gap_seconds:
            current_cam = cam
            history.append({
                "camera_id": cam,
                "enter_time": round(ts, 2),
                "exit_time": round(ts, 2),
                "sightings": 1,
            })

    if max_entries > 0 and len(history) > max_entries:
        history = history[-max_entries:]

    last_rec = matching[-1]
    seconds_ago = max(0.0, round(current_time - last_rec.timestamp, 1))
    last_seen = {
        "camera_id": last_rec.camera_id,
        "timestamp": round(last_rec.timestamp, 2),
        "seconds_ago": seconds_ago,
    }
    return history, last_seen
