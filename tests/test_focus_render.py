"""Offline tests for Focus Mode rendering, privacy blur, and accessible trails."""
import numpy as np

from multicam.focus_render import (
    IDENTITY_STYLES,
    ObservationRecord,
    TrailTracker,
    blur_region,
    compute_camera_history,
    compute_camera_transition,
    draw_trail,
    find_next_camera,
    foot_point,
    format_global_id,
    plain_status_label,
    render_focus_frame,
    split_trail_segments,
    style_for_id,
)


def _checker_frame(h: int = 240, w: int = 320) -> np.ndarray:
    """High-contrast checkerboard so blur always measurably alters pixels."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            if ((x // 8) + (y // 8)) % 2 == 0:
                img[y:y + 8, x:x + 8] = (240, 60, 20)
            else:
                img[y:y + 8, x:x + 8] = (20, 220, 180)
    return img


def test_accessible_styles_use_color_and_shape():
    styles = [style_for_id(i) for i in range(len(IDENTITY_STYLES))]
    assert len({(s.hex_color, s.shape) for s in styles}) == len(IDENTITY_STYLES)
    assert format_global_id(7) == "G0007"
    assert format_global_id(None) == "Unsure"
    assert plain_status_label("confirmed") == "Likely same person"
    assert plain_status_label("uncertain") == "Unsure: please check"


def test_foot_point_uses_bottom_centre():
    assert foot_point((10, 20, 50, 120)) == (30.0, 120.0)


def test_blur_region_modifies_target_and_clips_edges():
    frame = _checker_frame()
    before = frame.copy()
    # Edge-clipped bbox should never raise
    blur_region(frame, (-20, -10, 80, 100), method="blur", ksize=31)
    assert not np.array_equal(frame[0:100, 0:80], before[0:100, 0:80])
    # Untouched area stays identical
    assert np.array_equal(frame[150:240, 200:320], before[150:240, 200:320])


def test_blur_region_grey_mode_desaturates():
    frame = _checker_frame()
    blur_region(frame, (20, 20, 100, 100), method="grey")
    roi = frame[20:100, 20:100]
    assert np.array_equal(roi[:, :, 0], roi[:, :, 1])
    assert np.array_equal(roi[:, :, 1], roi[:, :, 2])


def test_render_focus_frame_blurs_all_other_people():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam1", 1, 1, (20, 40, 80, 180)),
        ObservationRecord(1.0, "cam1", 2, 2, (120, 40, 180, 180)),
        ObservationRecord(1.0, "cam1", 3, None, (220, 40, 280, 180)),
    ]
    out = render_focus_frame(
        frame, obs, focus_global_id=1, trail_points=[(1.0, 50.0, 180.0)],
        blur_others=True, blur_method="both", show_trail=True,
    )
    # Focused person's interior stays sharp (matches original pixels)
    assert np.array_equal(out[70:150, 35:65], frame[70:150, 35:65])
    # 100% of other labelled/unassigned people are blurred/greyed out
    assert not np.array_equal(out[70:150, 135:165], frame[70:150, 135:165])
    assert not np.array_equal(out[70:150, 235:265], frame[70:150, 235:265])


def test_overlapping_bystander_never_blurs_focused_person():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam1", 1, 1, (50, 50, 110, 170)),
        # Overlapping bystander box completely covers focused person's box
        ObservationRecord(1.0, "cam1", 2, 2, (30, 30, 130, 190)),
    ]
    out = render_focus_frame(
        frame, obs, focus_global_id=1, blur_others=True, blur_method="both", show_trail=False
    )
    # Focused person's interior stays sharp (NOT blurred by overlapping bystander)
    assert np.array_equal(out[70:150, 65:95], frame[70:150, 65:95])
    # Bystander outside the focused box IS blurred/greyed
    assert not np.array_equal(out[35:45, 35:125], frame[35:45, 35:125])


def test_trail_tracker_records_and_expires():
    tracker = TrailTracker(max_points=5, ttl_seconds=10.0)
    tracker.update("cam1", 1, 0.0, (0, 0, 20, 100))
    tracker.update("cam1", 1, 5.0, (10, 0, 30, 100))
    tracker.update("cam1", 1, 12.0, (20, 0, 40, 100))
    pts = tracker.get("cam1", 1, now=12.0)
    assert len(pts) == 2
    assert pts[0] == (5.0, 20.0, 100.0)
    assert pts[1] == (12.0, 30.0, 100.0)


def test_trail_tracker_persists_by_default():
    tracker = TrailTracker()
    tracker.update("cam1", 1, 0.0, (0, 0, 20, 100))
    tracker.update("cam1", 1, 50.0, (10, 0, 30, 100))
    tracker.update("cam1", 1, 120.0, (20, 0, 40, 100))
    pts = tracker.get("cam1", 1, now=120.0)
    assert len(pts) == 3
    assert pts[0] == (0.0, 10.0, 100.0)
    assert pts[-1] == (120.0, 30.0, 100.0)


def test_split_trail_segments_breaks_on_long_gap():
    pts = [
        (0.0, 10.0, 100.0),
        (0.5, 20.0, 100.0),
        (1.0, 30.0, 100.0),
        # 5-second gap -> MUST break into a second segment
        (6.0, 200.0, 100.0),
        (6.5, 210.0, 100.0),
    ]
    segs = split_trail_segments(pts, gap_seconds=2.0)
    assert len(segs) == 2
    assert len(segs[0]) == 3
    assert len(segs[1]) == 2


def test_draw_trail_does_not_connect_across_gap():
    canvas = np.zeros((200, 260, 3), dtype=np.uint8)
    pts = [
        (0.0, 20.0, 100.0),
        (0.5, 40.0, 100.0),
        # 10-second gap across the middle of the frame
        (10.5, 220.0, 100.0),
        (11.0, 240.0, 100.0),
    ]
    draw_trail(canvas, pts, style_for_id(1), gap_seconds=2.0)
    # Middle region between x=100 and x=160 must remain completely empty (black)
    assert np.all(canvas[95:106, 100:160] == 0)


def test_focus_mode_blurs_everyone_when_target_absent():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam2", 2, 2, (40, 40, 110, 180)),
        ObservationRecord(1.0, "cam2", 3, 3, (180, 40, 250, 180)),
    ]
    # Focus on G0001 who is NOT in cam2
    out = render_focus_frame(frame, obs, focus_global_id=1, blur_others=True, blur_method="both")
    assert not np.array_equal(out[70:150, 55:95], frame[70:150, 55:95])
    assert not np.array_equal(out[70:150, 195:235], frame[70:150, 195:235])


def test_camera_history_and_last_seen():
    obs = [
        ObservationRecord(1.0, "camera_1", 1, 1, (10, 10, 50, 100)),
        ObservationRecord(1.5, "camera_1", 1, 1, (20, 10, 60, 100)),
        ObservationRecord(5.0, "camera_2", 2, 1, (10, 10, 50, 100)),
        ObservationRecord(10.0, "camera_1", 3, 1, (10, 10, 50, 100)),
    ]
    history, last_seen = compute_camera_history(obs, 1, current_time=12.0, gap_seconds=2.0)
    assert len(history) == 3
    assert history[0]["camera_id"] == "camera_1"
    assert history[0]["sightings"] == 2
    assert history[1]["camera_id"] == "camera_2"
    assert history[2]["camera_id"] == "camera_1"
    assert last_seen == {"camera_id": "camera_1", "timestamp": 10.0, "seconds_ago": 2.0}


def test_camera_transition_and_next_camera_notes():
    obs = [
        ObservationRecord(2.0, "camera_1", 1, 1, (10, 10, 50, 100)),
        ObservationRecord(10.0, "camera_2", 2, 1, (10, 10, 50, 100)),
        ObservationRecord(18.0, "camera_3", 3, 1, (10, 10, 50, 100)),
    ]
    came_from = compute_camera_transition(obs, 1, "camera_2", 10.0)
    assert came_from is not None
    assert came_from["from_camera"] == "camera_1"
    assert came_from["seconds_ago"] == 8
    assert "came from camera_1, 8 s ago" == came_from["note"]

    nxt = find_next_camera(obs, 1, "camera_2", 10.0)
    assert nxt is not None
    assert nxt["to_camera"] == "camera_3"
    assert nxt["in_seconds"] == 8
