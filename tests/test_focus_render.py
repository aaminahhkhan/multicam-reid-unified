"""Offline tests for Live Focus Mode rendering, blur, trails, tag placement, and overlap."""
import numpy as np

from multicam.focus_render import (
    IDENTITY_STYLES,
    ObservationRecord,
    TrailTracker,
    blur_region,
    choose_tag_position,
    compute_camera_history,
    compute_camera_transition,
    draw_trail,
    foot_point,
    format_global_id,
    pad_bbox,
    plain_status_label,
    render_live_focus_frame,
    split_trail_segments,
    style_for_id,
)


def _checker_frame(h: int = 240, w: int = 320) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y:y + 8, x:x + 8] = (240, 60, 20) if ((x // 8) + (y // 8)) % 2 == 0 else (20, 220, 180)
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


def test_tag_position_avoids_covering_head():
    # Plenty of space above -> placed above y1
    bx, by = choose_tag_position((50, 60, 120, 190), 320, 240, 60, 18)
    assert by + 18 <= 60
    # Touching top edge -> placed below y2
    bx2, by2 = choose_tag_position((50, 2, 120, 160), 320, 240, 60, 18)
    assert by2 >= 160
    # Touching both edges -> bottom-left inside, never over head at top
    bx3, by3 = choose_tag_position((50, 0, 120, 240), 320, 240, 60, 18)
    assert by3 > 180


def test_blur_region_modifies_target_and_clips_edges():
    frame = _checker_frame()
    before = frame.copy()
    blur_region(frame, (-20, -10, 80, 100), method="blur", ksize=31)
    assert not np.array_equal(frame[0:100, 0:80], before[0:100, 0:80])
    assert np.array_equal(frame[150:240, 200:320], before[150:240, 200:320])


def test_blur_region_grey_mode_desaturates():
    frame = _checker_frame()
    blur_region(frame, (20, 20, 100, 100), method="grey")
    roi = frame[20:100, 20:100]
    assert np.array_equal(roi[:, :, 0], roi[:, :, 1])
    assert np.array_equal(roi[:, :, 1], roi[:, :, 2])


def test_pad_bbox_expands_by_20_percent():
    # 100x100 box -> +20 px on each side
    assert pad_bbox((100, 100, 200, 200), 400, 400, pad_ratio=0.2) == (80, 80, 220, 220)
    # Clipped cleanly to frame edges
    assert pad_bbox((5, 5, 55, 55), 320, 240, pad_ratio=0.2) == (0, 0, 65, 65)


def test_render_live_focus_frame_keeps_only_confirmed_target_sharp():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam1", 1, 1, (20, 40, 80, 180), status="confirmed"),
        ObservationRecord(1.0, "cam1", 2, 2, (120, 40, 180, 180), status="confirmed"),
        ObservationRecord(1.0, "cam1", 3, None, (220, 40, 280, 180), status="pending"),
    ]
    out = render_live_focus_frame(
        frame, obs, focus_global_id=1, trail_points=[(1.0, 50.0, 180.0)],
        blur_method="both", show_trail=True,
    )
    # Confirmed selected person stays sharp
    assert np.array_equal(out[70:150, 35:65], frame[70:150, 35:65])
    # Bystander (with 20% padding) is strongly blurred/greyed
    assert not np.array_equal(out[70:150, 135:165], frame[70:150, 135:165])
    assert float(np.std(out[70:150, 135:165])) < 15.0
    # 20% padded halo outside bystander box (x=112..118) is also strongly blurred/greyed
    assert float(np.std(out[70:150, 112:118])) < 15.0
    # Background is lightly blurred + dimmed (still retains more texture than strongly blurred people)
    bg_roi = out[5:25, 220:300]
    assert not np.array_equal(bg_roi, frame[5:25, 220:300])
    assert float(np.std(bg_roi)) > float(np.std(out[70:150, 135:165]))


def test_render_live_focus_frame_invalid_boxes_blurs_whole_frame():
    frame = _checker_frame()
    obs = [ObservationRecord(1.0, "cam1", 1, 1, (40, 40, 120, 180), status="confirmed")]
    out = render_live_focus_frame(
        frame, obs, focus_global_id=1, blur_method="both", boxes_valid=False
    )
    assert float(np.std(out[70:150, 60:100])) < 15.0
    assert float(np.std(out[5:25, 220:300])) < 15.0


def test_overlapping_bystander_never_blurs_focused_person():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam1", 1, 1, (50, 50, 110, 170), status="confirmed"),
        ObservationRecord(1.0, "cam1", 2, 2, (30, 30, 130, 190), status="confirmed"),
    ]
    out = render_live_focus_frame(
        frame, obs, focus_global_id=1, blur_method="both", show_trail=False
    )
    assert np.array_equal(out[70:150, 65:95], frame[70:150, 65:95])
    assert not np.array_equal(out[35:45, 35:125], frame[35:45, 35:125])


def test_render_live_focus_frame_blurs_all_when_absent_or_unconfirmed():
    frame = _checker_frame()
    obs = [
        ObservationRecord(1.0, "cam2", 1, 1, (40, 40, 110, 180), status="uncertain"),
        ObservationRecord(1.0, "cam2", 2, 2, (180, 40, 250, 180), status="confirmed"),
    ]
    out = render_live_focus_frame(frame, obs, focus_global_id=1, blur_method="both")
    assert not np.array_equal(out[70:150, 55:95], frame[70:150, 55:95])
    assert not np.array_equal(out[70:150, 195:235], frame[70:150, 195:235])


def test_trail_tracker_records_and_expires():
    tracker = TrailTracker(max_points=5, ttl_seconds=10.0)
    tracker.update("cam1", 1, 0.0, (0, 0, 20, 100))
    tracker.update("cam1", 1, 5.0, (10, 0, 30, 100))
    tracker.update("cam1", 1, 12.0, (20, 0, 40, 100))
    pts = tracker.get("cam1", 1, now=12.0)
    assert len(pts) == 2
    assert pts[0] == (5.0, 20.0, 100.0)
    assert pts[1] == (12.0, 30.0, 100.0)


def test_split_trail_segments_breaks_on_long_gap():
    pts = [
        (0.0, 10.0, 100.0),
        (0.5, 20.0, 100.0),
        (1.0, 30.0, 100.0),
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
        (10.5, 220.0, 100.0),
        (11.0, 240.0, 100.0),
    ]
    draw_trail(canvas, pts, style_for_id(1), gap_seconds=2.0)
    assert np.all(canvas[95:106, 100:160] == 0)


def test_overlapping_cameras_never_show_zero_seconds_ago():
    obs = [
        ObservationRecord(10.0, "camera_1", 1, 1, (10, 10, 50, 100)),
        ObservationRecord(10.0, "camera_2", 2, 1, (10, 10, 50, 100)),
        ObservationRecord(10.5, "camera_1", 1, 1, (12, 10, 52, 100)),
        ObservationRecord(10.5, "camera_2", 2, 1, (12, 10, 52, 100)),
    ]
    # Still visible in camera_1 -> NO move should be reported.
    assert compute_camera_transition(obs, 1, "camera_2", 10.5, overlap_grace_seconds=2.0) is None

    # After really leaving camera_1 (> 2s ago) -> now report came from camera_1.
    later = compute_camera_transition(obs, 1, "camera_2", 14.0, overlap_grace_seconds=2.0)
    assert later is not None
    assert later["from_camera"] == "camera_1"
    assert later["seconds_ago"] >= 1
    assert "0 s ago" not in later["note"]


def test_overlapping_camera_history_does_not_bounce_and_is_capped():
    # Simultaneous sightings in camera_1 and camera_2 must stay ONE visit (no A->B->A->B).
    overlap_obs = []
    for i in range(10):
        t = float(i) * 0.5
        overlap_obs.append(ObservationRecord(t, "camera_1", 1, 1, (10, 10, 50, 100)))
        overlap_obs.append(ObservationRecord(t, "camera_2", 2, 1, (10, 10, 50, 100)))
    hist, last_seen = compute_camera_history(overlap_obs, 1, current_time=5.0, gap_seconds=2.0)
    assert len(hist) == 1
    assert last_seen is not None

    # 20 distinct camera visits -> capped at max_entries=10.
    many_obs = [
        ObservationRecord(float(i * 10), f"camera_{(i % 4) + 1}", i, 1, (10, 10, 50, 100))
        for i in range(20)
    ]
    capped, _ = compute_camera_history(many_obs, 1, current_time=250.0, gap_seconds=2.0, max_entries=10)
    assert len(capped) == 10
    assert capped[-1]["enter_time"] == 190.0
