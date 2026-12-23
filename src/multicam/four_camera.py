"""Replay pre-synchronized constant-frame-rate recordings (two to eight views) on the CPU."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from itertools import permutations
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .config import Settings, Source, Transition
from .four_camera_metrics import GroundTruth
from .inference import LocalObservation, SharedModels, reason_for_crop
from .runner import Runner
from .sources import Packet
from .joint_events import JointEvents
from .joint_ids import JointIDs
from .live_clock import LiveClock, read_frame
from .live_tracking import refuse_jumps, skip_frames
from .synchronized_ids import SynchronizedIDs

CAMERAS = tuple(f"camera_{i}" for i in range(1, 5))
ALL_CAMERAS = tuple(f"camera_{i}" for i in range(1, 9))
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.4
ID_SCALE = 0.32
HEADER_HEIGHT = 20


def fitted_bounds(panel: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    panel_height, panel_width = panel.shape[:2]
    scale = min(width / panel_width, height / panel_height)
    fitted_width = min(width, max(1, round(panel_width * scale)))
    fitted_height = min(height, max(1, round(panel_height * scale)))
    return (width - fitted_width) // 2, (height - fitted_height) // 2, fitted_width, fitted_height


def fit_preview(panel: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit the panel into the window without altering its aspect ratio."""
    if width < 1 or height < 1:
        return panel
    x, y, fitted_width, fitted_height = fitted_bounds(panel, width, height)
    viewport = np.zeros((height, width, 3), dtype=panel.dtype)
    viewport[y:y + fitted_height, x:x + fitted_width] = cv2.resize(
        panel, (fitted_width, fitted_height),
        interpolation=cv2.INTER_AREA if fitted_width < panel.shape[1] else cv2.INTER_LINEAR,
    )
    return viewport


def draw_text(tile: np.ndarray, text: str, x: int, y: int) -> None:
    cv2.putText(tile, text, (x, y), LABEL_FONT, LABEL_SCALE,
                (255, 255, 255), 1, cv2.LINE_AA)


def place_id_labels(tile, captions):
    """Small ID tags on a black background at the top-left corner of each box."""
    occupied = []
    for text, left, top, color in sorted(captions, key=lambda entry: (entry[2], entry[1])):
        (text_width, text_height), baseline = cv2.getTextSize(text, LABEL_FONT, ID_SCALE, 1)
        width, height = text_width + 4, text_height + baseline + 3
        x = max(0, min(left, tile.shape[1] - width))
        y = max(HEADER_HEIGHT, min(top, tile.shape[0] - height))
        # Two boxes with nearly the same corner: put the next tag just below.
        while any(x < r and ox < x + width and y < b and oy < y + height
                  for ox, oy, r, b in occupied) and y + 2 * height <= tile.shape[0]:
            y += height
        occupied.append((x, y, x + width, y + height))
        cv2.rectangle(tile, (x, y), (x + width - 1, y + height - 1), (0, 0, 0), cv2.FILLED)
        cv2.putText(tile, text, (x + 2, y + text_height + 1), LABEL_FONT, ID_SCALE,
                    color, 1, cv2.LINE_AA)


class DeepSortReplay(Runner):
    def _annotate(self, packet, observations, labels):
        width = self.cfg.preview_tile_width
        height = width * 3 // 4
        frame = packet.frame
        footage_top = HEADER_HEIGHT
        tile = np.zeros((height + footage_top, width, 3), dtype=frame.dtype)
        tile[footage_top:] = fit_preview(frame, width, height)
        tile[:HEADER_HEIGHT] = (26, 26, 26)
        x, y, fitted_width, fitted_height = fitted_bounds(frame, width, height)
        y += footage_top
        sx, sy = fitted_width / frame.shape[1], fitted_height / frame.shape[0]
        captions = []
        for observation in observations:
            left, top, right, bottom = observation.bbox
            x1, y1 = x + round(left * sx), y + round(top * sy)
            x2, y2 = x + round(right * sx), y + round(bottom * sy)
            identity = labels.get(observation.local_id, "")
            color = (60, 220, 90) if identity.startswith("G") else (0, 180, 255)
            cv2.rectangle(tile, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            caption = f"G{int(identity[1:])}" if identity.startswith("G") else f"L{observation.local_id}"
            captions.append((caption, x1, y1, color))
        place_id_labels(tile, captions)
        camera_number = packet.camera_id.removeprefix("camera_")
        draw_text(tile, f"Cam {camera_number}  /  Frame {packet.sequence}", 6, 14)
        return tile

    def _update_tracker(self, packet, detections):
        height, width = packet.frame.shape[:2]
        raw, crops = [], []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            left, right = (max(0, min(width, int(x))) for x in (x1, x2))
            top, bottom = (max(0, min(height, int(y))) for y in (y1, y2))
            if right > left and bottom > top:
                raw.append(([left, top, right - left, bottom - top], detection.confidence, "person"))
                crops.append(packet.frame[top:bottom, left:right])
        tracker = self.trackers[packet.camera_id]
        tracks = tracker.update_tracks(raw, embeds=self.models.embeddings(crops))
        return [
            LocalObservation(int(track.track_id), tuple(track.to_ltrb(orig=True)), track.det_conf)
            for track in tracks if track.is_confirmed() and track.time_since_update == 0
        ]


def load_homographies(path: Path) -> dict[str, np.ndarray]:
    """Read pixel-to-floor matrices keyed by camera number ("1") or name ("camera_1")."""
    matrices = {}
    for key, values in json.loads(path.read_text(encoding="utf-8")).items():
        camera = key if key.startswith("camera_") else f"camera_{key}"
        matrix = np.asarray(values, dtype=float)
        if (camera not in ALL_CAMERAS or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or abs(np.linalg.det(matrix)) < 1e-10):
            raise ValueError(f"Invalid floor homography for {key} in {path}")
        matrices[camera] = matrix
    if not matrices:
        raise ValueError(f"No floor homographies found in {path}")
    return matrices


class SynchronizedReplay(DeepSortReplay):
    """Assign global IDs by comparing all current camera views together.

    Each camera keeps its own DeepSORT tracker. The matcher decides which local
    tracks in different views are the same person.
    """

    def __init__(self, cfg, matcher, **kwargs):
        super().__init__(cfg, **kwargs)
        self.matcher = matcher
        self.events = None  # optional JointEvents, set by replay()

    @property
    def global_ids_created(self):
        """IDs in use at the end; IDs later joined to another one are not counted."""
        return self.matcher.next_id - 1 - len(getattr(self.matcher, "redirect", ()))

    def process_batch(self, packets):
        if not packets:
            return []
        detection_batches = self.models.detect([p.frame for p in packets])
        if len(detection_batches) != len(packets):
            raise RuntimeError("Detector returned wrong batch size")
        crops = []
        for packet, found in zip(packets, detection_batches):
            height, width = packet.frame.shape[:2]
            for detection in found:
                x, y, right, bottom = map(int, detection.bbox)
                crop = packet.frame[max(0, y):min(bottom, height), max(0, x):min(right, width)]
                crops.append(crop if crop.size else np.zeros((16, 16, 3), dtype=np.uint8))
        vectors = self.models.embeddings(crops) if crops else []
        if len(vectors) != len(crops):
            raise RuntimeError("ReID extractor returned wrong number of vectors")

        observed, rows, offset = [], [], 0
        for packet, found in zip(packets, detection_batches):
            camera, size = packet.camera_id, len(found)
            peers = [LocalObservation(i, d.bbox, d.confidence) for i, d in enumerate(found)]
            raw = [([x, y, right - x, bottom - y], d.confidence, "person")
                   for d in found for x, y, right, bottom in [d.bbox]]
            tracked = self.trackers[camera].update_tracks(
                raw, embeds=vectors[offset:offset + size], others=list(range(size)))
            self.frame_counts[camera] += 1
            local = []
            for track in tracked:
                index = track.get_det_supplementary()
                if not track.is_confirmed() or track.time_since_update or index is None:
                    continue
                box = peers[index]
                local.append(LocalObservation(int(track.track_id), box.bbox, box.confidence))
                reason = reason_for_crop(packet.frame, box, peers, self.cfg)
                vector = np.asarray(vectors[offset + index])
                rows.append({"camera": camera, "local_id": int(track.track_id),
                             "bbox": list(box.bbox), "crop": reason,
                             "osnet": vector if reason == "usable" else None,
                             "partial_osnet": vector if reason == "top_clipped" else None})
            observed.append((packet, found, local))
            offset += size

        assigned = {(row["camera"], row["local_id"]): row
                    for row in self.matcher.assign(rows, "osnet", partial=True)}
        if self.events is not None:
            self.events.write(packets[0].timestamp, [(p.camera_id, local) for p, _, local in observed],
                              assigned, self.matcher.redirect,
                              {p.camera_id: p.frame for p, _, _ in observed})
        results = []
        for packet, found, local in observed:
            labels = {}
            for o in local:
                gid = assigned[packet.camera_id, o.local_id]["global_id"]
                labels[o.local_id] = "pending" if gid is None else f"G{gid:04d}"
            self.frames_for_preview[packet.camera_id] = self._annotate(packet, local, labels)
            results.append((packet, found, local, labels))
        return results


class CalibratedReplay(SynchronizedReplay):
    """Floor-calibrated matching: projected foot positions take priority over appearance."""

    def __init__(self, cfg, homographies, **kwargs):
        cameras = [source.id for source in cfg.sources]
        super().__init__(cfg, SynchronizedIDs(permutations(cameras, 2), window=12,
                                              homographies=homographies), **kwargs)


class JointReplay(SynchronizedReplay):
    """Joint appearance matching for new scenes without floor calibration."""

    def __init__(self, cfg, **kwargs):
        cameras = [source.id for source in cfg.sources]
        super().__init__(cfg, JointIDs(permutations(cameras, 2), window=12), **kwargs)
        self.last_frame = {}
        for tracker in self.trackers.values():
            refuse_jumps(tracker)

    def process_batch(self, packets):
        for packet in packets:
            skipped = packet.sequence - self.last_frame.get(packet.camera_id, packet.sequence - 1) - 1
            skip_frames(self.trackers[packet.camera_id], skipped)
            self.last_frame[packet.camera_id] = packet.sequence
        return super().process_batch(packets)


def find_videos(folder: Path) -> list[Path]:
    """camera_1 ... camera_8 in one folder, numbered from 1 without gaps."""
    files = []
    for camera in ALL_CAMERAS:
        found = [folder / f"{camera}{suffix}" for suffix in VIDEO_SUFFIXES
                 if (folder / f"{camera}{suffix}").is_file()]
        if not found:
            break
        files.append(found[0])
    return files


def replay(root: Path, preview: bool, max_seconds: float | None, start_seconds: float = 0,
           calibration: Path | None = None, videos: Path | None = None,
           matcher: str = "joint", detector_size: int = 640,
           events_db: Path | None = None, live: bool = False) -> Path:
    folder = root / "four_camera_test"
    if videos is None:
        files = [folder / "videos" / f"{cam}.mp4" for cam in CAMERAS]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise ValueError("Copy the four recordings into these paths. Missing:\n" + "\n".join(missing))
    else:
        files = find_videos(videos)
        if len(files) < 2:
            raise ValueError(f"Put two to eight recordings named camera_1.mp4, camera_2.mp4, ... in {videos}")
    cameras = tuple(ALL_CAMERAS[:len(files)])
    if calibration is not None:
        matcher = "calibrated"
    if events_db is not None and matcher != "joint":
        raise ValueError("--events-db saves the joint matcher's IDs; "
                         "do not combine it with --calibration or --matcher appearance")
    if events_db is not None and events_db.exists():
        raise ValueError(f"{events_db} already exists. Move it or choose another name.")
    live = live or events_db is not None  # saved IDs always come from a live-paced run

    from deep_sort_realtime.deepsort_tracker import DeepSort
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # one per physical core
    title = "Four-camera CPU replay (Q to stop)"
    truth = GroundTruth(folder / "reports" / "ground_truth.csv", cameras)
    with ExitStack() as cleanup:
        captures, rates = {}, {}
        for camera, path in zip(cameras, files):
            capture = cv2.VideoCapture(str(path))
            cleanup.callback(capture.release)
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or not 0 < fps <= 120:
                raise ValueError(f"Cannot read {path} or determine its frame rate")
            captures[camera], rates[camera] = capture, fps
        config = Settings(
            sources=tuple(Source(cam, "file", str(path), rates[cam]) for cam, path in zip(cameras, files)),
            transitions=tuple(Transition(a, b, overlap=True) for a, b in permutations(cameras, 2)),
            detector_weights=str(root / "models" / "yolo11n.pt"),
            reid_checkpoint=str(root / "models" / "osnet_person_reid.pth"),
            preview_tile_width=352,
            detector_imgsz=detector_size,
        )
        if not Path(config.detector_weights).is_file():
            raise FileNotFoundError(config.detector_weights)
        # A live run has no end, so each track keeps only its latest 100 crops.
        tracker_factory = lambda fps: DeepSort(embedder=None, max_age=max(1, round(fps)),
                                               nn_budget=100 if live else None)
        models = SharedModels(config)
        if matcher == "calibrated":
            runner = CalibratedReplay(config, load_homographies(calibration),
                                      models=models, tracker_factory=tracker_factory)
        elif matcher == "joint":
            runner = JointReplay(config, models=models, tracker_factory=tracker_factory)
        else:
            runner = DeepSortReplay(config, models=models, tracker_factory=tracker_factory)
        if preview:
            # Win32 HighGUI fills the viewport. Supply the padding ourselves.
            cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
            cleanup.callback(cv2.destroyAllWindows)

        tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output = folder / "outputs" / tag / "combined.mp4"
        report = folder / "reports" / tag / "diagnostics.json"
        output.parent.mkdir(parents=True)
        report.parent.mkdir(parents=True)
        rate = max(rates.values())
        indices = {cam: int(start_seconds * rates[cam] + 1e-7) - 1 for cam in cameras}
        if start_seconds:
            for cam, capture in captures.items():
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, indices[cam] + 1):
                    raise ValueError(f"Could not seek to {start_seconds:g}s in {cam}")
        counts = {cam: Counter(frames=0, detections=0, empty_detection_frames=0, tracked_boxes=0)
                  for cam in cameras}
        tick, max_skew, late = 0, 0.0, 0
        processed, written, panel = 0, 0, None
        if live:
            # Load everything first, so the first real frames are not missed.
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            models.detect([blank] * len(cameras))
            models.embeddings([blank])
        clock = LiveClock(rate)
        started = clock.start
        if events_db is not None:
            runner.events = JointEvents(events_db, time.time() - (time.monotonic() - started) - start_seconds)
            cleanup.callback(runner.events.close)
        writer = cv2.VideoWriter()
        cleanup.callback(writer.release)
        reason = "shortest recording ended"
        try:
            while True:
                if live:
                    tick = clock.next_tick(tick)
                elapsed = tick / rate
                timestamp = start_seconds + elapsed
                if max_seconds is not None and elapsed >= max_seconds:
                    reason = "time limit reached"
                    break
                packets = []
                next_indices = {cam: int(timestamp * rates[cam] + 1e-7) for cam in cameras}
                for cam, capture in captures.items():
                    if next_indices[cam] == indices[cam]:
                        continue
                    frame = read_frame(capture, indices[cam], next_indices[cam])
                    if frame is None:
                        break
                    packets.append(Packet(cam, frame, timestamp, next_indices[cam], rates[cam]))
                else:
                    indices = next_indices
                    source_times = [indices[cam] / rates[cam] for cam in cameras]
                    max_skew = max(max_skew, max(source_times) - min(source_times))
                    for packet, detections, tracks, labels in runner.process_batch(packets):
                        counter = counts[packet.camera_id]
                        counter.update(frames=1, detections=len(detections),
                                       empty_detection_frames=int(not detections), tracked_boxes=len(tracks))
                        truth.observe(packet, detections, tracks, labels)
                    # Skipped moments keep showing the previous picture in the saved video.
                    for _ in range(tick - written if panel is not None else 0):
                        writer.write(panel)
                    panel = np.hstack([runner.frames_for_preview[cam] for cam in cameras])
                    if not processed:
                        height, width = panel.shape[:2]
                        if not writer.open(str(output), cv2.VideoWriter_fourcc(*"mp4v"), rate, (width, height)):
                            raise RuntimeError(f"Cannot create {output}")
                        if preview:
                            cv2.resizeWindow(title, width, height)
                    writer.write(panel)
                    tick += 1
                    processed, written = processed + 1, tick
                    if preview:
                        _, _, width, height = cv2.getWindowImageRect(title)
                        cv2.imshow(title, fit_preview(panel, width, height))
                        remaining = started + tick / rate - time.monotonic()
                        late += remaining < 0
                        delay = 1 if live else max(1, math.ceil(remaining * 1000))
                        if cv2.waitKey(delay) & 0xFF == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                            reason = "preview closed"
                            break
                    continue
                break
        except KeyboardInterrupt:
            reason = "interrupted"
        if not processed:
            raise ValueError("Could not decode a synchronized frame from all recordings")
        report.write_text(json.dumps({
            "stop_reason": reason,
            "source_fps": rates,
            "source_start_seconds": start_seconds,
            "output_fps": rate,
            "output_frames": written,
            "output_duration_seconds": written / rate,
            "live": live,
            "processed_moments": processed,
            "processed_moments_per_second": processed / (time.monotonic() - started),
            "max_sample_skew_seconds": max_skew,
            "preview_deadline_misses": late if preview else None,
            "elapsed_processing_seconds": time.monotonic() - started,
            "matcher": matcher,
            "videos": [str(path) for path in files],
            "calibration": str(calibration) if calibration else None,
            "global_ids_created": getattr(runner, "global_ids_created", len(runner.associator.identities)),
            "cameras": counts,
            "ground_truth": truth.summary(),
        }, indent=2) + "\n", encoding="utf-8")
    print(f"Video: {output}\nReport: {report}")
    if events_db is not None:
        print(f"Events: {events_db}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--max-seconds", type=float, help="Process only the first N seconds")
    parser.add_argument("--start-seconds", type=float, default=0, help="Seek all four clips to this time")
    parser.add_argument("--calibration", type=Path,
                        help="Floor homography JSON; uses the calibrated synchronized matcher")
    parser.add_argument("--videos", type=Path,
                        help="Folder with camera_1.mp4 ... camera_N.mp4 (2 to 8 views); "
                             "default: four_camera_test/videos")
    parser.add_argument("--matcher", choices=("joint", "appearance"), default="joint",
                        help="Matcher without calibration: joint (default, for new scenes) "
                             "or appearance (the older one-by-one matcher)")
    parser.add_argument("--detector-size", type=int, default=640,
                        help="Detector input size. Use 960 for 1280-wide or larger security "
                             "footage, where people are small (slower on CPU)")
    parser.add_argument("--events-db", type=Path,
                        help="Write the joint matcher's IDs to this new SQLite file while running, "
                             "for the Focus Mode UI, e.g. outputs/events_joint.db (implies --live)")
    parser.add_argument("--live", action="store_true",
                        help="Treat the recordings as live cameras: run at real speed and skip to "
                             "the newest frame of every camera when the computer is slower")
    args = parser.parse_args()
    if args.detector_size < 320 or args.detector_size % 32:
        parser.error("--detector-size must be a multiple of 32 and at least 320")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be positive")
    if not math.isfinite(args.start_seconds) or args.start_seconds < 0:
        parser.error("--start-seconds must be nonnegative")
    try:
        replay(Path(__file__).resolve().parents[2], not args.no_preview, args.max_seconds,
               args.start_seconds, args.calibration, args.videos, args.matcher,
               args.detector_size, args.events_db, args.live)
    except (ValueError, ImportError, OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
