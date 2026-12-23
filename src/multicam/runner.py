"""One pipeline for all sources: capture -> batch detection -> local tracking -> global ReID.

All model inference and global identity mutation happen in the consumer thread.
Capture is concurrent, with bounded per-source mailboxes, so slow inference cannot
cause unbounded video buffers or multiple simultaneous GPU model instances.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import logging
import math
import threading
import time

import cv2
import numpy as np

from .config import Settings
from .events import EventLog
from .identities import GlobalAssociator
from .inference import CameraTracker, SharedModels, LocalObservation, usable_crop
from .sources import LatestFrameBus, Packet, ReplayClock, capture_source

LOG = logging.getLogger(__name__)


def annotate(packet: Packet, observations: list[LocalObservation], labels: dict[int, str]) -> np.ndarray:
    frame = packet.frame.copy()
    for o in observations:
        x1, y1, x2, y2 = (int(v) for v in o.bbox)
        text = labels.get(o.local_id, "unassigned")
        color = (60, 220, 90) if text.startswith("G") else (0, 180, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{text}  L{o.local_id}", (max(0, x1), max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    cv2.putText(frame, f"{packet.camera_id} | frame {packet.sequence}", (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return frame


def preview_grid(images: dict[str, np.ndarray], camera_order: list[str], tile_width: int) -> np.ndarray:
    """A stable 4-column grid for 8 cameras; tiles update independently."""
    cols = min(4, max(1, len(camera_order)))
    rows = math.ceil(len(camera_order) / cols)
    th = int(tile_width * 9 / 16)
    canvas = np.zeros((rows * th, cols * tile_width, 3), dtype=np.uint8)
    for i, cid in enumerate(camera_order):
        frame = images.get(cid)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        s = min(tile_width / w, th / h)
        rw, rh = int(w * s), int(h * s)
        x = (i % cols) * tile_width + (tile_width - rw) // 2
        y = (i // cols) * th + (th - rh) // 2
        canvas[y:y + rh, x:x + rw] = cv2.resize(frame, (rw, rh))
    return canvas


class Runner:
    _annotate = staticmethod(annotate)

    def __init__(self, cfg: Settings, models=None, tracker_factory=None, overlap=None):
        cfg.validate()
        self.cfg = cfg
        self.models = models  # injection for deterministic tests
        self.overlap = overlap
        self.tracker_factory = tracker_factory or (lambda fps: CameraTracker(int(fps)))
        self.associator = GlobalAssociator(cfg, calibrated_pair=overlap[0] if overlap else None)
        self.bus = LatestFrameBus()
        self.stop = threading.Event()
        self.frame_counts = defaultdict(int)
        self.trackers = {src.id: self.tracker_factory(src.fps) for src in cfg.sources}
        self.frames_for_preview: dict[str, np.ndarray] = {}
        self.writers: dict[str, cv2.VideoWriter] = {}
        self.history = None

    def _open_writer(self, packet: Packet, frame: np.ndarray) -> cv2.VideoWriter:
        Path(self.cfg.output_dir).mkdir(parents=True, exist_ok=True)
        # IDs are validated in config.py to protect filename construction.
        filename = f"camera_{packet.camera_id}.mp4"
        path = Path(self.cfg.output_dir) / filename
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), packet.fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Unable to open video writer for {path}")
        return writer

    def _update_tracker(self, packet, detections):
        return self.trackers[packet.camera_id].update(detections)

    def process_batch(self, packets: list[Packet]):
        """Public for test injection: no capture/network/files required."""
        if not packets:
            return []
        models = self.models
        if models is None:
            raise RuntimeError("Models must be initialized before processing")
        detection_batches = models.detect([p.frame for p in packets])
        if len(detection_batches) != len(packets):
            raise RuntimeError("Detector returned wrong batch size")

        observed = []
        crops = []
        crop_refs = []
        for p, detections in zip(packets, detection_batches):
            local = self._update_tracker(p, detections)
            self.frame_counts[p.camera_id] += 1
            observed.append((p, local))
            if self.frame_counts[p.camera_id] % self.cfg.reid_every_n_frames:
                continue
            for o in local:
                crop = usable_crop(p.frame, o, local,
                                   self.cfg.reid_min_crop_height, self.cfg.reid_min_crop_width)
                if crop is not None and o.confidence >= 0.35:
                    crops.append(crop)
                    crop_refs.append((p.camera_id, o.local_id))

        embeddings_by_track = dict(zip(crop_refs, models.embeddings(crops))) if crops else {}
        if crops and len(embeddings_by_track) != len(crops):
            raise RuntimeError("ReID extractor returned wrong number of vectors")

        peers = {}
        if self.overlap is not None:
            self.associator.forget_stale_tracks(max(p.timestamp for p in packets))
            pair, linker = self.overlap
            peers = linker.update(observed, pair, embeddings_by_track, self.associator)

        results = []
        for (p, local), detections in zip(observed, detection_batches):
            labels = {}
            self.associator.forget_stale_tracks(p.timestamp)
            for o in local:
                key = (p.camera_id, o.local_id)
                vec = embeddings_by_track.get(key)
                decision = self.associator.observe(p.camera_id, o.local_id, vec, p.timestamp)
                if decision.global_id is None:
                    labels[o.local_id] = decision.status
                else:
                    labels[o.local_id] = f"G{decision.global_id:04d}"
                    if key in peers:
                        peer, timestamp = peers[key]
                        self.associator.link_overlap(key, peer, timestamp, embeddings_by_track)
                if self.history is not None:
                    self.history.record(p.timestamp, p.camera_id, o.local_id, decision.global_id,
                                        decision.status, decision.confidence, o.bbox)
            image = self._annotate(p, local, labels)
            results.append((p, detections, local, labels))
            self.frames_for_preview[p.camera_id] = image
            if self.cfg.save_videos:
                writer = self.writers.get(p.camera_id)
                if writer is None:
                    writer = self._open_writer(p, image)
                    self.writers[p.camera_id] = writer
                writer.write(image)
        return results

    def run(self) -> None:
        if self.models is None:
            self.models = SharedModels(self.cfg)
        if self.cfg.save_events:
            self.history = EventLog(self.cfg.events_db, min_interval_seconds=self.cfg.event_min_interval_seconds)
        # A common replay epoch avoids drift from file decoding/open times.
        # Actual footage must still be pre-aligned to the same recorded event.
        replay_clock = ReplayClock.after(self.cfg.replay_start_delay_seconds)
        if self.history is not None:
            self.history.set_meta("replay_epoch", f"{replay_clock.wall_start:.6f}")
        threads = [threading.Thread(target=capture_source,
                                    args=(s, self.bus, self.stop, replay_clock),
                                    name=f"capture-{s.id}", daemon=True)
                   for s in self.cfg.sources]
        LOG.info("Starting %s cameras with one detector and one ReID model", len(threads))
        for t in threads:
            t.start()
        last_report = time.monotonic()
        camera_ids = [s.id for s in self.cfg.sources]
        try:
            while not self.stop.is_set():
                packets = self.bus.take(self.cfg.batch_size, self.cfg.batch_wait_ms / 1000)
                if packets:
                    self.process_batch(packets)
                if self.cfg.preview and self.frames_for_preview:
                    cv2.imshow("Unified Multi-Camera ReID (q=quit)",
                               preview_grid(self.frames_for_preview, camera_ids, self.cfg.preview_tile_width))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.stop.set()
                if time.monotonic() - last_report >= 10:
                    LOG.info("Processed frames: %s | dropped stale frames: %s | global IDs: %d",
                             dict(self.frame_counts), self.bus.dropped, len(self.associator.identities))
                    last_report = time.monotonic()
                if len(self.bus.finished) == len(camera_ids) and not self.bus.pending:
                    break
        except KeyboardInterrupt:
            LOG.info("Stopping on interrupt")
        finally:
            self.stop.set()
            for t in threads:
                t.join(timeout=3.5)
            for writer in self.writers.values():
                writer.release()
            if self.history is not None:
                self.history.close()
            if self.cfg.preview:
                cv2.destroyAllWindows()
            LOG.info("Finished. %d global IDs observed", len(self.associator.identities))
