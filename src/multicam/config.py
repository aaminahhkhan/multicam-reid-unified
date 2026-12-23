"""Validated configuration for mixed video and live camera sources."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal
import yaml

SourceKind = Literal["file", "rtsp", "http_stream", "webcam", "snapshot"]


@dataclass(frozen=True)
class Source:
    id: str
    kind: SourceKind
    uri: str | int
    fps: float = 8.0
    loop: bool = False
    offset_seconds: float = 0.0
    trim_start_seconds: float = 0.0  # skip this much video before the shared replay time zero


@dataclass(frozen=True)
class Transition:
    """Allowed movement from one camera to another; overlap permits simultaneous visibility."""
    source: str
    destination: str
    min_seconds: float = 0.0
    max_seconds: float = 900.0
    overlap: bool = False
    appearance_threshold: float | None = None


@dataclass(frozen=True)
class Settings:
    sources: tuple[Source, ...]
    transitions: tuple[Transition, ...] = ()
    detector_weights: str = "yolo11n.pt"
    detector_device: str = "cpu"
    detector_imgsz: int = 640
    detection_conf: float = 0.2
    batch_size: int = 8
    batch_wait_ms: int = 50
    reid_checkpoint: str = "models/osnet_person_reid.pth"
    reid_architecture: str = "osnet_ain_x1_0"
    reid_device: str = "cpu"
    reid_every_n_frames: int = 3
    reid_min_crop_height: int = 64
    reid_min_crop_width: int = 28
    min_confirm_samples: int = 3
    min_consensus_similarity: float = 0.82  # agreement among samples before assigning an ID
    track_conflict_threshold: float = 0.50  # suspect switched identity on sustained mismatch
    track_conflict_patience: int = 3
    cross_camera_threshold: float = 0.75
    same_camera_threshold: float = 0.78
    ambiguity_margin: float = 0.08
    uncertainty_band: float = 0.05
    template_update_min_similarity: float = 0.70
    active_track_ttl_seconds: float = 3.0
    simultaneous_window_seconds: float = 0.75  # recent sightings are treated as simultaneous
    max_templates: int = 8
    gallery_ttl_seconds: float = 7200.0
    save_events: bool = True
    events_db: str = "outputs/events.db"
    event_min_interval_seconds: float = 2.0
    output_dir: str = "outputs"
    save_videos: bool = False
    preview: bool = True
    preview_tile_width: int = 400
    replay_start_delay_seconds: float = 1.0  # allow file decoders to open before shared time zero

    def validate(self) -> None:
        if not 1 <= len(self.sources) <= 8:
            raise ValueError("Configure between 1 and 8 sources")
        ids = [s.id for s in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("Every camera id must be unique")
        if any(not isinstance(i, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", i) is None for i in ids):
            raise ValueError("Camera IDs must be alphanumeric, underscores or hyphens (max 32)")
        for src in self.sources:
            if src.kind not in {"file", "rtsp", "http_stream", "webcam", "snapshot"}:
                raise ValueError(f"Unsupported source kind: {src.kind}")
            if src.fps <= 0 or src.fps > 120:
                raise ValueError(f"Invalid fps for {src.id}")
            if not -86400 <= src.offset_seconds <= 86400:
                raise ValueError(f"Invalid offset_seconds for {src.id}")
            if src.trim_start_seconds < 0 or src.trim_start_seconds > 86400:
                raise ValueError(f"Invalid trim_start_seconds for {src.id}")
            if src.kind != "file" and src.trim_start_seconds:
                raise ValueError(f"trim_start_seconds is supported only for file sources ({src.id})")
            if src.kind == "webcam" and not isinstance(src.uri, int):
                raise ValueError(f"Webcam {src.id} uri must be an integer index")
            if src.kind != "webcam" and not isinstance(src.uri, str):
                raise ValueError(f"Source {src.id} uri must be a string")
        for t in self.transitions:
            if t.source not in ids or t.destination not in ids or t.source == t.destination:
                raise ValueError(f"Unknown/invalid transition: {t.source} -> {t.destination}")
            if t.min_seconds < 0 or t.max_seconds < t.min_seconds:
                raise ValueError("Transition time ranges must be nonnegative and ordered")
            if t.appearance_threshold is not None and not 0 < t.appearance_threshold <= 1:
                raise ValueError("Transition appearance threshold must be in (0, 1]")
        if not 1 <= self.batch_size <= 8:
            raise ValueError("batch_size must be between 1 and 8")
        if self.reid_every_n_frames < 1 or self.min_confirm_samples < 1:
            raise ValueError("ReID frequency and sample count must be positive")
        if self.max_templates < 1 or self.active_track_ttl_seconds < 0:
            raise ValueError("Invalid identity retention values")
        if self.simultaneous_window_seconds < 0:
            raise ValueError("simultaneous_window_seconds must be nonnegative")
        if self.gallery_ttl_seconds <= 0:
            raise ValueError("gallery_ttl_seconds must be positive")
        if not 0 < self.track_conflict_threshold <= 1 or self.track_conflict_patience < 1:
            raise ValueError("Invalid track_conflict_threshold / track_conflict_patience")
        if not 0 < self.min_consensus_similarity <= 1:
            raise ValueError("min_consensus_similarity must be in (0, 1]")
        if not 0 <= self.replay_start_delay_seconds <= 30:
            raise ValueError("replay_start_delay_seconds must be between 0 and 30")
        for name in ("cross_camera_threshold", "same_camera_threshold", "template_update_min_similarity"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.ambiguity_margin < 0 or self.uncertainty_band < 0:
            raise ValueError("Uncertainty parameters must not be negative")


def load_settings(path: str | Path) -> Settings:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("Expected a YAML object")
    allowed = set(Settings.__dataclass_fields__)
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"Unknown configuration options: {sorted(extra)}")
    sources = []
    for entry in raw.get("sources", []):
        src = Source(**entry)
        if src.kind == "file":
            uri = Path(str(src.uri))
            if not uri.is_absolute():
                uri = path.parent / uri
            src = Source(**{**src.__dict__, "uri": str(uri.resolve())})
        sources.append(src)
    transitions = tuple(Transition(**t) for t in raw.get("transitions", []))
    other = {k: v for k, v in raw.items() if k not in {"sources", "transitions"}}
    if "reid_checkpoint" in other:
        cp = Path(str(other["reid_checkpoint"]))
        other["reid_checkpoint"] = str((path.parent / cp).resolve() if not cp.is_absolute() else cp)
    if "detector_weights" in other:
        wp = Path(str(other["detector_weights"]))
        if wp.suffix in {".pt", ".onnx", ".engine"} and (path.parent / wp).is_file():
            other["detector_weights"] = str((path.parent / wp).resolve())
    for k in ("output_dir", "events_db"):
        if k in other:
            p = Path(str(other[k]))
            other[k] = str((path.parent / p).resolve() if not p.is_absolute() else p)
    settings = Settings(sources=tuple(sources), transitions=transitions, **other)
    settings.validate()
    return settings
