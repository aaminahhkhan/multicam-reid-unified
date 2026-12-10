"""Conservative global association: tracklet appearance + time + camera topology.

No automatic ID merging: an incorrect merge can permanently pollute the gallery.
Unknown results intentionally remain unassigned until enough evidence is collected.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .config import Settings, Transition


def unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError("Non-finite embedding")
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError("Zero embedding")
    return v / n


@dataclass
class Template:
    vector: np.ndarray
    camera_id: str
    timestamp: float


@dataclass
class Identity:
    gid: int
    templates: list[Template] = field(default_factory=list)
    last_seen: dict[str, float] = field(default_factory=dict)
    current_tracks: dict[str, tuple[int, float]] = field(default_factory=dict)
    geometry_verified: bool = False


@dataclass(frozen=True)
class Association:
    global_id: Optional[int]
    status: str  # confirmed, pending, uncertain
    confidence: float = 0.0
    is_new: bool = False


class GlobalAssociator:
    """Single owner of all global identities; call from one processing thread."""
    def __init__(self, config: Settings, calibrated_pair: tuple[str, str] | None = None):
        self.cfg = config
        self.calibrated_pair = frozenset(calibrated_pair or ())
        self.next_gid = 1
        self.identities: dict[int, Identity] = {}
        self.track_to_gid: dict[tuple[str, int], int] = {}
        self.pending: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        self.transitions: dict[tuple[str, str], Transition] = {
            (t.source, t.destination): t for t in config.transitions
        }
        self.events: list[tuple[str, str, int]] = []

    def _eligible(self, person: Identity, cam: str, tid: int, now: float) -> bool:
        existing = person.current_tracks.get(cam)
        if existing is not None and existing[0] != tid and abs(now - existing[1]) < self.cfg.active_track_ttl_seconds:
            return False
        if not self.transitions:
            # For unknown topology, conservatively assume views do NOT overlap.
            # Concurrent appearance matches in two different cameras are unsafe.
            other_live = [ts for camera, ts in person.last_seen.items() if camera != cam
                          and abs(now - ts) < self.cfg.active_track_ttl_seconds]
            return not other_live
        other = [(camera, ts) for camera, ts in person.last_seen.items() if camera != cam]
        if not other:
            return True
        previous_cam, previous_ts = max(other, key=lambda item: item[1])
        t = self.transitions.get((previous_cam, cam))
        if t is None:
            return False
        elapsed = now - previous_ts
        local_ts = person.last_seen.get(cam)
        if local_ts is not None and local_ts >= previous_ts:
            if frozenset((previous_cam, cam)) == self.calibrated_pair:
                return -self.cfg.active_track_ttl_seconds <= now - local_ts <= t.max_seconds
            return t.overlap or elapsed >= self.cfg.active_track_ttl_seconds
        if t.overlap:
            return -self.cfg.active_track_ttl_seconds <= elapsed <= t.max_seconds
        return t.min_seconds <= elapsed <= t.max_seconds

    def _requires_geometry(self, person: Identity, cam: str, now: float) -> bool:
        return any(
            frozenset((other, cam)) == self.calibrated_pair
            and abs(now - seen) < self.cfg.active_track_ttl_seconds
            for other, (_, seen) in person.current_tracks.items()
        )

    def _score(self, embedding: np.ndarray, person: Identity) -> float:
        if not person.templates:
            return -1.0
        def similarity_band(templates, sample_count=3):
            vals = sorted((float(np.dot(embedding, item.vector)) for item in templates), reverse=True)
            return float(np.mean(vals[:sample_count]))
        if not person.geometry_verified:
            return similarity_band(person.templates)
        # Opposite viewpoints are validated independently by geometry. An
        # incompatible side view should not dilute strong evidence in a
        # supported view, nor should an isolated template decide a handoff.
        views: dict[str, list[Template]] = defaultdict(list)
        for sample in person.templates:
            views[sample.camera_id].append(sample)
        supported = [similarity_band(v, 2) for v in views.values() if len(v) >= 2]
        return max([similarity_band(person.templates), *supported])

    def _threshold(self, person: Identity, cam: str) -> float:
        if person.last_seen:
            latest = max(person.last_seen, key=person.last_seen.__getitem__)
            transition = self.transitions.get((latest, cam))
            if transition is not None and transition.appearance_threshold is not None:
                return transition.appearance_threshold
        return (self.cfg.same_camera_threshold if cam in person.last_seen
                else self.cfg.cross_camera_threshold)

    def _choose(self, embedding: np.ndarray, cam: str, tid: int, now: float) -> Association:
        candidates = []
        for person in self.identities.values():
            if person.last_seen and now - max(person.last_seen.values()) > self.cfg.gallery_ttl_seconds:
                continue
            if self._eligible(person, cam, tid, now):
                candidates.append((self._score(embedding, person), person.gid))
        candidates.sort(reverse=True)
        best, gid = candidates[0] if candidates else (-1.0, -1)
        second = candidates[1][0] if len(candidates) > 1 else -1.0
        threshold = (self._threshold(self.identities[gid], cam) if gid > 0
                     else self.cfg.cross_camera_threshold)
        if best >= threshold:
            if self._requires_geometry(self.identities[gid], cam, now):
                return Association(None, "uncertain", best)
            if second > -1 and best - second < self.cfg.ambiguity_margin:
                return Association(None, "uncertain", best)
            return Association(gid, "confirmed", best)
        if best >= threshold - self.cfg.uncertainty_band:
            return Association(None, "uncertain", max(0.0, best))
        return Association(None, "new", max(0.0, best), is_new=True)

    def link_overlap(self, first, second, now: float, embeddings) -> None:
        """Only extend a known ID; never join two already-confirmed identities."""
        ga, gb = self.track_to_gid.get(first), self.track_to_gid.get(second)
        if (ga is None and gb is None) or (ga is not None and gb is not None and ga != gb):
            return
        for key, known in ((first, second), (second, first)):
            direction = self.transitions.get((known[0], key[0]))
            if direction is None or not direction.overlap:
                return
        gid = ga if ga is not None else gb
        person = self.identities[gid]
        for key in (first, second):
            camera, tid = key
            if key not in self.track_to_gid:
                if not self._eligible(person, camera, tid, now):
                    return
                self.track_to_gid[key] = gid
                self.pending.pop(key, None)
                person.last_seen[camera] = now
                person.current_tracks[camera] = (tid, now)
                person.geometry_verified = True
            # One clean reference from the spatially corroborated view can
            # bridge a large angle change without relaxing the global threshold.
            if key in embeddings and not any(t.camera_id == camera for t in person.templates):
                try:
                    self._add_template(person, camera, unit(embeddings[key]), now, force=True)
                except ValueError:
                    pass

    def observe(self, cam: str, tid: int, embedding: Optional[np.ndarray], now: float) -> Association:
        """Register a tracked person's clean appearance; no identity on low-evidence tracks."""
        key = (cam, int(tid))
        existing_gid = self.track_to_gid.get(key)
        if existing_gid is not None:
            person = self.identities[existing_gid]
            person.last_seen[cam] = max(now, person.last_seen.get(cam, now))
            person.current_tracks[cam] = (tid, now)
            if embedding is not None:
                try:
                    self._add_template(person, cam, unit(embedding), now)
                except ValueError:
                    pass
            return Association(existing_gid, "confirmed", 1.0)

        if embedding is None:
            return Association(None, "pending")
        try:
            vector = unit(embedding)
        except ValueError:
            return Association(None, "pending")
        samples = self.pending[key]
        # Avoid an unbounded queue of uncertain observations.
        samples.append(vector)
        if len(samples) > max(12, self.cfg.min_confirm_samples * 3):
            del samples[:-max(12, self.cfg.min_confirm_samples * 3)]
        if len(samples) < self.cfg.min_confirm_samples:
            return Association(None, "pending")
        consensus = unit(np.mean(samples, axis=0))
        decision = self._choose(consensus, cam, tid, now)
        if decision.status == "uncertain":
            return decision
        if decision.is_new:
            gid = self.next_gid
            self.next_gid += 1
            person = Identity(gid)
            self.identities[gid] = person
            decision = Association(gid, "confirmed", decision.confidence, True)
        else:
            gid = decision.global_id
            assert gid is not None
            person = self.identities[gid]

        self.track_to_gid[key] = gid
        self.pending.pop(key, None)
        person.last_seen[cam] = max(now, person.last_seen.get(cam, now))
        person.current_tracks[cam] = (tid, now)
        self._add_template(person, cam, consensus, now, force=decision.is_new)
        return decision

    def _add_template(self, person: Identity, cam: str, vector: np.ndarray, now: float, force: bool = False) -> None:
        # Update only if consistent with existing gallery; prevent appearance drift.
        same_cam = [t for t in person.templates if t.camera_id == cam]
        if person.templates and not force:
            if person.geometry_verified and same_cam:
                scores = sorted((float(np.dot(vector, t.vector)) for t in same_cam), reverse=True)
                score = float(np.mean(scores[:3]))
            else:
                score = self._score(vector, person)
            if score < self.cfg.template_update_min_similarity:
                return
        # Keep diversity, not 8 near-identical crops.
        if same_cam and max(float(np.dot(vector, t.vector)) for t in same_cam) > 0.985:
            return
        person.templates.append(Template(vector.copy(), cam, now))
        if len(person.templates) > self.cfg.max_templates:
            # Preserve at least one template from each represented camera when possible.
            counts: dict[str, int] = defaultdict(int)
            for item in person.templates:
                counts[item.camera_id] += 1
            # Keep two corroborating samples per verified view when the budget
            # allows it. Evicting the second sample also disables view scoring.
            keep = 2 if person.geometry_verified else 1
            candidate = next((i for i, t in enumerate(person.templates)
                              if counts[t.camera_id] > keep), None)
            if candidate is None:
                candidate = next((i for i, t in enumerate(person.templates)
                                  if counts[t.camera_id] > 1), 0)
            person.templates.pop(candidate)

    def forget_stale_tracks(self, now: float) -> None:
        # Drop local mapping after inactivity, but keep global gallery until its TTL.
        for person in self.identities.values():
            for camera, (tid, seen) in list(person.current_tracks.items()):
                if now - seen > self.cfg.active_track_ttl_seconds:
                    person.current_tracks.pop(camera, None)
        for key, gid in list(self.track_to_gid.items()):
            person = self.identities[gid]
            if key[0] not in person.current_tracks or person.current_tracks[key[0]][0] != key[1]:
                self.track_to_gid.pop(key, None)
        # Pending tracks still require fresh evidence (bounded by observed frame count).

    def snapshot(self) -> dict[int, dict[str, float]]:
        return {gid: dict(item.last_seen) for gid, item in self.identities.items()}
