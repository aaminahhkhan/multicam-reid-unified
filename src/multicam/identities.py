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


@dataclass(frozen=True)
class Association:
    global_id: Optional[int]
    status: str  # confirmed, pending, uncertain
    confidence: float = 0.0
    is_new: bool = False


class GlobalAssociator:
    """Single owner of all global identities; call from one processing thread."""
    def __init__(self, config: Settings):
        self.cfg = config
        self.next_gid = 1
        self.identities: dict[int, Identity] = {}
        self.track_to_gid: dict[tuple[str, int], int] = {}
        self.pending: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        self.pending_seen: dict[tuple[str, int], float] = {}
        self.track_conflicts: dict[tuple[str, int], int] = {}
        self.transitions: dict[tuple[str, str], Transition] = {
            (t.source, t.destination): t for t in config.transitions
        }
        self.events: list[tuple[str, str, int]] = []

    def _eligible(self, person: Identity, cam: str, tid: int, now: float) -> bool:
        # A global person cannot occupy two active local tracks in the same view.
        existing = person.current_tracks.get(cam)
        if (existing is not None and existing[0] != tid
                and abs(now - existing[1]) <= self.cfg.active_track_ttl_seconds):
            return False

        others = [(camera, ts) for camera, ts in person.last_seen.items() if camera != cam]
        if not others:
            return True
        if not self.transitions:
            # With unknown camera geometry, don't assume overlapping sightings
            # represent the same person merely because clothing matches.
            return not any(abs(now - ts) <= self.cfg.active_track_ttl_seconds
                           for _, ts in others)

        # The most recent previous camera must have a physically plausible route.
        previous_cam, previous_ts = max(others, key=lambda item: item[1])
        edge = self.transitions.get((previous_cam, cam))
        if edge is None:
            return False
        elapsed = now - previous_ts
        if edge.overlap:
            if not -self.cfg.active_track_ttl_seconds <= elapsed <= edge.max_seconds:
                return False
        elif not edge.min_seconds <= elapsed <= edge.max_seconds:
            return False

        # Crucial: a person cannot be visible at once in two NON-overlapping
        # cameras. Use the simultaneity window, NOT the longer local-track TTL:
        # a handoff after a 2-second walk should not be blocked merely because
        # the old camera kept the lost track alive for 3 seconds.
        for other_cam, (other_tid, last_time) in person.current_tracks.items():
            if other_cam == cam or abs(now - last_time) > self.cfg.simultaneous_window_seconds:
                continue
            overlap_edge = self.transitions.get((other_cam, cam))
            if overlap_edge is None or not overlap_edge.overlap:
                return False
        return True

    def _score(self, embedding: np.ndarray, person: Identity) -> float:
        if not person.templates:
            return -1.0
        vals = sorted((float(np.dot(embedding, item.vector)) for item in person.templates), reverse=True)
        return float(np.mean(vals[: min(3, len(vals))]))

    def _choose(self, embedding: np.ndarray, cam: str, tid: int, now: float) -> Association:
        candidates = []
        for person in self.identities.values():
            if person.last_seen and now - max(person.last_seen.values()) > self.cfg.gallery_ttl_seconds:
                continue
            if not self._eligible(person, cam, tid, now):
                continue
            score = self._score(embedding, person)
            threshold = (self.cfg.same_camera_threshold if cam in person.last_seen
                         else self.cfg.cross_camera_threshold)
            candidates.append((score, person.gid, threshold))
        # Thresholds vary for same-camera and cross-camera associations. Rank by
        # margin over each candidate's OWN threshold, not by raw cosine alone.
        accepted = sorted((c for c in candidates if c[0] >= c[2]),
                          key=lambda c: (c[0] - c[2], c[0]), reverse=True)
        if accepted:
            best, gid, _ = accepted[0]
            # An almost equally good alternative is an uncertain identity, not
            # a forced match. Include all eligible alternative gallery entries.
            competitor = max((sim for sim, other, _ in candidates if other != gid), default=-1.0)
            if competitor > best - self.cfg.ambiguity_margin:
                return Association(None, "uncertain", max(0.0, best))
            return Association(gid, "confirmed", best)
        if any(score >= threshold - self.cfg.uncertainty_band
               for score, _, threshold in candidates):
            return Association(None, "uncertain", max(0.0, max(s for s, _, _ in candidates)))
        return Association(None, "new", max(0.0, max((s for s, _, _ in candidates), default=0.0)), True)

    def observe(self, cam: str, tid: int, embedding: Optional[np.ndarray], now: float) -> Association:
        """Register a tracked person's clean appearance; no identity on low-evidence tracks."""
        key = (cam, int(tid))
        existing_gid = self.track_to_gid.get(key)
        if existing_gid is not None:
            person = self.identities[existing_gid]
            similarity = 0.0  # no new similarity measurement if no clean crop this frame
            if embedding is not None:
                try:
                    clean_vec = unit(embedding)
                    similarity = self._score(clean_vec, person)
                    if similarity < self.cfg.track_conflict_threshold:
                        count = self.track_conflicts.get(key, 0) + 1
                        self.track_conflicts[key] = count
                        if count >= self.cfg.track_conflict_patience:
                            # A local tracker can switch people at a crossing. Avoid
                            # silently presenting its OLD global ID for the new look.
                            self.track_to_gid.pop(key, None)
                            self.track_conflicts.pop(key, None)
                            if person.current_tracks.get(cam, (None,))[0] == tid:
                                person.current_tracks.pop(cam, None)
                            self.pending.pop(key, None)
                            self.pending_seen.pop(key, None)
                            return Association(None, "uncertain", max(0.0, similarity))
                    else:
                        self.track_conflicts.pop(key, None)
                        self._add_template(person, cam, clean_vec, now)
                except ValueError:
                    pass
            person.last_seen[cam] = max(now, person.last_seen.get(cam, now))
            person.current_tracks[cam] = (tid, max(now, person.current_tracks.get(cam, (tid, now))[1]))
            return Association(existing_gid, "confirmed", similarity)

        if embedding is None:
            return Association(None, "pending")
        try:
            vector = unit(embedding)
        except ValueError:
            return Association(None, "pending")
        previous = self.pending_seen.get(key)
        if (previous is not None and
                (now < previous - 0.15 or now - previous > self.cfg.active_track_ttl_seconds)):
            self.pending.pop(key, None)  # stale/reused local track: start fresh
        self.pending_seen[key] = now
        samples = self.pending[key]
        # Avoid an unbounded queue of uncertain observations.
        samples.append(vector)
        if len(samples) > max(12, self.cfg.min_confirm_samples * 3):
            del samples[:-max(12, self.cfg.min_confirm_samples * 3)]
        if len(samples) < self.cfg.min_confirm_samples:
            return Association(None, "pending")
        try:
            consensus = unit(np.mean(samples, axis=0))
        except ValueError:
            return Association(None, "uncertain")
        # Require several consistent appearances BEFORE creating or matching
        # a global ID. A partly occluded person can otherwise pollute the gallery.
        coherence = min(float(np.dot(v, consensus)) for v in samples)
        if coherence < self.cfg.min_consensus_similarity:
            return Association(None, "uncertain", max(0.0, coherence))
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
        self.pending_seen.pop(key, None)
        person.last_seen[cam] = max(now, person.last_seen.get(cam, now))
        person.current_tracks[cam] = (tid, now)
        self._add_template(person, cam, consensus, now, force=decision.is_new)
        return decision

    def _add_template(self, person: Identity, cam: str, vector: np.ndarray, now: float, force: bool = False) -> None:
        # Update only if consistent with existing gallery; prevent appearance drift.
        if person.templates and not force and self._score(vector, person) < self.cfg.template_update_min_similarity:
            return
        # Keep diversity, not 8 near-identical crops.
        same_cam = [t for t in person.templates if t.camera_id == cam]
        if same_cam and max(float(np.dot(vector, t.vector)) for t in same_cam) > 0.985:
            return
        person.templates.append(Template(vector.copy(), cam, now))
        if len(person.templates) > self.cfg.max_templates:
            # Preserve at least one template from each represented camera when possible.
            counts: dict[str, int] = defaultdict(int)
            for item in person.templates:
                counts[item.camera_id] += 1
            candidate = next((i for i, t in enumerate(person.templates) if counts[t.camera_id] > 1), 0)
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
                self.track_conflicts.pop(key, None)
        # Expire pending samples as well; keeping them across a long blind gap
        # can combine evidence from two distinct people reusing one local ID.
        for key, seen in list(self.pending_seen.items()):
            if now - seen > self.cfg.active_track_ttl_seconds:
                self.pending_seen.pop(key, None)
                self.pending.pop(key, None)

    def snapshot(self) -> dict[int, dict[str, float]]:
        return {gid: dict(item.last_seen) for gid, item in self.identities.items()}
