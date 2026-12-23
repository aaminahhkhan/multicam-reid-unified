"""Joint cross-camera IDs for new scenes that have no floor calibration.

The synchronized matcher (synchronized_ids.py) needs a clear margin in a single
frame before it links two views. In footage where people dress alike, or one
camera has very different light, that margin rarely appears, so most people stay
"pending". This matcher keeps the same safety rules but decides differently:

* Joint assignment: each pair of cameras is solved one-to-one (Hungarian
  method), so a person can only claim one partner in the other view.
* Evidence over time: a small but steady margin is added up across frames.
  A link is made only when the summed evidence clearly beats every rival link.
* Everyone gets an ID: a track that is seen clearly for long enough gets its
  own ID even before another view confirms it, and is first compared with
  people who left that camera earlier (re-entry).
* Safe merging: two IDs are joined only when strong joint evidence says so and
  the two IDs were never seen in the same camera at the same moment.
* "Not there" is an option: a person is often hidden in the other view (behind a
  pillar, out of frame, missed by the detector). A link must beat that option,
  so a pair with no rival still needs a clearly high score (`absent`).
* Regrouping: a person who leaves and comes back, or whose local track restarts,
  may get a second ID. IDs that were never seen together, whose stored crops agree
  strongly, and that look clearly more alike than anyone known to be a different
  person, are joined again (`regroup`).

The joint assignment, "everyone gets an ID", and the "never seen together"
merge rule follow the live tracker in the team's Person-tracking project
(live_tracker.py). Here they are combined with evidence accumulation and the
conflict checks of the synchronized matcher.
"""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .synchronized_ids import SynchronizedIDs


class JointIDs(SynchronizedIDs):
    def __init__(self, overlap, *, window=12, floor=.55, evidence=.30, min_hits=3,
                 decay=.95, margin=.03, solo_after=6, gallery_threshold=.80,
                 gallery_margin=.06, merge_evidence=None, switch_margin=.15, homographies=None,
                 floor_radius=.6, absent=.68, regroup=.83, regroup_margin=.04,
                 regroup_every=5, regroup_min=6):
        super().__init__(overlap, window=window, threshold=floor, margin=margin,
                         homographies=homographies, floor_radius=floor_radius)
        self.floor = floor
        # A person is often missing from the other view (hidden behind a pillar,
        # out of frame or not detected). A link must beat that "not there" option,
        # not only the other people, so a lone pair needs a clearly high score.
        self.absent = max(floor, absent)
        self.required = evidence
        self.regroup = regroup
        self.regroup_margin = regroup_margin
        self.regroup_every = regroup_every
        self.regroup_min = regroup_min
        self.frames_seen = 0
        self.min_hits = min_hits
        self.decay = decay
        self.solo_after = solo_after
        self.gallery_threshold = gallery_threshold
        self.gallery_margin = gallery_margin
        self.merge_evidence = evidence if merge_evidence is None else merge_evidence
        self.switch_margin = switch_margin
        self.doubts = defaultdict(int)        # track -> frames that fit another ID better
        self.history = defaultdict(lambda: deque(maxlen=24))  # track -> its own trusted crops
        self.support = defaultdict(float)     # (a, b) -> summed joint margin
        self.hits = defaultdict(int)          # (a, b) -> frames matched jointly
        self.clear_frames = defaultdict(int)  # track -> frames with a usable crop
        self.gallery = defaultdict(lambda: deque(maxlen=24))  # gid -> (track, vector)
        self.together = set()                 # gid pairs seen in one camera at once
        self.redirect = {}

    def resolve(self, gid):
        while gid in self.redirect:
            gid = self.redirect[gid]
        return gid

    def _pair_scores(self, first, second, current):
        scores = np.full((len(first), len(second)), -np.inf)
        for i, a in enumerate(first):
            for j, b in enumerate(second):
                item = self._score(a, b, current)
                if item is not None and item[0] >= self.floor:
                    scores[i, j] = item[0]
        return scores

    def _joint_margins(self, scores):
        """Matched pairs of a one-to-one assignment, each with its margin over rivals."""
        finite = np.where(np.isfinite(scores), scores, -10.)
        rows, cols = linear_sum_assignment(-finite)
        found = []
        for i, j in zip(rows, cols):
            if not np.isfinite(scores[i, j]):
                continue
            rivals = [v for k, v in enumerate(scores[i]) if k != j and np.isfinite(v)]
            rivals += [v for k, v in enumerate(scores[:, j]) if k != i and np.isfinite(v)]
            found.append((i, j, scores[i, j] - max(rivals + [self.absent])))
        return found

    def _gallery_match(self, key, vectors, active):
        best, second, gid = -1., -1., None
        for candidate, items in self.gallery.items():
            if candidate in self.redirect or candidate in active:
                continue
            values = sorted((float(np.max(vectors @ v)) for _, v in items), reverse=True)
            score = float(np.mean(values[:3]))
            if score > best:
                best, second, gid = score, best, candidate
            elif score > second:
                second = score
        if best >= self.gallery_threshold and best - second >= self.gallery_margin:
            return gid
        return None

    def _gallery_score(self, gid, vector, exclude):
        values = sorted((float(vector @ v) for owner, v in self.gallery.get(gid, ())
                         if owner != exclude), reverse=True)
        return float(np.mean(values[:3])) if values else None

    def _changed_person(self, key, vector):
        """A local tracker can hand one person's box to another. If clear views stop
        looking like this track's own earlier crops and keep fitting a different
        known ID better, drop the binding so the track is matched again from
        scratch (the label check in live_tracker.py does the same job)."""
        own_gid = self.resolve(self.bindings[key])
        past = self.history[key]
        if len(past) >= 3:
            values = sorted((float(vector @ v) for v in past), reverse=True)
            own = float(np.mean(values[:3]))
        else:
            # Too few clear crops of its own yet (e.g. it was clipped at the frame
            # edge): compare with how this ID looks in the other cameras instead.
            own = self._gallery_score(own_gid, vector, key)
            if own is None:
                return False
        others = [score for gid in list(self.gallery) if gid != own_gid and gid not in self.redirect
                  for score in [self._gallery_score(gid, vector, key)] if score is not None]
        if others and max(others) - own >= self.switch_margin:
            self.doubts[key] += 1
        else:
            self.doubts[key] = 0
        if self.doubts[key] < 3:
            return False
        self._unbind(key)
        self.samples[key].clear()
        self.samples[key].append((vector, False))
        self.clear_frames[key] = 1
        return True

    def _fit(self, key, gid):
        clean = [v for v, clipped in self.samples[key] if not clipped]
        others = [v for owner, v in self.gallery.get(gid, ()) if owner[0] != key[0]]
        if not clean or not others:
            return -1.
        return float(np.mean(np.max(np.stack(clean) @ np.stack(others).T, axis=1)))

    def _unbind(self, key):
        self.bindings.pop(key, None)
        self.history[key].clear()
        self.doubts[key] = 0
        self.clear_frames[key] = 0
        for pair in [p for p in self.support if key in p]:
            self.support.pop(pair)
            self.hits.pop(pair, None)

    def _gallery_similarity(self, first, second):
        """Median best-match score between the stored crops of two IDs (both ways).
        The median ignores a few lucky crop pairs, so look-alikes score lower than
        two IDs that really hold the same person."""
        a = np.stack([v for _, v in self.gallery[first]])
        b = np.stack([v for _, v in self.gallery[second]])
        tests = a @ b.T
        return float(np.median(np.concatenate((tests.max(axis=1), tests.max(axis=0)))))

    def _regroup(self):
        """Join IDs that are one person who left and came back (or whose local
        track restarted). Two IDs are joined only when they were never seen in one
        camera at the same moment, their stored crops agree strongly, and each
        looks clearly more like the other than like anyone known to be a
        different person."""
        alive = sorted(g for g, items in self.gallery.items()
                       if g not in self.redirect and len(items) >= self.regroup_min)
        if len(alive) < 2:
            return
        cache = {}

        def similarity(x, y):
            pair = (min(x, y), max(x, y))
            if pair not in cache:
                cache[pair] = self._gallery_similarity(*pair)
            return cache[pair]

        def different(x):
            return {y for pair in self.together if x in pair for y in pair if y != x}

        candidates = []
        for x, y in combinations(alive, 2):
            if (x, y) in self.together:
                continue
            score = similarity(x, y)
            if score < self.regroup:
                continue
            rivals = [similarity(x, z) for z in different(y) if z in alive and z != x]
            rivals += [similarity(y, z) for z in different(x) if z in alive and z != y]
            if score - max(rivals, default=-1.) >= self.regroup_margin:
                candidates.append((score, x, y))
        for _, x, y in sorted(candidates, reverse=True):
            x, y = self.resolve(x), self.resolve(y)
            if x == y or tuple(sorted((x, y))) in self.together:
                continue
            self._merge(x, y)

    def _merge(self, keep, drop):
        keep, drop = sorted((keep, drop))
        self.redirect[drop] = keep
        for key, gid in self.bindings.items():
            if gid == drop:
                self.bindings[key] = keep
        self.gallery[keep].extend(self.gallery.pop(drop, ()))
        self.together = {tuple(sorted((keep if x == drop else x, keep if y == drop else y)))
                         for x, y in self.together}
        return keep

    def assign(self, tracks, model, *, partial=False):
        current = {(item["camera"], item["local_id"]): item for item in tracks}
        keys = sorted(current)
        results = {key: {k: v for k, v in current[key].items()
                         if k not in ("osnet", "light", "partial_osnet", "partial_light")}
                   for key in keys}
        for key, track in current.items():
            vector = track.get(model)
            clipped = False
            if vector is None and partial and track["crop"] == "top_clipped":
                vector, clipped = track.get(f"partial_{model}"), True
            results[key].update(candidates=[], global_id=None, reason="awaiting_cross_view_evidence")
            if vector is None:
                continue
            vector = np.asarray(vector, dtype=np.float32)
            self.samples[key].append((vector, clipped))
            if clipped:
                continue
            self.clear_frames[key] += 1
            if key not in self.bindings:
                continue
            if self._changed_person(key, vector):
                results[key]["reason"] = "local_track_changed_person"
            elif not self.doubts[key]:
                self.gallery[self.resolve(self.bindings[key])].append((key, vector))
                self.history[key].append(vector)
                results[key]["trusted"] = True

        # Joint, one-to-one evidence for every overlapping pair of cameras.
        cameras = sorted({key[0] for key in keys})
        matched_now = set()
        for ca, cb in combinations(cameras, 2):
            if frozenset((ca, cb)) not in self.overlap:
                continue
            first = [k for k in keys if k[0] == ca]
            second = [k for k in keys if k[0] == cb]
            for i, j, margin in self._joint_margins(self._pair_scores(first, second, current)):
                pair = (first[i], second[j])
                matched_now.add(pair)
                self.support[pair] = max(0., self.support[pair] * self.decay + margin)
                self.hits[pair] += margin > 0
        for pair in list(self.support):
            if pair not in matched_now:
                self.support[pair] *= self.decay
                if pair[0] not in current and pair[1] not in current:
                    self.support.pop(pair)
                    self.hits.pop(pair, None)

        accepted = []
        for (a, b), value in self.support.items():
            if a not in current or b not in current or self.hits[a, b] < self.min_hits:
                continue
            # Rivals: a with someone else in b's camera, or b with someone else in a's camera.
            rival = max((v for (x, y), v in self.support.items()
                         if (x == a and y != b and y[0] == b[0])
                         or (y == b and x != a and x[0] == a[0])), default=0.)
            if value - rival >= self.required:
                accepted.append((value - rival, a, b))
                for key, peer in ((a, b), (b, a)):
                    results[key]["candidates"].append(
                        {"peer": peer, "evidence": round(value, 4), "rival": round(rival, 4),
                         "reason": "corroborated"})

        def active_ids(exclude=None):
            used = defaultdict(set)
            for key in keys:
                if key in self.bindings and key != exclude:
                    used[key[0]].add(self.resolve(self.bindings[key]))
            return used

        for strength, a, b in sorted(accepted, reverse=True):
            ga, gb = (self.resolve(self.bindings[k]) if k in self.bindings else None for k in (a, b))
            if ga is not None and ga == gb:
                continue
            if ga is not None and gb is not None:
                pair = tuple(sorted((ga, gb)))
                if pair in self.together or strength < self.merge_evidence:
                    for key, peer in ((a, b), (b, a)):
                        results[key]["candidates"].append({"peer": peer, "reason": "group_conflict"})
                    continue
                self._merge(ga, gb)
                for key in (a, b):
                    results[key]["reason"] = "merged_ids"
                continue
            gid = ga if ga is not None else gb
            unbound = b if ga is not None else a
            if gid is None:
                gid = self.next_id
                self.next_id += 1
                unbound = None
                for key in (a, b):
                    self.bindings[key] = gid
                    results[key]["reason"] = "matched_jointly"
                continue
            if gid in active_ids()[unbound[0]]:
                results[unbound]["candidates"].append({"peer": a if unbound == b else b,
                                                       "reason": "group_conflict"})
                continue
            self.bindings[unbound] = gid
            results[unbound]["reason"] = "matched_jointly"

        # Everyone seen clearly for long enough gets an ID (re-entry first, else new).
        for key in keys:
            if key in self.bindings or self.clear_frames[key] < self.solo_after:
                continue
            busy = active_ids(key)[key[0]]
            clean = [v for v, clipped in self.samples[key] if not clipped]
            gid = self._gallery_match(key, np.stack(clean), busy) if clean else None
            if gid is None:
                gid = self.next_id
                self.next_id += 1
                results[key]["reason"] = "new_identity"
            else:
                results[key]["reason"] = "matched_gallery"
            self.bindings[key] = gid
            for vector in clean:
                self.gallery[gid].append((key, vector))

        # Two IDs in one camera at the same moment are two different people.
        per_camera = active_ids()
        for ids in per_camera.values():
            for x, y in combinations(sorted(ids), 2):
                self.together.add((x, y))
        self.frames_seen += 1
        if self.regroup_every and self.frames_seen % self.regroup_every == 0:
            self._regroup()
            per_camera = active_ids()
        for key in keys:
            if key in self.bindings:
                gid = self.resolve(self.bindings[key])
                self.bindings[key] = gid
                results[key].update(global_id=gid, doubted=self.doubts.get(key, 0) > 0)
                if results[key]["reason"] == "awaiting_cross_view_evidence":
                    results[key]["reason"] = "existing_local_track"
        for camera, ids in per_camera.items():
            seen = defaultdict(list)
            for key in keys:
                if key[0] == camera and results[key]["global_id"] is not None:
                    seen[results[key]["global_id"]].append(key)
            for gid, members in seen.items():
                if len(members) < 2:
                    continue
                # Two boxes in one camera cannot be one person. Keep the track whose
                # crops fit that ID's views from other cameras clearly better.
                fits = sorted(((self._fit(key, gid), key) for key in members), reverse=True)
                keep = fits[0][1] if fits[0][0] - fits[1][0] >= self.margin else None
                for _, key in fits:
                    if key == keep:
                        continue
                    self._unbind(key)
                    results[key].update(global_id=None, reason="concurrent_local_conflict")
        return list(results.values())
