"""Conservative global IDs for synchronized local tracker observations."""
from collections import Counter, defaultdict, deque
from itertools import combinations

import numpy as np


MATCH_PRIORITY = {"appearance": 0, "distant_floor": 1, "floor": 2}


class SynchronizedIDs:
    """Compare all camera observations before committing any new ID for a frame."""

    def __init__(self, overlap, *, window=12, threshold=.75, margin=.06, homographies=None,
                 floor_radius=.6):
        self.overlap = {frozenset(pair) for pair in overlap}
        self.window = window
        self.threshold = threshold
        self.margin = margin
        self.homographies = homographies or {}
        self.floor_radius = floor_radius
        self.samples = defaultdict(lambda: deque(maxlen=window))
        self.evidence = {}
        self.bindings = {}
        self.next_id = 1

    def _floor_point(self, key, track):
        usable_feet = track["crop"] in ("usable", "top_clipped") or track.get("distant_floor")
        if key[0] not in self.homographies or not usable_feet:
            return None
        x, _, right, bottom = track["bbox"]
        position = self.homographies[key[0]] @ np.array([(x + right) / 2, bottom, 1.])
        if np.all(np.isfinite(position)) and abs(position[2]) > 1e-8:
            return position[:2] / position[2]
        return None

    def _score(self, a, b, current):
        first, second = (self._floor_point(key, current[key]) for key in (a, b))
        distant_count = sum(bool(current[key].get("distant_floor")) for key in (a, b))
        if first is not None and second is not None and distant_count < 2:
            distance = float(np.linalg.norm(first - second))
            score = 1 - distance / (4 * self.floor_radius)
            if distant_count:
                return score, 1 - .25 / (4 * self.floor_radius), "distant_floor"
            return score, 0.75, "floor"
        if not self.samples[a] or not self.samples[b]:
            return None
        aa, bb = self.samples[a], self.samples[b]
        tests = np.stack([v for v, _ in aa]) @ np.stack([v for v, _ in bb]).T
        scores = np.concatenate((tests.max(axis=0), tests.max(axis=1)))
        strongest = np.sort(scores)[-min(5, len(scores)):]
        partial = all(state for _, state in aa) or all(state for _, state in bb)
        return float(strongest.mean()), self.threshold + (.03 if partial else 0), "appearance"

    def assign(self, tracks, model, *, partial=False):
        current = {(item["camera"], item["local_id"]): item for item in tracks}
        keys = sorted(current)
        results = {key: {k: v for k, v in current[key].items()
                         if k not in ("osnet", "light", "partial_osnet", "partial_light")}
                   for key in keys}
        for key, track in current.items():
            if self.window == 1:
                self.samples[key].clear()
            vector = track.get(model)
            clipped = False
            if vector is None and partial and track["crop"] == "top_clipped":
                vector = track.get(f"partial_{model}")
                clipped = True
            if vector is not None:
                self.samples[key].append((np.asarray(vector, dtype=np.float32), clipped))
            results[key].update(candidates=[], global_id=self.bindings.get(key),
                                reason="existing_local_track" if key in self.bindings else
                                "awaiting_cross_view_evidence")
        scored, alternatives = {}, defaultdict(list)
        for a, b in combinations(keys, 2):
            if frozenset((a[0], b[0])) not in self.overlap:
                continue
            item = self._score(a, b, current)
            if item is None:
                continue
            scored[a, b] = item
            score, _, method = item
            family = "appearance" if method == "appearance" else "floor"
            alternatives[a, b[0], family].append((score, b))
            alternatives[b, a[0], family].append((score, a))
        new_evidence, accepted = {}, []
        for (a, b), (score, threshold, method) in scored.items():
            family = "appearance" if method == "appearance" else "floor"
            margin = min((score - other for key, peer in ((a, b), (b, a))
                          for other, other_key in alternatives[key, peer[0], family]
                          if other_key != peer), default=1.)
            if score < threshold:
                reason = "below_threshold"
            elif margin < self.margin:
                reason = "ambiguous"
            else:
                pair = (a, b, method)
                streak = self.evidence.get(pair, 0) + 1
                required = 3 if method == "distant_floor" else 2
                new_evidence[pair] = min(streak, required)
                reason = "needs_more_floor_observations" if required == 3 else "needs_second_observation"
                if streak >= required:
                    accepted.append((MATCH_PRIORITY[method], score, a, b, method))
                    reason = "corroborated"
            for key, peer in ((a, b), (b, a)):
                results[key]["candidates"].append({"peer": peer, "score": round(score, 4),
                                                   "threshold": threshold, "method": method,
                                                   "reason": reason})
        self.evidence = new_evidence

        # A local tracker can reuse an ID after an occlusion. Require independent
        # floor support from two already-associated views to invalidate that binding.
        floor_support = defaultdict(lambda: defaultdict(set))
        for _, _, a, b, method in accepted:
            if method != "floor":
                continue
            for key, peer in ((a, b), (b, a)):
                if peer in self.bindings:
                    floor_support[key][self.bindings[peer]].add(peer[0])
        contradicted = []
        for key, support in floor_support.items():
            old = self.bindings.get(key)
            alternatives = [gid for gid, views in support.items() if len(views) >= 2]
            if old is not None and old not in support and len(alternatives) == 1:
                contradicted.append(key)
        for key in contradicted:
            self.bindings.pop(key)
            self.samples[key].clear()
            results[key].update(global_id=None, reason="local_binding_contradicted_by_floor")

        # Start from current observations of committed IDs; stale tracks never reserve a camera.
        active = defaultdict(set)
        for key in keys:
            if key in self.bindings:
                active[self.bindings[key]].add(key)
        blocked = {gid for gid, members in active.items()
                   if any(n > 1 for n in Counter(key[0] for key in members).values())}
        groups = {key: active[self.bindings[key]] if key in self.bindings else {key} for key in keys}
        for _, _, a, b, method in sorted(accepted, reverse=True):
            # Stale appearance history is never used after a geometric contradiction.
            if method != "floor" and (a in contradicted or b in contradicted):
                continue
            first, second = groups[a], groups[b]
            if first is second:
                continue
            combined = first | second
            existing = {self.bindings[key] for key in combined if key in self.bindings}
            conflicts = (len({key[0] for key in combined}) < len(combined)
                         or len(existing) > 1 or existing & blocked)
            if conflicts:
                for key, peer in ((a, b), (b, a)):
                    results[key]["candidates"].append({"peer": peer, "reason": "group_conflict"})
                continue
            if any(frozenset((x[0], y[0])) not in self.overlap for x, y in combinations(combined, 2)):
                continue
            gid = next(iter(existing)) if existing else self.next_id
            if not existing:
                self.next_id += 1
            for key in combined:
                groups[key] = combined
                if key not in self.bindings:
                    reason = f"matched_{method}" if method != "appearance" else (
                        "matched_tracklet" if self.window > 1 else "matched_frame")
                    results[key].update(global_id=gid, reason=reason)
                    self.bindings[key] = gid
        for row in results.values():
            if row["global_id"] in blocked:
                row.update(global_id=None, reason="concurrent_local_conflict")
        return list(results.values())
