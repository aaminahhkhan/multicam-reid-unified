"""Cross-camera identity consistency metrics from consented hand-labeled tracklets.

This reports pairwise cross-camera false merges and false splits. It is not
HOTA/IDF1; those need fully labeled frame-level identity/box data.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import csv
from pathlib import Path
import sqlite3


def evaluate_tracks(db_path: str | Path, labels_csv: str | Path) -> dict:
    truth: dict[tuple[str, int], str] = {}
    with open(labels_csv, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"camera_id", "local_id", "person_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Labels must contain camera_id, local_id and person_id")
        for item in reader:
            key = (item["camera_id"].strip(), int(item["local_id"]))
            name = item["person_id"].strip()
            if not name:
                raise ValueError("person_id is required for every labeled local track")
            if key in truth and truth[key] != name:
                raise ValueError(f"Conflicting annotations for {key}")
            truth[key] = name
    if not truth:
        raise ValueError("No tracks in the labels CSV")

    assignments: dict[tuple[str, int], list[int]] = defaultdict(list)
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("""SELECT camera_id, local_id, global_id
                               FROM observations ORDER BY timestamp, id""")
        for cam, local_id, gid in rows:
            if gid is not None:
                assignments[(str(cam), int(local_id))].append(int(gid))

    predicted = {}
    switched_tracks = 0
    for key in truth:
        ids = assignments.get(key, [])
        predicted[key] = Counter(ids).most_common(1)[0][0] if ids else None
        if len(set(ids)) > 1:
            switched_tracks += 1

    tp = fp = tn = fn = 0
    for a, b in combinations(truth, 2):
        if a[0] == b[0]:
            continue  # This tool specifically measures CROSS-camera association.
        actually_same = truth[a] == truth[b]
        predicted_same = predicted[a] is not None and predicted[a] == predicted[b]
        if actually_same and predicted_same:
            tp += 1
        elif actually_same:
            fn += 1
        elif predicted_same:
            fp += 1
        else:
            tn += 1

    return {
        "labeled_tracks": len(truth),
        "tracks_without_global_id": sum(v is None for v in predicted.values()),
        "tracks_with_multiple_reported_ids": switched_tracks,
        "cross_camera_pairs": tp + fp + tn + fn,
        "true_positive_same_person_pairs": tp,
        "false_merge_pairs": fp,
        "false_split_pairs": fn,
        "true_negative_different_person_pairs": tn,
        "pairwise_precision": (tp / (tp + fp)) if tp + fp else None,
        "pairwise_recall": (tp / (tp + fn)) if tp + fn else None,
    }
