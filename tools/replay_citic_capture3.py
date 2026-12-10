"""Headless, synchronized three-camera Capture 3 replay and offline reconciliation."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import subprocess
import tempfile

import cv2
import numpy as np

from citic_browser import hall_calibration
from multicam.config import Settings, Source
from multicam.inference import CameraTracker, LocalObservation, SharedModels, usable_crop
from multicam.sources import Packet

ROOT = Path(__file__).resolve().parents[1]
FPS, STEP, COUNT = 25, 2, 4094
FRAMES = range(0, COUNT, STEP)
OVERLAP = frozenset(("Hall", "HallSide"))
# Ground footprints from the CITIC NodeHallWide and NodeHallSeg map configuration.
HALL_FOOTPRINTS = {
    "Hall": [
        (29.936, 12.632), (24.0, 13.3894),
        (24.0805, 7.5352), (22.3826, 5.4602),
        (27.3229, 5.4571), (27.3229, 0.0682),
        (30.3157, 0.1079), (30.3157, 11.71),
    ],
    "HallSide": [
        (29.03, 7.2), (30.0, 9.0),
        (30.0, 13.1821), (29.0074, 13.1482),
        (29.0074, 15.6), (27.323, 15.6),
        (27.323, 13.1228), (26.4, 13.5503),
        (24.0, 13.5503), (26.4, 9.0),
    ],
}
SAME_THRESHOLD = .79
CROSS_THRESHOLD = .74
MAX_GAP = 10
HALL_REACQUISITION_SECONDS = 8
PASSAGE_REACQUISITION_SECONDS = 30
HANDOFF_MIN_SECONDS, HANDOFF_MAX_SECONDS = 3, 120


def read_frames(files, stack):
    captures = {camera: cv2.VideoCapture(str(path)) for camera, path in files.items()}
    for camera, capture in captures.items():
        stack.callback(capture.release)
        expected = COUNT + (files[camera].name == "PC.mp4")
        if (not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > .01
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != expected):
            raise ValueError(f"Unexpected source format for {files[camera]}")
    for index in range(COUNT):
        frames = {}
        for camera, capture in captures.items():
            if not capture.grab():
                raise RuntimeError(f"{camera} ended at source frame {index}")
            if index % STEP == 0:
                ok, frames[camera] = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"{camera} failed to decode source frame {index}")
        if frames:
            yield index, frames


class GeometryLinks:
    def __init__(self):
        self.pairs = defaultdict(int)

    def link_overlap(self, first, second, now, embeddings):
        self.pairs[first, second] += 1


def save_cache(path, data):
    with path.with_suffix(".tmp").open("wb") as stream:
        pickle.dump(data, stream)
    path.with_suffix(".tmp").replace(path)


def collect(files, detector, checkpoint, progress_path, fingerprint):
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    settings = Settings(
        sources=tuple(Source(camera, "file", str(path), fps=FPS / STEP)
                      for camera, path in files.items()),
        detector_weights=str(detector), reid_checkpoint=str(checkpoint), detector_imgsz=480,
    )
    models = SharedModels(settings)
    trackers = {camera: CameraTracker(round(FPS / STEP)) for camera in files}
    pair, overlap = hall_calibration()
    geometry = GeometryLinks()
    boxes, features = defaultdict(dict), defaultdict(list)
    completed = -1
    if progress_path.is_file():
        with progress_path.open("rb") as stream:
            saved_fingerprint, state = pickle.load(stream)
        if saved_fingerprint == fingerprint:
            completed, boxes, features, geometry.pairs, overlap, saved_trackers = state
            for camera, tracker in trackers.items():
                vars(tracker.tracker).update(saved_trackers[camera])
            print(f"Resuming after source frame {completed}", flush=True)
    with ExitStack() as stack:
        for index, frames in read_frames(files, stack):
            if index <= completed:
                continue
            detections = models.detect(list(frames.values()))
            observed, crops, keys = [], [], []
            for (camera, frame), detected in zip(frames.items(), detections, strict=True):
                tracks = trackers[camera].update(detected)
                observed.append((Packet(camera, frame, index / FPS, index // STEP, FPS / STEP),
                                 tracks))
                for track in tracks:
                    key = (camera, track.local_id)
                    boxes[key][index] = track
                    if index // STEP % settings.reid_every_n_frames:
                        continue
                    crop = usable_crop(frame, track, tracks, settings.reid_min_crop_height,
                                       settings.reid_min_crop_width)
                    if crop is not None:
                        crops.append(crop)
                        keys.append(key)
            overlap.update(observed, pair, {}, geometry)
            for key, embedding in zip(keys, models.embeddings(crops), strict=True):
                features[key].append(embedding)
            if index % 250 == 0 or index == FRAMES[-1]:
                state = (index, boxes, features, geometry.pairs, overlap,
                         {camera: vars(tracker.tracker) for camera, tracker in trackers.items()})
                save_cache(progress_path, (fingerprint, state))
                print(f"Inference {index}/{COUNT} source frames", flush=True)
    return dict(boxes), dict(features), dict(geometry.pairs)


def compatible(a, b, boxes, geometry):
    first, second = boxes[a], boxes[b]
    gap = max(min(first), min(second)) - min(max(first), max(second))
    if a[0] == b[0]:
        return gap > 0
    if frozenset((a[0], b[0])) == OVERLAP:
        return gap > 0 or (a, b) in geometry or (b, a) in geometry
    return gap > 0


def appearance_allowed(a, b, boxes):
    first, second = boxes[a], boxes[b]
    gap = (max(min(first), min(second)) - min(max(first), max(second))) / FPS
    if a[0] == b[0]:
        horizon = (HALL_REACQUISITION_SECONDS if a[0] in OVERLAP
                   else PASSAGE_REACQUISITION_SECONDS)
        return 0 < gap <= horizon
    if frozenset((a[0], b[0])) == OVERLAP:
        return 0 < gap <= HALL_REACQUISITION_SECONDS
    return HANDOFF_MIN_SECONDS <= gap <= HANDOFF_MAX_SECONDS


def reject_off_floor_tracks(boxes):
    """Reject window and wall tracks whose feet stay beyond the Hall floor footprint."""
    (first, second), overlap = hall_calibration()
    calibration = {first: overlap.camera_a[0], second: overlap.camera_b[0]}
    footprints = {camera: np.asarray(points, dtype=np.float32)
                  for camera, points in HALL_FOOTPRINTS.items()}
    rejected = {}
    for (camera, tid), observations in boxes.items():
        if camera not in calibration or len(observations) < 3:
            continue
        distances = []
        for track in observations.values():
            x, _, right, bottom = track.bbox
            ground = calibration[camera] @ [(x + right) / 2, bottom, 1.]
            if np.isfinite(ground).all() and abs(ground[2]) > 1e-8:
                point = tuple(ground[:2] / ground[2])
                distances.append(cv2.pointPolygonTest(footprints[camera], point, True))
        if len(distances) >= 3 and max(distances) < -.4:
            rejected[camera, tid] = (len(distances), round(max(distances), 3))
    return rejected


def edge_overlap_links(boxes):
    """Recover partial Hall views from repeated, unambiguous floor agreement."""
    (first, second), overlap = hall_calibration()
    by_frame = defaultdict(lambda: defaultdict(list))
    for (camera, tid), observations in boxes.items():
        if camera not in OVERLAP:
            continue
        matrix, width, height = overlap.camera_a if camera == first else overlap.camera_b
        for index, track in observations.items():
            if track is None:
                continue
            x, _, right, bottom = track.bbox
            if track.confidence < .45 or bottom >= height - 2:
                continue
            projected = matrix @ [(x + right) / 2, bottom, 1.]
            if not np.isfinite(projected).all() or abs(projected[2]) < 1e-8:
                continue
            clipped = x <= 1 or right >= width - 1
            by_frame[index][camera].append((tid, projected[:2] / projected[2], clipped))
    links, recent = defaultdict(int), {}
    for index, views in sorted(by_frame.items()):
        pairs = [(a, b, float(np.linalg.norm(p - q)), ca != cb)
                 for a, p, ca in views[first] for b, q, cb in views[second]]
        for a, b, distance, one_clipped in pairs:
            if not one_clipped or distance > .45:
                continue
            if any((a == x or b == y) and (a, b) != (x, y) and other < distance + .35
                   for x, y, other, _ in pairs):
                continue
            key = ((first, a), (second, b))
            previous, hits = recent.get(key, (-100, 0))
            hits = hits + 1 if index - previous <= 6 else 1
            recent[key] = index, hits
            if hits >= 3:
                links[key] += 1
    return links


def reconcile(boxes, features, geometry):
    edge_geometry = edge_overlap_links(boxes)
    keys = sorted(boxes, key=lambda key: (min(boxes[key]), key))
    groups = {key: {key} for key in keys}
    decisions = []

    def join(a, b, method, score):
        left, right = groups[a], groups[b]
        if left is right:
            return
        if all(compatible(x, y, boxes, geometry | edge_geometry) for x in left for y in right):
            merged = left | right
            for key in merged:
                groups[key] = merged
            decisions.append((a, b, method, score))

    for (a, b), support in sorted(geometry.items(), key=lambda item: (-item[1], item[0])):
        join(a, b, "geometry", support)
    for (a, b), support in sorted(edge_geometry.items(), key=lambda item: (-item[1], item[0])):
        join(a, b, "edge-geometry", support)

    candidates = []
    vectors = {key: np.asarray(samples, dtype=np.float32)
               for key, samples in features.items() if samples}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a not in vectors or b not in vectors or not appearance_allowed(a, b, boxes):
                continue
            similarities = (vectors[a] @ vectors[b].T).ravel()
            if len(similarities) < 5:
                continue
            score = float(np.partition(similarities, -5)[-5:].mean())
            threshold = SAME_THRESHOLD if a[0] == b[0] else CROSS_THRESHOLD
            if score >= threshold:
                candidates.append((score, a, b))
    for score, a, b in sorted(candidates, reverse=True):
        join(a, b, "appearance", score)
    ids = {}
    for key in keys:
        if key not in ids:
            gid = max(ids.values(), default=0) + 1
            ids.update(dict.fromkeys(groups[key], gid))
    return ids, decisions


def timeline(boxes, ids):
    rows = defaultdict(list)
    for (camera, tid), track in boxes.items():
        gid = ids[camera, tid]
        indices = sorted(track)
        for index in indices:
            rows[index, camera].append((track[index], gid, "detected"))
        for left, right in zip(indices, indices[1:]):
            if not STEP < right - left <= STEP * MAX_GAP:
                continue
            start = np.asarray(track[left].bbox)
            end = np.asarray(track[right].bbox)
            for index in range(left + STEP, right, STEP):
                bbox = tuple(start + (end - start) * ((index - left) / (right - left)))
                rows[index, camera].append((LocalObservation(tid, bbox, 0.), gid, "interpolated"))
    return rows


def audit(rows, reference):
    results = []
    with reference.open(newline="") as stream:
        for point in csv.DictReader(stream):
            # Round to nearest grid point, choosing the earlier frame on a tie.
            hundredths = int(round(float(point["seconds"]) * 100))
            index = min(FRAMES[-1], (hundredths + 3) // 8 * STEP)
            camera = point["camera"]
            x, y = float(point["x"]), float(point["y"])
            hits = []
            for track, gid, status in rows[index, camera]:
                left, top, right, bottom = track.bbox
                if left <= x <= right and top <= y <= bottom:
                    hits.append((track.local_id, gid, status))
            results.append(({**point, "analyzed_seconds": f"{index / FPS:.2f}"}, hits))
    claims = defaultdict(int)
    for point, hits in results:
        for tid, _, _ in hits:
            claims[point["analyzed_seconds"], point["camera"], tid] += 1

    people, identities = defaultdict(set), defaultdict(set)
    report = []
    for point, hits in results:
        tid, gid, status = "", "", "missed"
        if len(hits) > 1 or any(claims[point["analyzed_seconds"], point["camera"], hit[0]] > 1
                                for hit in hits):
            status = "ambiguous"
        elif hits:
            tid, number, status = hits[0]
            if number is None:
                status = "unassigned"
            else:
                gid = f"G{number:04d}"
                people[point["volunteer"]].add(gid)
                identities[gid].add(point["volunteer"])
        report.append({**point, "local_id": tid, "global_id": gid, "status": status})
    splits = {person: sorted(gids) for person, gids in people.items() if len(gids) > 1}
    merges = {gid: sorted(persons) for gid, persons in identities.items() if len(persons) > 1}
    passed = (bool(report) and all(point["global_id"] for point in report)
              and not splits and not merges)
    return report, splits, merges, passed


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_videos(stage, files, rows):
    with ExitStack() as stack:
        writers = {}
        for index, frames in read_frames(files, stack):
            for camera, image in frames.items():
                if camera not in writers:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(str(stage / f"{files[camera].stem}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), FPS / STEP, (w, h))
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open video writer for {camera}")
                    writers[camera] = writer
                for track, gid, status in rows[index, camera]:
                    x, y, r, b = map(int, track.bbox)
                    color = (0, 185, 240) if status == "interpolated" else (80, 230, 95)
                    label = f"G{gid:04d}" + (" (interp.)" if status == "interpolated" else "")
                    cv2.rectangle(image, (x, y), (r, b), color, 2)
                    cv2.putText(image, label, (x, max(y - 6, 17)), cv2.FONT_HERSHEY_SIMPLEX,
                                .65, color, 2, cv2.LINE_AA)
                cv2.putText(image, f"{files[camera].stem} | {index / FPS:.2f} s", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
                writers[camera].write(image)
    combined = stage / "three-camera.mp4"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-filter_complex_threads", "2"]
    for file in files.values():
        command.extend(("-threads", "1", "-i", str(stage / file.name)))
    panels = (
        f"[{index}:v]scale=640:480:force_original_aspect_ratio=decrease,"
        f"pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1[panel{index}]"
        for index in range(3)
    )
    stack = "[panel0][panel1][panel2]hstack=inputs=3:shortest=1[combined]"
    command.extend(("-filter_complex", ";".join((*panels, stack)), "-map", "[combined]",
                    "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                    "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(combined)))
    subprocess.run(command, check=True)
    counts = {}
    for path in (*(stage / file.name for file in files.values()), combined):
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", str(path),
             "-map", "0:v:0", "-progress", "pipe:1", "-f", "null", "-"],
            check=True, capture_output=True, text=True,
        )
        count = int([line.split("=")[1] for line in result.stdout.splitlines()
                     if line.startswith("frame=")][-1])
        if count != len(FRAMES):
            raise RuntimeError(f"{path.name} decoded {count} frames, expected {len(FRAMES)}")
        counts[path.name] = count
    return counts


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collection_fingerprint(fingerprints):
    collection_code = "\n".join(inspect.getsource(obj) for obj in (
        read_frames, collect, GeometryLinks, CameraTracker, SharedModels, Settings, usable_crop,
        hall_calibration,
    ))
    collection_hash = hashlib.sha256(f"{FPS},{STEP},{COUNT}\n{collection_code}".encode()).hexdigest()
    return {**fingerprints, "collection_sha256": collection_hash}


def main():
    global COUNT, FRAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("passage", choices=["PF", "PC"])
    parser.add_argument("--capture", choices=[1, 3], type=int, default=3)
    parser.add_argument("--workspace", type=Path, default=ROOT / "outputs/capture3")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--refine-pc", action="store_true",
                        help="Run the calibrated far-passage detection pass for PC")
    args = parser.parse_args()
    if args.refine_pc and args.passage != "PC":
        parser.error("--refine-pc requires PC")
    root = args.workspace
    files = {camera: root / "data" / name for camera, name in
             (("Hall", "HallWide.mp4"), ("HallSide", "HallSeg.mp4"),
              ("Passage", f"{args.passage}.mp4"))}
    if args.capture == 1:
        if args.passage != "PF":
            parser.error("Capture 1 validation uses PF")
        source = cv2.VideoCapture(str(files["Hall"]))
        try:
            COUNT = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            source.release()
        if COUNT <= 0:
            raise ValueError("Capture 1 HallWide input is missing or unreadable")
        FRAMES = range(0, COUNT, STEP)
    detector = root / "weights/yolo11n.pt"
    checkpoint = root / "weights/osnet-msmt17.pth"
    diagnostics = root / "diagnostics" / args.passage
    diagnostics.mkdir(parents=True, exist_ok=True)
    cache = root / f"{args.passage}-tracklets.pkl"
    assets = (*files.values(), detector, checkpoint)
    fingerprints = {path.name: sha256_file(path) for path in assets}
    cache_fingerprint = collection_fingerprint(fingerprints)
    fingerprints[Path(__file__).name] = sha256_file(Path(__file__))
    if cache.exists():
        with cache.open("rb") as stream:
            saved, observations = pickle.load(stream)
    else:
        saved = None
    if saved != cache_fingerprint:
        progress = cache.with_name(f"{cache.stem}-partial.pkl")
        observations = collect(files, detector, checkpoint, progress, cache_fingerprint)
        if any(sha256_file(path) != fingerprints[path.name] for path in assets):
            raise RuntimeError("A source recording or model changed during inference")
        save_cache(cache, (cache_fingerprint, observations))
        progress.unlink(missing_ok=True)
    if args.collect_only:
        return
    boxes, features, geometry = observations
    if args.refine_pc:
        from citic_pc_refinement import refine_passage, PC_CROP

        calibration = root / "data/calibration/NodePC.json"
        fingerprints[calibration.name] = sha256_file(calibration)
        fingerprints["citic_pc_refinement.py"] = sha256_file(
            Path(__file__).with_name("citic_pc_refinement.py"))
        refined_cache = root / "PC-refined-tracklets.pkl"
        refinement_fingerprint = {
            **cache_fingerprint, "calibration_sha256": fingerprints[calibration.name],
            "refinement_sha256": fingerprints["citic_pc_refinement.py"],
        }
        refined = None
        if refined_cache.is_file():
            with refined_cache.open("rb") as stream:
                saved, result = pickle.load(stream)
            if saved == refinement_fingerprint:
                refined = result
        if refined is None:
            with ExitStack() as stack:
                refined = refine_passage(read_frames(files, stack), boxes, detector, checkpoint,
                                         calibration, FPS / STEP)
            if any(sha256_file(path) != fingerprints[path.name] for path in assets):
                raise RuntimeError("A source recording or model changed during refinement")
            save_cache(refined_cache, (refinement_fingerprint, refined))
        new_boxes, new_features = refined
        boxes = {**{key: rows for key, rows in boxes.items() if key[0] != "Passage"}, **new_boxes}
        features = {**{key: rows for key, rows in features.items() if key[0] != "Passage"},
                    **new_features}
    rejected = reject_off_floor_tracks(boxes)
    boxes = {key: observations for key, observations in boxes.items() if key not in rejected}
    geometry = {pair: count for pair, count in geometry.items() if all(key in boxes for key in pair)}
    ids, decisions = reconcile(boxes, features, geometry)
    rows = timeline(boxes, ids)
    reference_name = ("citic-capture1-reference.csv" if args.capture == 1
                      else f"citic-capture3-{args.passage.lower()}-reference.csv")
    reference = ROOT / "reports" / reference_name
    report, splits, merges, passed = audit(rows, reference)
    write_csv(diagnostics / "identity-timeline.csv",
              ("seconds", "camera", "local_id", "global_id", "status", "confidence",
               "left", "top", "right", "bottom"),
              ((f"{index / FPS:.2f}", camera, track.local_id, gid, status, track.confidence,
                *track.bbox) for (index, camera), items in sorted(rows.items())
               for track, gid, status in items))
    write_csv(diagnostics / "checkpoint-audit.csv", report[0], (point.values() for point in report))
    write_csv(diagnostics / "association.csv", ("track_a", "track_b", "method", "score"), decisions)
    write_csv(diagnostics / "off-floor-tracks.csv",
              ("camera", "local_id", "observations", "closest_floor_distance_m"),
              ((*key, *values) for key, values in sorted(rejected.items())))
    manifest = {
        "mode": "offline dataset replay", "capture": args.capture, "passage": args.passage,
        "source_frames": {p.name: COUNT + (p.name == "PC.mp4") for p in files.values()},
        "shared_source_frames": COUNT, "ignored_trailing_pc_frames": int(args.passage == "PC"),
        "source_fps": FPS, "sample_step": STEP, "analyzed_fps": FPS / STEP,
        "analyzed_frames_per_camera": len(FRAMES), "source_start_frame": 0,
        "detector_imgsz": 480, "sha256": fingerprints,
        "checkpoint_reference": str(reference.relative_to(ROOT)),
        "checkpoint_reference_sha256": sha256_file(reference),
        "tracker": "independent Supervision ByteTrack per camera",
        "detector_source": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "reid_source": "https://drive.google.com/file/d/1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal/view",
        "reid_architecture": "osnet_ain_x1_0 trained on MSMT17 (combineall=True)",
        "same_camera_threshold": SAME_THRESHOLD, "cross_camera_threshold": CROSS_THRESHOLD,
        "hall_reacquisition_seconds": HALL_REACQUISITION_SECONDS,
        "passage_reacquisition_seconds": PASSAGE_REACQUISITION_SECONDS,
        "cross_camera_seconds": [HANDOFF_MIN_SECONDS, HANDOFF_MAX_SECONDS],
        "calibrated_overlap": sorted(OVERLAP),
        "rejected_off_floor_tracks": len(rejected),
        "interpolation_max_gap_seconds": STEP * MAX_GAP / FPS,
        "checkpoints": len(report), "splits": splits, "false_merges": merges,
        "checkpoint_counts": {status: sum(p["status"] == status for p in report)
                              for status in ("detected", "interpolated", "missed",
                                             "unassigned", "ambiguous")},
        "identity_pass": passed,
    }
    if args.refine_pc:
        manifest["pc_far_passage_detection_crop_xyxy"] = PC_CROP
    (diagnostics / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)
    destination = root / "passing" / args.passage
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=root) as temp:
        stage = Path(temp) / args.passage
        stage.mkdir()
        manifest["decoded_export_frames"] = write_videos(stage, files, rows)
        if any(sha256_file(path) != fingerprints[path.name] for path in files.values()):
            raise RuntimeError("A source recording changed during export")
        for name in ("identity-timeline.csv", "checkpoint-audit.csv", "association.csv", "off-floor-tracks.csv"):
            (stage / name).write_bytes((diagnostics / name).read_bytes())
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(destination)
    print(f"Verified exports: {destination}", flush=True)


if __name__ == "__main__":
    main()
