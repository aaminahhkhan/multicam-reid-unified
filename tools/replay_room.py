"""CPU replay of synchronized room footage with separate local and global tracking."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
from itertools import combinations, permutations
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from multicam.config import Settings, Transition
from multicam.identities import GlobalAssociator
from multicam.inference import LocalObservation, SharedModels, reason_for_crop
from multicam.joint_ids import JointIDs
from multicam.synchronized_ids import SynchronizedIDs

CAMERAS = ("1", "2", "3", "4")
FPS = 25  # replaced by the shared source frame rate in main()
SIZE = (640, 360)


def shared_fps(paths):
    """All views must share one frame rate (phones drift by a few thousandths)."""
    rates = []
    for path in paths:
        cap = cv2.VideoCapture(str(path))
        rates.append(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
    if not all(0 < rate <= 120 for rate in rates) or max(rates) - min(rates) > .05:
        raise ValueError(f"Views need one shared, readable frame rate: {rates}")
    return round(sum(rates) / len(rates), 3)


def frames(paths, stack, start, stop=None):
    captures = [cv2.VideoCapture(str(path)) for path in paths]
    counts = []
    for source, cap in zip(paths, captures, strict=True):
        stack.callback(cap.release)
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > .05:
            raise ValueError(f"Expected a readable {FPS:g} FPS source: {source}")
        counts.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Cannot seek {source} to frame {start}")
    if min(counts) <= start:
        raise ValueError("Start frame is beyond the shared recording")
    if max(counts) != min(counts):
        print(f"Using shared frame count {min(counts)} from {counts}", flush=True)
    for index in range(start, min(min(counts), stop) if stop is not None else min(counts)):
        images = []
        for source, cap in zip(paths, captures, strict=True):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {index}: {source}")
            images.append(image)
        yield index, images


class TracedAssociator(GlobalAssociator):
    def _choose(self, embedding, person_camera, tid, now):
        self.scores = []
        for gid, identity in self.identities.items():
            eligible = self._eligible(identity, person_camera, tid, now)
            self.scores.append({"id": gid, "eligible": eligible,
                                "score": round(self._score(embedding, identity), 4),
                                "threshold": self._threshold(identity, person_camera)})
        return super()._choose(embedding, person_camera, tid, now)

    def assign(self, observations, now):
        for row, embedding in observations:
            self.scores = []
            key = (row["camera"], row["local_id"])
            known = key in self.track_to_gid
            decision = self.observe(*key, embedding, now)
            reason = ("existing_local_track" if known else "new_identity" if decision.is_new
                      else "appearance_match" if decision.global_id else
                      "ambiguous_or_borderline" if decision.status == "uncertain" else
                      "crop_unusable" if embedding is None else "insufficient_crops")
            row.update(global_id=decision.global_id, reason=reason, candidates=self.scores)


def distant_floor_eligible(row, size, detections):
    if row["crop"] != "too_small":
        return False
    x, y, right, bottom = row["bbox"]
    width, height = size
    if not (right - x >= 8 and bottom - y >= 28 and x >= 2
            and right < width - 2 and bottom < height - 3):
        return False
    foot = (x + right) / 2
    for box in detections:
        left, top, other_right, other_bottom = box
        if box != row["bbox"] and left <= foot <= other_right and top < bottom <= other_bottom + 4:
            return False
    return True


def collect(paths, cameras, settings, args):
    import torch
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from torchreid.reid.utils import FeatureExtractor

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = SharedModels(settings)
    alternative = (FeatureExtractor(model_name="mobilenetv2_x1_0",
                                    model_path=str(args.light_weights), device="cpu", verbose=False)
                   if args.light_weights else None)
    trackers = [DeepSort(embedder=None, n_init=2, max_age=20) for _ in cameras]
    clock, lightweight_seconds = 0., 0.
    osnet_crop_seconds, crop_count = 0., 0
    records = []
    with ExitStack() as stack:
        for index, images in frames(paths, stack, args.start_frame, args.stop_frame):
            if (index - args.start_frame) % args.step and index != 549:
                continue
            start = time.perf_counter()
            detections = model.detect(images)
            crops, lengths = [], []
            for image, found in zip(images, detections, strict=True):
                lengths.append(len(found))
                height, width = image.shape[:2]
                for detection in found:
                    x, y, r, b = map(int, detection.bbox)
                    crop = image[max(0, y):min(b, height), max(0, x):min(r, width)]
                    crops.append(crop if crop.size else np.zeros((16, 16, 3), dtype=np.uint8))
            tick = time.perf_counter()
            vectors = model.embeddings(crops)
            osnet_crop_seconds += time.perf_counter() - tick
            crop_count += len(crops)
            tick = time.perf_counter()
            light = []
            if alternative and crops:
                values = alternative([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]).detach().cpu().numpy()
                light = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
            measured_extra = time.perf_counter() - tick
            lightweight_seconds += measured_extra
            rows = []
            offset = 0
            for camera, image, tracker, found, size in zip(cameras, images, trackers,
                                                           detections, lengths, strict=True):
                local = []
                for i, item in enumerate(found):
                    x, y, r, b = item.bbox
                    local.append(([x, y, r - x, b - y], item.confidence, "person"))
                peers = [LocalObservation(i, item.bbox, item.confidence)
                         for i, item in enumerate(found)]
                tracked = tracker.update_tracks(local, embeds=vectors[offset:offset + size],
                                                others=list(range(size)))
                for track in tracked:
                    if not track.is_confirmed() or track.time_since_update:
                        continue
                    det_index = track.get_det_supplementary()
                    if det_index is None:
                        continue
                    obs = peers[det_index]
                    reason = reason_for_crop(image, obs, peers, settings)
                    rows.append({"camera": camera, "local_id": int(track.track_id),
                                 "bbox": list(obs.bbox), "crop": reason,
                                 "osnet": vectors[offset + det_index].tolist() if reason == "usable" else None,
                                 "light": light[offset + det_index].tolist()
                                 if len(light) and reason == "usable" else None,
                                 "partial_osnet": vectors[offset + det_index].tolist()
                                 if reason == "top_clipped" else None,
                                 "partial_light": light[offset + det_index].tolist()
                                 if len(light) and reason == "top_clipped" else None})
                offset += size
            clock += time.perf_counter() - start - measured_extra
            records.append({"frame": index, "tracks": rows,
                            "detections": {c: [list(d.bbox) for d in df]
                                           for c, df in zip(cameras, detections, strict=True)}})
            if len(records) % 50 == 0:
                print(f"Collected {len(records)} synchronized frames through {index}", flush=True)
    return records, {"pipeline_seconds": clock, "osnet_seconds": osnet_crop_seconds,
                     "light_seconds": lightweight_seconds, "crops": crop_count}


def replay_baseline(records, settings, reverse=False):
    matcher = TracedAssociator(settings)
    result = []
    for frame in records:
        rows = [{k: v for k, v in track.items() if k not in ("osnet", "light", "partial_osnet", "partial_light")}
                for track in frame["tracks"]]
        observations = list(zip(rows, (np.asarray(t["osnet"], dtype=np.float32)
                                       if t["osnet"] is not None else None
                                       for t in frame["tracks"]), strict=True))
        matcher.assign(observations[::-1] if reverse else observations, frame["frame"] / FPS)
        result.append({**frame, "tracks": rows})
    return result


def inside(box, point):
    x, y, r, b = box
    return x <= point[0] <= r and y <= point[1] <= b


def evaluate(records, labels):
    index = {sample["frame"]: sample for sample in records}
    audit, previous_local, previous_global = [], {}, {}
    person_ids, id_people, local_people = defaultdict(set), defaultdict(set), defaultdict(set)
    claims = Counter()
    for label in labels:
        sample = index.get(int(label["frame"]))
        if sample is not None:
            point = (float(label["x"]), float(label["y"]))
            for row in sample["tracks"]:
                if row["camera"] == label["camera"] and inside(row["bbox"], point):
                    claims[int(label["frame"]), row["camera"], row["local_id"]] += 1
    counts = defaultdict(int, dict(labels=0, detection_misses=0, track_misses=0,
                                   ambiguous=0, pending=0, local_switches=0, global_switches=0))
    for label in labels:
        number, camera, person = int(label["frame"]), label["camera"], label["person"]
        if number not in index:
            continue
        sample = index[number]
        point = (float(label["x"]), float(label["y"]))
        direct = any(inside(box, point) for box in sample["detections"][camera])
        hits = [row for row in sample["tracks"] if row["camera"] == camera and inside(row["bbox"], point)]
        counts["labels"] += 1
        counts["detection_misses"] += not direct
        status = "assigned"
        if not hits:
            status = "track_misses"
        elif len(hits) > 1 or any(claims[number, camera, row["local_id"]] > 1 for row in hits):
            status = "ambiguous"
        if status != "assigned":
            counts[status] += 1
            audit.append({**label, "status": status, "local_id": None, "global_id": None})
            continue
        hit = hits[0]
        gid, lid = hit["global_id"], hit["local_id"]
        key = (person, camera)
        counts["local_switches"] += key in previous_local and lid != previous_local[key]
        previous_local[key] = lid
        local_people[camera, lid].add(person)
        if gid is None:
            counts["pending"] += 1
            status = "pending"
        else:
            counts["global_switches"] += key in previous_global and gid != previous_global[key]
            previous_global[key] = gid
            person_ids[person].add(gid)
            id_people[gid].add(person)
        audit.append({**label, "status": status, "local_id": lid, "global_id": gid})
    assigned = sum(row["status"] in ("assigned", "pending") for row in audit)
    return {**counts, "pending_rate": counts["pending"] / assigned if assigned else None,
            "false_splits": sum(max(0, len(ids) - 1) for ids in person_ids.values()),
            "false_merges": sum(len(people) > 1 for people in id_people.values()),
            "reused_local_ids": sum(len(people) > 1 for people in local_people.values())}, audit


def render(paths, cameras, records, target, start, stop):
    indexed = {sample["frame"]: sample["tracks"] for sample in records}
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1280x720", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(target)]
    count = 0
    with ExitStack() as stack, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        active = {}
        for index, images in frames(paths, stack, start, stop):
            if index in indexed:
                active = indexed[index]
            tiles = []
            for camera, image in zip(cameras, images, strict=True):
                h, w = image.shape[:2]
                header = 30
                scale = min(SIZE[0] / w, (SIZE[1] - header) / h)
                tw, th = round(w * scale), round(h * scale)
                ox = (SIZE[0] - tw) // 2
                oy = header + (SIZE[1] - header - th) // 2
                tile = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
                tile[oy:oy + th, ox:ox + tw] = cv2.resize(image, (tw, th))
                for row in active:
                    if row["camera"] != camera:
                        continue
                    x, y, r, b = (round(value * scale) + shift for value, shift in
                                  zip(row["bbox"], (ox, oy, ox, oy), strict=True))
                    color = (65, 235, 105) if row["global_id"] else (0, 210, 255)
                    label = f"G{row['global_id']}" if row["global_id"] else f"L{row['local_id']}?"
                    cv2.rectangle(tile, (x, y), (r, b), color, 2)
                    (label_width, label_height), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, .56, 1)
                    label_x = min(max(x, 2), SIZE[0] - label_width - 7)
                    label_y = max(header + label_height + 5, y - 4)
                    cv2.rectangle(tile, (label_x - 2, label_y - label_height - 3),
                                  (label_x + label_width + 4, label_y + 3), (14, 14, 14), -1)
                    cv2.putText(tile, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                                .56, color, 1, cv2.LINE_AA)
                cv2.putText(tile, f"Cam {camera} | frame {index}", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(tile)
            while len(tiles) < 4:
                tiles.append(np.zeros_like(tiles[0]))
            encoder.stdin.write(np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:]))).tobytes())
            count += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg export failed")
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(target)],
                           check=True, capture_output=True, text=True)
    if int(probe.stdout.strip()) != count:
        raise RuntimeError("Export frame count mismatch")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(target), "-f", "null", "-"],
                   check=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path("four_camera_test/videos"))
    parser.add_argument("--layout", type=Path, help="Optional JSON camera files and overlap pairs")
    parser.add_argument("--calibration", type=Path, help="Optional JSON map of camera to pixel-to-floor 3x3 matrices")
    parser.add_argument("--distant-floor", action="store_true",
                        help="Benchmark stricter floor-only matches for small boxes")
    parser.add_argument("--stop-frame", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", default="yolo11n.pt")
    parser.add_argument("--osnet", type=Path, required=True)
    parser.add_argument("--light-weights", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=480,
                        help="Detector input size (larger finds small or far people, but is slower)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--export-mode", default=None)
    args = parser.parse_args()
    if args.imgsz < 320 or args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32 and at least 320")
    if args.step < 1 or args.start_frame < 0 or args.threads < 1:
        parser.error("Invalid frame or CPU settings")
    if not args.osnet.is_file() or (args.light_weights and not args.light_weights.is_file()):
        parser.error("Provide the pretrained person-ReID checkpoint files")
    if args.stop_frame is not None and args.stop_frame <= args.start_frame:
        parser.error("--stop-frame must be after --start-frame")
    layout = json.loads(args.layout.read_text()) if args.layout else {}
    file_by_camera = layout.get("files", {c: f"camera_{c}.mp4" for c in CAMERAS})
    cameras = tuple(file_by_camera)
    if not 2 <= len(cameras) <= 4:
        parser.error("Layout needs between two and four views")
    paths = [args.videos / file_by_camera[c] for c in cameras]
    global FPS
    FPS = shared_fps(paths)
    overlap = layout.get("overlap", list(combinations(cameras, 2)))
    for pair in overlap:
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(cameras):
            parser.error("Invalid overlap pair")
    homographies = {}
    if args.calibration:
        for camera, values in json.loads(args.calibration.read_text()).items():
            matrix = np.asarray(values, dtype=float)
            if (camera not in cameras or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or abs(np.linalg.det(matrix)) < 1e-10):
                parser.error(f"Invalid homography for camera {camera}")
            homographies[camera] = matrix
    if args.distant_floor and not homographies:
        parser.error("--distant-floor requires --calibration")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = Settings(sources=(), detector_weights=args.detector, detector_imgsz=args.imgsz,
                        batch_size=4, reid_checkpoint=str(args.osnet),
                        transitions=tuple(Transition(a, b, overlap=True) for pair in overlap
                                          for a, b in permutations(pair, 2))
                        + tuple(Transition(**route) for route in layout.get("transitions", [])))
    cache = args.output / "observations.json"
    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    fingerprint = {"sources": {p.name: digest(p) for p in paths},
                   "osnet": digest(args.osnet), "light": digest(args.light_weights)
                   if args.light_weights else None, "detector": digest(args.detector)
                   if Path(args.detector).exists() else args.detector,
                   "start": args.start_frame, "stop": args.stop_frame, "step": args.step, "threads": args.threads,
                   "imgsz": args.imgsz,
                   "observation_version": 2}
    payload = json.loads(cache.read_text()) if cache.is_file() else {}
    if payload.get("fingerprint") == fingerprint:
        records, timing = payload["records"], payload["timing"]
    else:
        records, timing = collect(paths, cameras, settings, args)
        temporary = cache.with_suffix(".tmp")
        temporary.write_text(json.dumps({"fingerprint": fingerprint, "records": records, "timing": timing}))
        temporary.replace(cache)
    floor_preparation_seconds = 0.
    if args.distant_floor:
        sizes = {}
        for camera, path in zip(cameras, paths, strict=True):
            video = cv2.VideoCapture(str(path))
            sizes[camera] = (video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            video.release()
        tick = time.perf_counter()
        for sample in records:
            for row in sample["tracks"]:
                camera = row["camera"]
                if camera in homographies and distant_floor_eligible(
                        row, sizes[camera], sample["detections"][camera]):
                    row["distant_floor"] = True
        floor_preparation_seconds = time.perf_counter() - tick
    labels = []
    if args.labels:
        with args.labels.open(newline="") as file:
            labels = list(csv.DictReader(file))
    report = {}
    modes = [("baseline", False, 0, "osnet", False), ("baseline_reversed", True, 0, "osnet", False),
             ("synchronized", False, 1, "osnet", False),
             ("tracklets", False, 12, "osnet", False),
             ("tracklets_partial", False, 12, "osnet", True),
             ("tracklets_partial_reversed", True, 12, "osnet", True),
             ("joint", False, 12, "osnet", True),
             ("joint_reversed", True, 12, "osnet", True)]
    if args.light_weights:
        modes.append(("tracklets_mobilenet", False, 12, "light", True))
    if homographies:
        modes.extend((("calibrated", False, 12, "osnet", True),
                      ("calibrated_reversed", True, 12, "osnet", True)))
        if args.light_weights:
            modes.append(("calibrated_mobilenet", False, 12, "light", True))
    selected = args.export_mode or ("calibrated" if homographies else "tracklets_partial")
    if selected not in {m[0] for m in modes}:
        parser.error(f"Unknown export mode: {selected}")
    for name, reverse, window, model, partial in modes:
        tick = time.perf_counter()
        if not window:
            assignments = replay_baseline(records, settings, reverse)
        else:
            kind = JointIDs if name.startswith("joint") else SynchronizedIDs
            matcher = kind(
                overlap, window=window, homographies=homographies if name.startswith("calibrated") else None)
            assignments = [{**frame, "tracks": matcher.assign(
                frame["tracks"][::-1] if reverse else frame["tracks"], model, partial=partial)}
                for frame in records]
        elapsed = time.perf_counter() - tick
        if name.startswith("calibrated"):
            elapsed += floor_preparation_seconds
        scores, labels_audit = evaluate(assignments, labels)
        pipeline = timing["pipeline_seconds"] + (timing["light_seconds"] if model == "light" else 0)
        report[name] = {**scores, "cpu_camera_fps": len(records)*len(cameras)/(pipeline + elapsed),
                        "association_seconds": elapsed, "frame_549": next(
                            (sample["tracks"] for sample in assignments if sample["frame"] == 549), [])}
        (args.output / f"{name}.json").write_text(json.dumps(assignments, indent=2))
        (args.output / f"{name}-audit.json").write_text(json.dumps(labels_audit, indent=2))
        if args.export and name in ("baseline", selected):
            target = args.output / f"{name}.mp4"
            staged = args.output / f".{name}.mp4"
            report[name]["decoded_frames"] = render(paths, cameras, assignments, staged,
                                                    args.start_frame, args.stop_frame)
            staged.replace(target)
    (args.output / "report.json").write_text(json.dumps({"timing": timing, "results": report}, indent=2))


if __name__ == "__main__":
    main()
