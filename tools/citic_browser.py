"""Local three-camera CITIC replay with an explicit Save Output action."""

import argparse
import csv
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time

import cv2
import numpy as np
import torch

from multicam.config import Settings, Source, Transition
from multicam.inference import SharedModels
from multicam.overlap import CalibratedOverlap
from multicam.runner import Runner, preview_grid
from multicam.sources import Packet

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "citic-handoff"
CAMERAS = {"Hall": "HallWide.mp4", "HallSide": "HallSeg.mp4", "Passage": "PF.mp4"}
FPS = 25
STEP = 5
REPLAY_FPS = FPS // STEP


def hall_calibration():
    # CITIC-MTMC map_config/NodeHallWide.json and NodeHallSeg.json.
    intrinsic = np.array([[620.32706322, 0, 604.43611493],
                          [0, 625.35587099, 425.5918313], [0, 0, 1]])
    ground = np.array([[.81004014, -.58459985, -16.30411466],
                       [.26538535, .4348266, -10.40912682], [-.522882, -.684959, 25.64209522]])
    side = np.array([[-.0209378909, .122833533, 30.0216048],
                     [-.00611786959, .0176188511, 24.0399125],
                     [-.000177836165, .00409031478, 1]])
    return ("Hall", "HallSide"), CalibratedOverlap(
        (np.linalg.inv(intrinsic @ ground), 1280, 720), (side, 720, 576)
    )


class Timeline:
    def __init__(self, stream):
        self.writer = csv.writer(stream)
        self.writer.writerow(("seconds", "camera", "local_id", "global_id", "status",
                              "confidence", "left", "top", "right", "bottom"))
        self.active = {}

    def record(self, timestamp, camera, local_id, global_id, status, confidence, bbox):
        self.writer.writerow((f"{timestamp:.2f}", camera, local_id, global_id, status,
                              f"{confidence:.3f}", *bbox))
        if global_id is not None:
            self.active.setdefault(camera, set()).add(f"G{global_id:04d}")


class Replay:
    def __init__(self, clips_dir=ROOT, passage_video="PF.mp4"):
        self.clips_dir = Path(clips_dir).resolve()
        self.camera_files = {**CAMERAS, "Passage": passage_video}
        self.recording = f"{self.clips_dir.name} / {passage_video}"
        transitions = [Transition("Hall", "HallSide", max_seconds=8, overlap=True),
                       Transition("HallSide", "Hall", max_seconds=8, overlap=True)]
        for hall in ("Hall", "HallSide"):
            transitions.extend((Transition(hall, "Passage", 3, 120),
                                Transition("Passage", hall, 3, 120)))
        self.cfg = Settings(
            sources=tuple(Source(camera, "file", str(self.clips_dir / clip), fps=REPLAY_FPS)
                          for camera, clip in self.camera_files.items()),
            transitions=tuple(transitions), detector_imgsz=480,
            detector_weights=str(ROOT / "yolo11n.pt"),
            reid_checkpoint=str(ROOT / "osnet-upstream.pth"),
            preview=False, save_events=False, save_videos=True,
        )
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.state = {"status": "Ready", "recording": self.recording}
        self.preview = None
        self.staged = None
        self.models = None

    def run(self, realtime=True):
        captures = {}
        engine = None
        folder = None
        try:
            for source in self.cfg.sources:
                capture = captures[source.id] = cv2.VideoCapture(source.uri)
                if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > .01:
                    raise RuntimeError(f"{source.id} is unavailable or does not run at {FPS} fps")
            counts = {camera: int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                      for camera, capture in captures.items()}
            count = counts["Hall"]
            # The publisher's Capture 3 PC view has one extra frame at the end.
            aligned_tail = (self.camera_files["Passage"] == "PC.mp4"
                            and counts["HallSide"] == count and counts["Passage"] == count + 1)
            if count <= 0 or (len(set(counts.values())) != 1 and not aligned_tail):
                raise RuntimeError("The recordings must have matching nonzero frame counts")
            folder = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.clips_dir))
            if self.models is None:
                self.models = SharedModels(self.cfg)
            engine = Runner(replace(self.cfg, output_dir=str(folder)), models=self.models,
                            overlap=hall_calibration())
            with (folder / "identity-timeline.csv").open("w", newline="", encoding="utf-8") as log:
                timeline = engine.history = Timeline(log)
                start = time.monotonic()
                for index in range(count):
                    if self.stop.is_set():
                        break
                    for camera, capture in captures.items():
                        if not capture.grab():
                            raise RuntimeError(f"{camera} ended at frame {index}")
                    if index % STEP:
                        continue
                    timestamp = index / FPS
                    if realtime and self.stop.wait(max(0, start + timestamp - time.monotonic())):
                        break
                    packets = []
                    for camera, capture in captures.items():
                        valid, image = capture.retrieve()
                        if not valid:
                            raise RuntimeError(f"{camera} could not decode frame {index}")
                        packets.append(Packet(camera, image, timestamp, index // STEP, REPLAY_FPS))
                    timeline.active.clear()
                    engine.process_batch(packets)
                    grid = preview_grid(engine.frames_for_preview, list(CAMERAS), 510)
                    valid, jpeg = cv2.imencode(".jpg", grid)
                    if not valid:
                        raise RuntimeError("Could not encode the browser preview")
                    with self.lock:
                        self.preview = jpeg.tobytes()
                        self.state.update(frame=index // STEP + 1, seconds=timestamp,
                                          total=(count + STEP - 1) // STEP,
                                          ids={c: sorted(ids) for c, ids in timeline.active.items()})
                        if not self.stop.is_set():
                            self.state["status"] = "Running"

            for writer in engine.writers.values():
                writer.release()
            engine.writers.clear()
            if not self.stop.is_set():
                expected = (count + STEP - 1) // STEP
                for camera in CAMERAS:
                    video = cv2.VideoCapture(str(folder / f"camera_{camera}.mp4"))
                    try:
                        if (int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != expected
                                or not video.read()[0]
                                or not video.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
                                or not video.read()[0]):
                            raise RuntimeError(f"{camera} export failed verification")
                    finally:
                        video.release()
                manifest = {
                    "recording": self.clips_dir.name,
                    "source_files": self.camera_files,
                    "source_frame_counts": counts,
                    "frame_sets": expected,
                    "output_fps": REPLAY_FPS,
                    "detector_input_size": self.cfg.detector_imgsz,
                }
                (folder / "run.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                 encoding="utf-8")
            with self.lock:
                if self.stop.is_set():
                    self.state["status"] = "Stopped"
                else:
                    self.staged, folder = folder, None
                    elapsed = time.monotonic() - start
                    self.state.update(status="Finished", elapsed_seconds=round(elapsed, 1))
        except Exception as error:
            with self.lock:
                self.state.update(status="Error", error=str(error))
        finally:
            for capture in captures.values():
                capture.release()
            if engine is not None:
                for writer in engine.writers.values():
                    writer.release()
            if folder is not None:
                shutil.rmtree(folder)

    def action(self, name):
        with self.lock:
            status = self.state["status"]
            if name == "/start" and status not in {"Loading models", "Running", "Stopping"}:
                if self.staged is not None:
                    raise ValueError("Save or discard the finished run before starting another.")
                self.state = {"status": "Loading models", "recording": self.recording}
                self.preview = None
                self.stop.clear()
                threading.Thread(target=self.run, daemon=True).start()
            elif name == "/stop" and status in {"Loading models", "Running"}:
                self.stop.set()
                self.state["status"] = "Stopping"
            elif name == "/save" and self.staged is not None:
                saved = self.clips_dir / "saved"
                saved.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                destination = saved / f"CITIC-{stamp}-{self.staged.name.removeprefix('.pending-')}"
                self.staged.rename(destination)
                self.staged = None
                self.state.update(status="Saved", saved=str(destination))
            elif name == "/discard" and self.staged is not None:
                shutil.rmtree(self.staged)
                self.staged = None
                self.state["status"] = "Discarded"
            else:
                raise ValueError("This action is unavailable for the current run.")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FYP | CITIC camera replay</title>
<style>
body{margin:32px auto;max-width:1450px;padding:0 16px;background:#101929;color:#e8f0fa;font:16px system-ui}
p{color:#bfd0e2}button{border:0;border-radius:8px;padding:10px 14px;color:#10243b;background:#a4d7ff;font-weight:700;margin:0 6px 6px 0}
button:disabled{opacity:.45}.labels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));text-align:center;padding:12px 4px;gap:5px}
.labels span{display:block;color:#b7ff9b;margin-top:4px}img{width:100%}figure{margin:12px 0;background:#1a293e;border-radius:8px;overflow:hidden}
#status{overflow-wrap:anywhere}
</style>
</head>
<body>
<h1>CITIC three-camera replay</h1>
<p>Synchronized CITIC-MTMC recordings · five analyzed frames per second per camera</p>
<button id="start">Run live test</button><button id="stop" disabled>Stop</button>
<button id="save" disabled>Save Output</button><button id="discard" disabled>Discard</button>
<button id="full">Full screen</button>
<p id="status" role="status">Ready</p><p id="error" role="alert" hidden></p>
<figure>
<div class="labels">
<div><b>Hall Camera 1</b><span id="Hall">--</span></div>
<div><b>Hall Camera 2</b><span id="HallSide">--</span></div>
<div><b>Passageway</b><span id="Passage">--</span></div>
</div>
<img id="grid" alt="Three synchronized camera views with anonymous tracking IDs" hidden>
</figure>
<script>
const controls = Object.fromEntries(['start','stop','save','discard','full'].map(id => [id, document.getElementById(id)]));
const status = document.getElementById('status'), error = document.getElementById('error');
const grid = document.getElementById('grid');
let lastFrame = 0, revision = 0, actionPending = false;

async function poll(){
    try {
        const response = await fetch('/status');
        const run = await response.json();
        const busy = ['Loading models','Running','Stopping'].includes(run.status);
        const finished = run.status === 'Finished';
        controls.start.disabled = actionPending || busy || finished;
        controls.stop.disabled = actionPending || !['Loading models','Running'].includes(run.status);
        controls.save.disabled = controls.discard.disabled = actionPending || !finished;
        const progress = run.frame ? ' | ' + run.seconds.toFixed(1) + ' s | ' + run.frame + '/' + run.total + ' frame sets' : '';
        const recording = run.recording ? ' | ' + run.recording : '';
        status.textContent = (run.error || run.status) + recording + progress + (run.saved ? ' | ' + run.saved : '');
        for (const camera of ['Hall','HallSide','Passage']) {
            document.getElementById(camera).textContent = run.frame ? (run.ids[camera]?.join(', ') || 'No global ID') : '--';
        }
        if (run.frame && run.frame !== lastFrame) {
            grid.src = '/frame?v=' + (++revision);
            grid.hidden = false;
        }
        if (!run.frame) grid.hidden = true;
        lastFrame = run.frame || 0;
    } catch {
        status.textContent = 'Viewer disconnected';
    } finally {
        setTimeout(poll, 300);
    }
}

for (const name of ['start','stop','save','discard']) controls[name].onclick = async () => {
    if (actionPending || (name === 'discard' && !confirm('Discard the unsaved output?'))) return;
    actionPending = true;
    controls[name].disabled = true;
    error.hidden = true;
    try {
        const response = await fetch('/' + name, {method:'POST', headers:{'X-FYP-Local':'1'}});
        if (!response.ok) throw new Error((await response.json()).error);
        if (name === 'start') lastFrame = 0;
    } catch (failure) {
        error.textContent = failure.message;
        error.hidden = false;
    } finally {
        actionPending = false;
    }
};
controls.full.onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
poll();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, replay, **kwargs):
        self.replay = replay
        super().__init__(*args, **kwargs)

    def reply(self, body, content_type, code=200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, value, code=200):
        self.reply(json.dumps(value).encode(), "application/json", code)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/status":
            with self.replay.lock:
                state = self.replay.state.copy()
            self.json(state)
        elif self.path.partition("?")[0] == "/frame":
            with self.replay.lock:
                frame = self.replay.preview
            self.reply(frame or b"", "image/jpeg", 200 if frame else 404)
        else:
            self.reply(b"", "text/plain", 404)

    def do_POST(self):
        if self.headers.get("X-FYP-Local") != "1":
            self.json({"error": "Local viewer request required."}, 403)
            return
        try:
            self.replay.action(self.path)
        except ValueError as error:
            self.json({"error": str(error)}, 409)
        except OSError as error:
            self.json({"error": str(error)}, 500)
        else:
            self.json({})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--clips-dir", type=Path, default=ROOT,
                        help="Directory with synchronized HallWide.mp4, HallSeg.mp4 and PF.mp4")
    parser.add_argument("--passage", choices=("PF.mp4", "PC.mp4"), default="PF.mp4",
                        help="Synchronized CITIC passageway view to use as the third camera")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             partial(Handler, replay=Replay(args.clips_dir, args.passage))) as server:
        print(f"CITIC viewer listening at http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()
