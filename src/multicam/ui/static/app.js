"use strict";

const state = {
  cameras: [],
  identities: [],
  timeMin: 0,
  timeMax: 24,
  t: 0,
  focusId: null,
  activeCamera: null,
  playing: false,
  timer: null,
  blurMethod: "blur",
  showTrail: true,
  requestSeq: 0,
};

const el = {
  sourceBadge: document.getElementById("source-badge"),
  focusStatusPill: document.getElementById("focus-status-pill"),
  liveClock: document.getElementById("live-clock"),
  clearFocusBtn: document.getElementById("clear-focus-btn"),
  exportBtn: document.getElementById("export-btn"),
  playBtn: document.getElementById("play-btn"),
  stepBackBtn: document.getElementById("step-back-btn"),
  stepFwdBtn: document.getElementById("step-fwd-btn"),
  timeScrubber: document.getElementById("time-scrubber"),
  timeDisplay: document.getElementById("time-display"),
  blurMethod: document.getElementById("blur-method"),
  showTrail: document.getElementById("show-trail"),
  selectedIdBox: document.getElementById("selected-id-box"),
  metaCurrentCam: document.getElementById("meta-current-cam"),
  metaLastSeen: document.getElementById("meta-last-seen"),
  metaCameFrom: document.getElementById("meta-came-from"),
  jumpAction: document.getElementById("jump-action"),
  cameraHistoryList: document.getElementById("camera-history-list"),
  identityList: document.getElementById("identity-list"),
  cameraGrid: document.getElementById("camera-grid"),
};

function formatClockTime(seconds) {
  const s = Math.max(0, Number(seconds));
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

function updateLiveClock() {
  const now = new Date();
  el.liveClock.textContent = now.toTimeString().slice(0, 8);
}

function getIdentity(globalId) {
  return state.identities.find((item) => item.global_id === globalId) || null;
}

function updateTopStatus() {
  if (state.focusId === null) {
    el.focusStatusPill.classList.remove("is-focused");
    el.focusStatusPill.textContent = "OVERVIEW MODE — SELECT A PERSON";
    el.clearFocusBtn.disabled = true;
    el.exportBtn.disabled = true;
    return;
  }
  const ident = getIdentity(state.focusId);
  el.focusStatusPill.classList.add("is-focused");
  if (ident) {
    el.focusStatusPill.textContent = `FOCUS LOCKED: ${ident.shape_symbol} ${ident.label} (${ident.color_name} ${ident.shape})`;
  } else {
    el.focusStatusPill.textContent = `FOCUS LOCKED: G${String(state.focusId).padStart(4, "0")}`;
  }
  el.clearFocusBtn.disabled = false;
  el.exportBtn.disabled = false;
}

function renderIdentityChips() {
  el.identityList.innerHTML = "";
  for (const item of state.identities) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "id-chip";
    btn.setAttribute("role", "listitem");
    const isSelected = state.focusId === item.global_id;
    btn.setAttribute("aria-pressed", String(isSelected));
    btn.style.borderColor = item.hex_color;

    const left = document.createElement("span");
    left.className = "id-chip-left";

    const marker = document.createElement("span");
    marker.textContent = item.shape_symbol;
    marker.style.color = item.hex_color;
    marker.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.textContent = item.label;
    left.append(marker, label);

    const meta = document.createElement("span");
    meta.className = "id-meta";
    meta.textContent = `${item.shape} · ${item.cameras.length} cam`;

    btn.append(left, meta);
    // Persistent focus: selecting an ID locks focus ON until Esc or "Exit focus".
    btn.addEventListener("click", () => {
      setFocus(item.global_id);
    });
    el.identityList.appendChild(btn);
  }
}

function buildCameraGrid() {
  el.cameraGrid.innerHTML = "";
  for (const cam of state.cameras) {
    const tile = document.createElement("article");
    tile.className = "camera-tile";
    tile.dataset.camera = cam;

    const hudTop = document.createElement("div");
    hudTop.className = "hud-top";
    const camName = document.createElement("span");
    camName.className = "hud-cam-name";
    camName.textContent = cam.toUpperCase();

    const hudTopRight = document.createElement("div");
    hudTopRight.className = "hud-top-right";
    const replayBadge = document.createElement("span");
    replayBadge.className = "hud-replay";
    replayBadge.textContent = "REPLAY";
    const hudTime = document.createElement("span");
    hudTime.className = "hud-time";
    hudTime.id = `time-${cam}`;
    hudTime.textContent = formatClockTime(state.t);
    hudTopRight.append(replayBadge, hudTime);
    hudTop.append(camName, hudTopRight);

    const stage = document.createElement("div");
    stage.className = "camera-stage";
    const frameBox = document.createElement("div");
    frameBox.className = "frame-box";
    frameBox.id = `framebox-${cam}`;

    const img = document.createElement("img");
    img.className = "camera-img";
    img.id = `img-${cam}`;
    img.alt = `${cam} replay feed`;

    const overlay = document.createElement("div");
    overlay.className = "bbox-overlay";
    overlay.id = `overlay-${cam}`;

    frameBox.append(img, overlay);
    stage.append(frameBox);

    const hudBottom = document.createElement("div");
    hudBottom.className = "hud-bottom";
    const status = document.createElement("span");
    status.className = "hud-status";
    status.id = `status-${cam}`;
    status.textContent = "OVERVIEW";
    const trailInfo = document.createElement("span");
    trailInfo.className = "hud-trail-info";
    trailInfo.id = `trailinfo-${cam}`;
    trailInfo.textContent = "";
    hudBottom.append(status, trailInfo);

    tile.append(hudTop, stage, hudBottom);
    el.cameraGrid.appendChild(tile);
  }
}

function setFocus(globalId, sourceCamera = null) {
  state.focusId = globalId;
  if (globalId === null) {
    state.activeCamera = null;
  } else if (sourceCamera) {
    state.activeCamera = sourceCamera;
  }
  updateTopStatus();
  renderIdentityChips();
  refreshAll();
}

function setTime(newT) {
  const clamped = Math.max(state.timeMin, Math.min(state.timeMax, Number(newT)));
  state.t = Math.round(clamped * 2) / 2;
  el.timeScrubber.value = String(state.t);
  el.timeDisplay.textContent = `${state.t.toFixed(1)} s`;
  refreshAll();
}

function togglePlay() {
  state.playing = !state.playing;
  el.playBtn.setAttribute("aria-pressed", String(state.playing));
  el.playBtn.textContent = state.playing ? "⏸ Pause" : "▶ Play";
  if (state.playing) {
    state.timer = window.setInterval(() => {
      // Video looping preserves state.focusId intentionally.
      let next = state.t + 0.5;
      if (next > state.timeMax) {
        next = state.timeMin;
      }
      setTime(next);
    }, 550);
  } else if (state.timer !== null) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
}

async function refreshCamera(cam, seq) {
  const hudTime = document.getElementById(`time-${cam}`);
  if (hudTime) {
    hudTime.textContent = formatClockTime(state.t);
  }

  const params = new URLSearchParams({
    camera_id: cam,
    t: String(state.t),
    blur_method: state.blurMethod,
    show_trail: String(state.showTrail),
  });
  if (state.focusId !== null) {
    params.set("focus_id", String(state.focusId));
  }
  const img = document.getElementById(`img-${cam}`);
  if (img) {
    img.src = `/api/frame?${params.toString()}&_=${Date.now()}`;
  }

  try {
    const res = await fetch(`/api/detections?camera_id=${encodeURIComponent(cam)}&t=${state.t}`);
    if (seq !== state.requestSeq) return; // Drop stale responses
    const data = await res.json();
    const overlay = document.getElementById(`overlay-${cam}`);
    const status = document.getElementById(`status-${cam}`);
    const frameBox = document.getElementById(`framebox-${cam}`);
    if (!overlay || !status) return;

    if (frameBox && data.width > 0 && data.height > 0) {
      frameBox.style.aspectRatio = `${data.width} / ${data.height}`;
    }
    overlay.innerHTML = "";

    let hasFocused = false;
    for (const det of data.detections) {
      if (state.focusId !== null && det.global_id === state.focusId) {
        hasFocused = true;
      }
      const [x1, y1, x2, y2] = det.bbox_norm;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bbox-btn";
      btn.style.left = `${x1 * 100}%`;
      btn.style.top = `${y1 * 100}%`;
      btn.style.width = `${Math.max(0.03, x2 - x1) * 100}%`;
      btn.style.height = `${Math.max(0.05, y2 - y1) * 100}%`;
      btn.setAttribute(
        "aria-label",
        `Focus ${det.label} (${det.shape}, ${det.color_name}) in ${cam}, ${det.status_label}`
      );
      btn.addEventListener("click", () => {
        if (det.global_id !== null) {
          setFocus(det.global_id, cam);
        }
      });
      overlay.appendChild(btn);
    }

    const tile = document.querySelector(`[data-camera="${cam}"]`);
    if (tile) {
      tile.classList.toggle("is-target-visible", state.focusId !== null && hasFocused);
    }

    status.classList.remove("is-visible", "is-absent");
    if (state.focusId === null) {
      status.textContent = `${data.detections.length} IN VIEW`;
    } else if (hasFocused) {
      status.classList.add("is-visible");
      status.textContent = `TARGET VISIBLE · G${String(state.focusId).padStart(4, "0")}`;
    } else {
      status.classList.add("is-absent");
      status.textContent = "NOT IN VIEW · OTHERS BLURRED";
    }
  } catch (_err) {
    // Keep UI responsive on transient fetch errors
  }
}

async function refreshSidePanel(seq) {
  el.jumpAction.innerHTML = "";
  if (state.focusId === null) {
    el.selectedIdBox.innerHTML =
      '<span class="muted-text">None selected. Click a person in any camera or pick an ID below.</span>';
    el.metaCurrentCam.textContent = "—";
    el.metaLastSeen.textContent = "—";
    el.metaCameFrom.textContent = "—";
    el.cameraHistoryList.innerHTML =
      '<li class="muted-text">Select a target to view camera history.</li>';
    for (const cam of state.cameras) {
      const info = document.getElementById(`trailinfo-${cam}`);
      if (info) info.textContent = "";
    }
    return;
  }

  try {
    const q = new URLSearchParams({ focus_id: String(state.focusId), t: String(state.t) });
    if (state.activeCamera) {
      q.set("camera_id", state.activeCamera);
    }
    const res = await fetch(`/api/trail?${q.toString()}`);
    if (seq !== state.requestSeq) return; // Drop stale responses
    const data = await res.json();
    const ident = getIdentity(state.focusId);

    el.selectedIdBox.innerHTML = "";
    const marker = document.createElement("span");
    marker.textContent = data.shape_symbol;
    marker.style.color = data.hex_color;
    marker.style.fontSize = "1.25rem";
    marker.setAttribute("aria-hidden", "true");

    const textWrap = document.createElement("div");
    const idLine = document.createElement("div");
    idLine.className = "selected-id-label";
    idLine.textContent = `${data.label}`;
    const metaLine = document.createElement("div");
    metaLine.className = "selected-id-meta";
    const statusText = ident ? ident.status_label : "";
    metaLine.textContent = `${data.color_name} ${data.shape}${statusText ? " · " + statusText : ""}`;
    textWrap.append(idLine, metaLine);
    el.selectedIdBox.append(marker, textWrap);

    el.metaCurrentCam.textContent = data.visible_in.length > 0 ? data.visible_in.join(", ") : "Out of view";
    el.metaLastSeen.textContent = data.last_seen
      ? `${data.last_seen.camera_id} @ ${formatClockTime(data.last_seen.timestamp)} (${data.last_seen.seconds_ago}s ago)`
      : "Not seen yet";
    el.metaCameFrom.textContent = data.came_from ? data.came_from.note : "—";

    if (data.next_camera) {
      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "btn btn-primary";
      jumpBtn.textContent = `Jump to ${data.next_camera.to_camera} (+${data.next_camera.in_seconds} s)`;
      jumpBtn.addEventListener("click", () => {
        state.activeCamera = data.next_camera.to_camera;
        setTime(data.next_camera.to_timestamp);
      });
      el.jumpAction.appendChild(jumpBtn);
    }

    el.cameraHistoryList.innerHTML = "";
    const hist = data.camera_history || [];
    if (hist.length === 0) {
      el.cameraHistoryList.innerHTML = '<li class="muted-text">No sightings at or before this time.</li>';
    } else {
      for (const entry of hist) {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-item-btn";
        const camSpan = document.createElement("span");
        camSpan.textContent = entry.camera_id.toUpperCase();
        const spanTime = document.createElement("span");
        spanTime.textContent = `${formatClockTime(entry.enter_time)}–${formatClockTime(entry.exit_time)}`;
        btn.append(camSpan, spanTime);
        btn.setAttribute(
          "aria-label",
          `Jump to ${entry.camera_id} at ${entry.enter_time} seconds (${entry.sightings} sightings)`
        );
        btn.addEventListener("click", () => {
          state.activeCamera = entry.camera_id;
          setTime(entry.enter_time);
        });
        li.appendChild(btn);
        el.cameraHistoryList.appendChild(li);
      }
    }

    for (const cam of state.cameras) {
      const info = document.getElementById(`trailinfo-${cam}`);
      if (!info) continue;
      const pts = data.trails[cam] || [];
      if (pts.length === 0) {
        info.textContent = "";
      } else {
        info.textContent = `TRAIL ${pts.length} PTS`;
      }
    }
  } catch (_err) {
    // Keep UI responsive on transient fetch errors
  }
}

function refreshAll() {
  state.requestSeq += 1;
  const seq = state.requestSeq;
  for (const cam of state.cameras) {
    refreshCamera(cam, seq);
  }
  refreshSidePanel(seq);
}

async function handleExport() {
  if (state.focusId === null) return;
  const cam = state.activeCamera || state.cameras[0];
  try {
    const res = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        camera_id: cam,
        focus_id: state.focusId,
        blur_method: state.blurMethod,
        show_trail: state.showTrail,
      }),
    });
    const data = await res.json();
    el.focusStatusPill.textContent = data.message;
  } catch (_err) {
    el.focusStatusPill.textContent = "Export failed. Check server logs.";
  }
}

async function init() {
  updateLiveClock();
  window.setInterval(updateLiveClock, 1000);

  const res = await fetch("/api/state");
  const data = await res.json();
  state.cameras = data.cameras;
  state.identities = data.identities;
  state.timeMin = data.time_min;
  state.timeMax = data.time_max;
  state.t = data.time_min;

  el.sourceBadge.textContent = data.source_name;
  el.timeScrubber.min = String(data.time_min);
  el.timeScrubber.max = String(data.time_max);
  el.timeScrubber.value = String(data.time_min);
  el.timeDisplay.textContent = `${data.time_min.toFixed(1)} s`;

  buildCameraGrid();
  updateTopStatus();
  renderIdentityChips();
  refreshAll();

  el.clearFocusBtn.addEventListener("click", () => setFocus(null));
  el.exportBtn.addEventListener("click", handleExport);
  el.playBtn.addEventListener("click", togglePlay);
  el.stepBackBtn.addEventListener("click", () => setTime(state.t - 0.5));
  el.stepFwdBtn.addEventListener("click", () => setTime(state.t + 0.5));
  el.timeScrubber.addEventListener("input", (e) => setTime(e.target.value));
  el.blurMethod.addEventListener("change", (e) => {
    state.blurMethod = e.target.value;
    refreshAll();
  });
  el.showTrail.addEventListener("change", (e) => {
    state.showTrail = e.target.checked;
    refreshAll();
  });

  document.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) {
      return;
    }
    if (e.key === "Escape" && state.focusId !== null) {
      setFocus(null);
    } else if (e.key === "ArrowRight") {
      setTime(state.t + 0.5);
    } else if (e.key === "ArrowLeft") {
      setTime(state.t - 0.5);
    }
  });
}

init();
