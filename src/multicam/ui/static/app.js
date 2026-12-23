"use strict";

const POLL_MS = 250;

const state = {
  cameras: [],
  cameraSet: new Set(),
  identities: [],
  focusId: null,
  activeCamera: null,
  blurMethod: "blur",
  showTrail: true,
  requestSeq: 0,
  polling: false,
};

const el = {
  sourceBadge: document.getElementById("source-badge"),
  focusStatusPill: document.getElementById("focus-status-pill"),
  liveClock: document.getElementById("live-clock"),
  clearFocusBtn: document.getElementById("clear-focus-btn"),
  blurMethod: document.getElementById("blur-method"),
  showTrail: document.getElementById("show-trail"),
  pollStatusText: document.getElementById("poll-status-text"),
  selectedIdBox: document.getElementById("selected-id-box"),
  metaCurrentCam: document.getElementById("meta-current-cam"),
  metaLastSeen: document.getElementById("meta-last-seen"),
  metaCameFrom: document.getElementById("meta-came-from"),
  cameraHistoryList: document.getElementById("camera-history-list"),
  identityList: document.getElementById("identity-list"),
  cameraGrid: document.getElementById("camera-grid"),
};

function formatUnixClock(ts) {
  if (ts === null || ts === undefined || Number.isNaN(Number(ts))) {
    return "--:--:--";
  }
  const d = new Date(Number(ts) * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const tenths = Math.floor(d.getMilliseconds() / 100);
  return `${hh}:${mm}:${ss}.${tenths}`;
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
}

function renderIdentityChips() {
  el.identityList.innerHTML = "";
  if (state.identities.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted-text";
    empty.textContent = "Waiting for live tracked IDs…";
    el.identityList.appendChild(empty);
    return;
  }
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
    // Persistent focus: selecting locks focus ON until Esc or "Exit focus".
    btn.addEventListener("click", () => {
      setFocus(item.global_id);
    });
    el.identityList.appendChild(btn);
  }
}

function ensureCameraTiles(cameraList) {
  const names = cameraList.map((c) => c.camera_id);
  const changed = names.length !== state.cameras.length || names.some((n, i) => n !== state.cameras[i]);
  if (!changed) return;

  state.cameras = names;
  state.cameraSet = new Set(names);
  el.cameraGrid.innerHTML = "";

  if (names.length === 0) {
    const tile = document.createElement("article");
    tile.className = "camera-tile";
    tile.innerHTML =
      '<div class="no-signal-overlay"><span class="no-signal-title">NO SIGNAL</span><span class="no-signal-sub">Waiting for live cameras in database…</span></div>';
    el.cameraGrid.appendChild(tile);
    return;
  }

  for (const cam of names) {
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
    const liveBadge = document.createElement("span");
    liveBadge.className = "hud-live is-offline";
    liveBadge.id = `livebadge-${cam}`;
    liveBadge.textContent = "NO SIGNAL";
    const hudTime = document.createElement("span");
    hudTime.className = "hud-time";
    hudTime.id = `time-${cam}`;
    hudTime.textContent = "--:--:--";
    hudTopRight.append(liveBadge, hudTime);
    hudTop.append(camName, hudTopRight);

    const stage = document.createElement("div");
    stage.className = "camera-stage";
    const frameBox = document.createElement("div");
    frameBox.className = "frame-box";
    frameBox.id = `framebox-${cam}`;

    const img = document.createElement("img");
    img.className = "camera-img";
    img.id = `img-${cam}`;
    img.alt = `${cam} live feed`;
    img.style.visibility = "hidden";

    const overlay = document.createElement("div");
    overlay.className = "bbox-overlay";
    overlay.id = `overlay-${cam}`;

    frameBox.append(img, overlay);
    stage.append(frameBox);

    const noSig = document.createElement("div");
    noSig.className = "no-signal-overlay";
    noSig.id = `nosig-${cam}`;
    noSig.setAttribute("role", "status");
    const nsTitle = document.createElement("span");
    nsTitle.className = "no-signal-title";
    nsTitle.textContent = "NO SIGNAL";
    const nsSub = document.createElement("span");
    nsSub.className = "no-signal-sub";
    nsSub.id = `nosigsub-${cam}`;
    nsSub.textContent = "Camera feed unavailable or stale (> 2 s)";
    noSig.append(nsTitle, nsSub);

    const hudBottom = document.createElement("div");
    hudBottom.className = "hud-bottom";
    const status = document.createElement("span");
    status.className = "hud-status";
    status.id = `status-${cam}`;
    status.textContent = "NO SIGNAL";
    const trailInfo = document.createElement("span");
    trailInfo.className = "hud-trail-info";
    trailInfo.id = `trailinfo-${cam}`;
    trailInfo.textContent = "";
    hudBottom.append(status, trailInfo);

    tile.append(hudTop, stage, noSig, hudBottom);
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
  pollOnce();
}

function showNoSignal(cam, ageSeconds) {
  const tile = document.querySelector(`[data-camera="${cam}"]`);
  const img = document.getElementById(`img-${cam}`);
  const overlay = document.getElementById(`overlay-${cam}`);
  const noSig = document.getElementById(`nosig-${cam}`);
  const nsSub = document.getElementById(`nosigsub-${cam}`);
  const liveBadge = document.getElementById(`livebadge-${cam}`);
  const hudTime = document.getElementById(`time-${cam}`);
  const status = document.getElementById(`status-${cam}`);

  if (tile) tile.classList.remove("is-target-visible");
  if (img) {
    img.removeAttribute("src");
    img.style.visibility = "hidden";
  }
  if (overlay) overlay.innerHTML = "";
  if (noSig) noSig.classList.remove("is-hidden");
  if (nsSub) {
    nsSub.textContent =
      ageSeconds !== null && ageSeconds !== undefined
        ? `Last frame ${ageSeconds.toFixed(1)} s ago (> 2 s limit)`
        : "No frame received";
  }
  if (liveBadge) {
    liveBadge.textContent = "NO SIGNAL";
    liveBadge.classList.add("is-offline");
  }
  if (hudTime) hudTime.textContent = "--:--:--";
  if (status) {
    status.classList.remove("is-visible", "is-absent");
    status.textContent = "NO SIGNAL";
  }
}

async function refreshCamera(cam, seq) {
  try {
    const res = await fetch(`/api/detections?camera_id=${encodeURIComponent(cam)}`, {
      cache: "no-store",
    });
    if (seq !== state.requestSeq) return;
    const data = await res.json();

    if (!data.online) {
      showNoSignal(cam, data.age_seconds);
      return;
    }

    const tile = document.querySelector(`[data-camera="${cam}"]`);
    const img = document.getElementById(`img-${cam}`);
    const overlay = document.getElementById(`overlay-${cam}`);
    const frameBox = document.getElementById(`framebox-${cam}`);
    const noSig = document.getElementById(`nosig-${cam}`);
    const liveBadge = document.getElementById(`livebadge-${cam}`);
    const hudTime = document.getElementById(`time-${cam}`);
    const status = document.getElementById(`status-${cam}`);
    if (!overlay || !status || !img) return;

    if (noSig) noSig.classList.add("is-hidden");
    if (liveBadge) {
      liveBadge.textContent = "LIVE";
      liveBadge.classList.remove("is-offline");
    }
    if (hudTime) hudTime.textContent = formatUnixClock(data.timestamp);
    if (frameBox && data.width > 0 && data.height > 0) {
      frameBox.style.aspectRatio = `${data.width} / ${data.height}`;
    }

    const params = new URLSearchParams({
      camera_id: cam,
      blur_method: state.blurMethod,
      show_trail: String(state.showTrail),
      _: String(Date.now()),
    });
    if (state.focusId !== null) {
      params.set("focus_id", String(state.focusId));
    }
    img.src = `/api/frame?${params.toString()}`;
    img.style.visibility = "visible";

    overlay.innerHTML = "";
    let hasConfirmedFocused = false;
    for (const det of data.detections) {
      if (state.focusId !== null && det.global_id === state.focusId && det.confirmed) {
        hasConfirmedFocused = true;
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

    if (tile) {
      tile.classList.toggle("is-target-visible", state.focusId !== null && hasConfirmedFocused);
    }

    status.classList.remove("is-visible", "is-absent");
    if (state.focusId === null) {
      status.textContent = `${data.detections.length} IN VIEW`;
    } else if (hasConfirmedFocused) {
      status.classList.add("is-visible");
      status.textContent = `TARGET VISIBLE · G${String(state.focusId).padStart(4, "0")}`;
    } else {
      status.classList.add("is-absent");
      status.textContent = "FULLY BLURRED · NOT CONFIRMED";
    }
  } catch (_err) {
    showNoSignal(cam, null);
  }
}

async function refreshSidePanel(seq) {
  if (state.focusId === null) {
    el.selectedIdBox.innerHTML =
      '<span class="muted-text">None selected. Click a person in any live camera or pick an ID below.</span>';
    el.metaCurrentCam.textContent = "—";
    el.metaLastSeen.textContent = "—";
    el.metaCameFrom.textContent = "—";
    el.cameraHistoryList.innerHTML =
      '<li class="muted-text">Select a target to view past camera visits.</li>';
    for (const cam of state.cameras) {
      const info = document.getElementById(`trailinfo-${cam}`);
      if (info) info.textContent = "";
    }
    return;
  }

  try {
    const q = new URLSearchParams({ focus_id: String(state.focusId) });
    if (state.activeCamera) {
      q.set("camera_id", state.activeCamera);
    }
    const res = await fetch(`/api/trail?${q.toString()}`, { cache: "no-store" });
    if (seq !== state.requestSeq) return;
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
    idLine.textContent = data.label;
    const metaLine = document.createElement("div");
    metaLine.className = "selected-id-meta";
    const statusText = ident ? ident.status_label : "";
    metaLine.textContent = `${data.color_name} ${data.shape}${statusText ? " · " + statusText : ""}`;
    textWrap.append(idLine, metaLine);
    el.selectedIdBox.append(marker, textWrap);

    el.metaCurrentCam.textContent = data.visible_in.length > 0 ? data.visible_in.join(", ") : "Out of view";
    el.metaLastSeen.textContent = data.last_seen
      ? `${data.last_seen.camera_id} @ ${formatUnixClock(data.last_seen.timestamp)}`
      : "Not seen yet";
    el.metaCameFrom.textContent = data.came_from ? data.came_from.note : "—";

    el.cameraHistoryList.innerHTML = "";
    const hist = data.camera_history || [];
    if (hist.length === 0) {
      el.cameraHistoryList.innerHTML = '<li class="muted-text">No past sightings yet.</li>';
    } else {
      for (const entry of hist) {
        const li = document.createElement("li");
        li.className = "history-item-btn";
        const camSpan = document.createElement("span");
        camSpan.textContent = entry.camera_id.toUpperCase();
        const spanTime = document.createElement("span");
        spanTime.textContent = `${formatUnixClock(entry.enter_time)}–${formatUnixClock(entry.exit_time)}`;
        li.append(camSpan, spanTime);
        el.cameraHistoryList.appendChild(li);
      }
    }

    for (const cam of state.cameras) {
      const info = document.getElementById(`trailinfo-${cam}`);
      if (!info) continue;
      const pts = data.trails[cam] || [];
      info.textContent = pts.length > 0 ? `TRAIL ${pts.length} PTS` : "";
    }
  } catch (_err) {
    // Keep UI responsive on transient errors
  }
}

async function pollOnce() {
  if (state.polling) return;
  state.polling = true;
  state.requestSeq += 1;
  const seq = state.requestSeq;
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (seq !== state.requestSeq) return;
    const data = await res.json();
    el.sourceBadge.textContent = data.source_name;
    state.identities = data.identities || [];
    const onlineCount = (data.cameras || []).filter((c) => c.online).length;
    el.pollStatusText.textContent = `LIVE · ${onlineCount}/${(data.cameras || []).length} online`;

    ensureCameraTiles(data.cameras || []);
    updateTopStatus();
    renderIdentityChips();

    await Promise.all([
      ...state.cameras.map((cam) => refreshCamera(cam, seq)),
      refreshSidePanel(seq),
    ]);
  } catch (_err) {
    el.pollStatusText.textContent = "Disconnected — retrying…";
    for (const cam of state.cameras) {
      showNoSignal(cam, null);
    }
  } finally {
    state.polling = false;
  }
}

function init() {
  updateLiveClock();
  window.setInterval(updateLiveClock, 1000);

  el.clearFocusBtn.addEventListener("click", () => setFocus(null));
  el.blurMethod.addEventListener("change", (e) => {
    state.blurMethod = e.target.value;
    pollOnce();
  });
  el.showTrail.addEventListener("change", (e) => {
    state.showTrail = e.target.checked;
    pollOnce();
  });

  document.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) {
      return;
    }
    if (e.key === "Escape" && state.focusId !== null) {
      setFocus(null);
    }
  });

  pollOnce();
  window.setInterval(pollOnce, POLL_MS);
}

init();
