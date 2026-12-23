"use strict";

const POLL_MS = 250;

const state = {
  cameras: [],
  identities: [],
  redirects: {},
  focusId: null,
  activeCamera: null,
  blurMethod: "blur",
  showTrail: true,
  fullTrail: false,
  requestSeq: 0,
  polling: false,
  // Stable DOM caches so buttons & keyboard focus survive every poll.
  idButtons: new Map(),
  bboxButtonsByCam: new Map(),
};

const el = {
  identityList: document.getElementById("identity-list"),
  showEveryoneBtn: document.getElementById("show-everyone-btn"),
  moreToggleBtn: document.getElementById("more-toggle-btn"),
  morePanel: document.getElementById("more-panel"),
  selectedIdBox: document.getElementById("selected-id-box"),
  metaCurrentCam: document.getElementById("meta-current-cam"),
  metaLastSeen: document.getElementById("meta-last-seen"),
  metaCameFrom: document.getElementById("meta-came-from"),
  cameraHistoryList: document.getElementById("camera-history-list"),
  blurMethod: document.getElementById("blur-method"),
  showTrail: document.getElementById("show-trail"),
  fullTrail: document.getElementById("full-trail"),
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
  return `${hh}:${mm}:${ss}`;
}

function resolveCanonicalId(globalId) {
  if (globalId === null || globalId === undefined) return null;
  let cur = String(globalId);
  const seen = new Set([cur]);
  while (Object.prototype.hasOwnProperty.call(state.redirects, cur)) {
    const next = String(state.redirects[cur]);
    if (seen.has(next)) break;
    seen.add(next);
    cur = next;
  }
  return Number(cur);
}

function updateTopControls() {
  el.showEveryoneBtn.disabled = state.focusId === null;
}

/**
 * Update ID buttons IN PLACE, keyed by global_id.
 * Never rebuilds existing button nodes, so clicks and keyboard focus are never lost.
 */
function reconcileIdentityButtons() {
  const focusedEl = document.activeElement;
  const emptyEl = el.identityList.querySelector(".identity-empty");

  // Prefer showing people currently in view, plus the currently focused person.
  const visibleItems = state.identities.filter(
    (item) => item.in_view || item.global_id === state.focusId
  );
  const itemsToShow = visibleItems.length > 0 ? visibleItems : state.identities;
  const keepKeys = new Set(itemsToShow.map((item) => item.global_id));

  if (itemsToShow.length === 0) {
    for (const [id, btn] of state.idButtons.entries()) {
      if (btn !== focusedEl) {
        btn.remove();
        state.idButtons.delete(id);
      }
    }
    if (!emptyEl) {
      const msg = document.createElement("span");
      msg.className = "identity-empty";
      msg.textContent = "No one in view";
      el.identityList.appendChild(msg);
    }
    return;
  }

  if (emptyEl) {
    emptyEl.remove();
  }

  // Remove buttons for IDs no longer listed (keep if currently keyboard-focused).
  for (const [id, btn] of state.idButtons.entries()) {
    if (!keepKeys.has(id) && btn !== focusedEl) {
      btn.remove();
      state.idButtons.delete(id);
    }
  }

  // Create or update buttons in place in deterministic order.
  for (const item of itemsToShow) {
    let btn = state.idButtons.get(item.global_id);
    const isSelected = state.focusId === item.global_id;
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.className = "id-chip";
      btn.dataset.globalId = String(item.global_id);
      btn.setAttribute("role", "listitem");

      const marker = document.createElement("span");
      marker.className = "id-chip-shape";
      marker.setAttribute("aria-hidden", "true");

      const label = document.createElement("span");
      label.className = "id-chip-label";

      btn.append(marker, label);
      btn.addEventListener("click", () => {
        const gid = Number(btn.dataset.globalId);
        const canonical = resolveCanonicalId(gid);
        setFocus(canonical);
      });

      state.idButtons.set(item.global_id, btn);
      el.identityList.appendChild(btn);
    }

    btn.setAttribute("aria-pressed", String(isSelected));
    btn.style.borderColor = item.hex_color;
    btn.setAttribute(
      "aria-label",
      `Focus ${item.label} (${item.color_name} ${item.shape}), ${item.status_label}`
    );

    const marker = btn.querySelector(".id-chip-shape");
    if (marker && marker.textContent !== item.shape_symbol) {
      marker.textContent = item.shape_symbol;
    }
    if (marker) {
      marker.style.color = item.hex_color;
    }

    const label = btn.querySelector(".id-chip-label");
    if (label && label.textContent !== item.label) {
      label.textContent = item.label;
    }
  }
}

function ensureCameraTiles(cameraList) {
  const names = cameraList.map((c) => c.camera_id);
  const changed = names.length !== state.cameras.length || names.some((n, i) => n !== state.cameras[i]);
  if (!changed) return;

  state.cameras = names;
  state.bboxButtonsByCam.clear();
  el.cameraGrid.innerHTML = "";

  if (names.length === 0) {
    const tile = document.createElement("article");
    tile.className = "camera-tile";
    tile.innerHTML =
      '<div class="tile-header"><h2 class="tile-cam-name">CAMERAS</h2></div>' +
      '<div class="camera-stage"><div class="no-signal-overlay" role="status">' +
      '<span class="no-signal-title">NO SIGNAL</span>' +
      '<span class="no-signal-sub">Waiting for live cameras…</span></div></div>';
    el.cameraGrid.appendChild(tile);
    return;
  }

  for (const cam of names) {
    state.bboxButtonsByCam.set(cam, new Map());

    const tile = document.createElement("article");
    tile.className = "camera-tile";
    tile.dataset.camera = cam;

    const header = document.createElement("div");
    header.className = "tile-header";
    const camName = document.createElement("h2");
    camName.className = "tile-cam-name";
    camName.textContent = cam.toUpperCase();
    const status = document.createElement("span");
    status.className = "tile-status";
    status.id = `status-${cam}`;
    status.textContent = "No signal";
    header.append(camName, status);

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
    nsSub.textContent = "Waiting for frame…";
    noSig.append(nsTitle, nsSub);

    stage.append(frameBox, noSig);
    tile.append(header, stage);
    el.cameraGrid.appendChild(tile);
  }
}

function setFocus(globalId, sourceCamera = null) {
  state.focusId = globalId === null ? null : resolveCanonicalId(globalId);
  if (state.focusId === null) {
    state.activeCamera = null;
  } else if (sourceCamera) {
    state.activeCamera = sourceCamera;
  }
  updateTopControls();
  reconcileIdentityButtons();
  pollOnce();
}

function showNoSignal(cam, ageSeconds) {
  const tile = document.querySelector(`[data-camera="${cam}"]`);
  const img = document.getElementById(`img-${cam}`);
  const overlay = document.getElementById(`overlay-${cam}`);
  const noSig = document.getElementById(`nosig-${cam}`);
  const nsSub = document.getElementById(`nosigsub-${cam}`);
  const status = document.getElementById(`status-${cam}`);
  const btnMap = state.bboxButtonsByCam.get(cam);

  if (tile) tile.classList.remove("is-target-visible");
  if (img) {
    img.removeAttribute("src");
    img.style.visibility = "hidden";
  }
  if (overlay && btnMap) {
    const focusedEl = document.activeElement;
    for (const [k, btn] of btnMap.entries()) {
      if (btn !== focusedEl) {
        btn.remove();
        btnMap.delete(k);
      }
    }
  }
  if (noSig) noSig.classList.remove("is-hidden");
  if (nsSub) {
    nsSub.textContent =
      ageSeconds !== null && ageSeconds !== undefined
        ? `Last frame ${ageSeconds.toFixed(1)} s ago`
        : "Camera unavailable";
  }
  if (status) {
    status.classList.remove("is-visible");
    status.classList.add("is-offline");
    status.textContent = "No signal";
  }
}

/**
 * Update clickable bounding-box buttons IN PLACE per camera, keyed by ID/track,
 * so clicks and keyboard focus are never dropped during polling.
 */
function reconcileOverlayButtons(cam, overlay, detections) {
  let btnMap = state.bboxButtonsByCam.get(cam);
  if (!btnMap) {
    btnMap = new Map();
    state.bboxButtonsByCam.set(cam, btnMap);
  }
  const focusedEl = document.activeElement;
  const keepKeys = new Set();

  for (const det of detections) {
    const key = det.global_id !== null ? `g:${det.global_id}` : `l:${det.local_id}`;
    keepKeys.add(key);

    let btn = btnMap.get(key);
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.className = "bbox-btn";
      btn.dataset.globalId = det.global_id !== null ? String(det.global_id) : "";
      btn.addEventListener("click", () => {
        if (btn.dataset.globalId) {
          setFocus(Number(btn.dataset.globalId), cam);
        }
      });
      btnMap.set(key, btn);
      overlay.appendChild(btn);
    }

    btn.dataset.globalId = det.global_id !== null ? String(det.global_id) : "";
    const [x1, y1, x2, y2] = det.bbox_norm;
    btn.style.left = `${x1 * 100}%`;
    btn.style.top = `${y1 * 100}%`;
    btn.style.width = `${Math.max(0.03, x2 - x1) * 100}%`;
    btn.style.height = `${Math.max(0.05, y2 - y1) * 100}%`;
    btn.setAttribute(
      "aria-label",
      `Focus ${det.label} (${det.shape}, ${det.color_name}) in ${cam}, ${det.status_label}`
    );
  }

  for (const [key, btn] of btnMap.entries()) {
    if (!keepKeys.has(key) && btn !== focusedEl) {
      btn.remove();
      btnMap.delete(key);
    }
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
    const status = document.getElementById(`status-${cam}`);
    if (!overlay || !status || !img) return;

    if (noSig) noSig.classList.add("is-hidden");
    if (frameBox && data.width > 0 && data.height > 0) {
      frameBox.style.aspectRatio = `${data.width} / ${data.height}`;
    }

    const params = new URLSearchParams({
      camera_id: cam,
      blur_method: state.blurMethod,
      show_trail: String(state.showTrail),
      full_trail: String(state.fullTrail),
      _: String(Date.now()),
    });
    if (state.focusId !== null) {
      params.set("focus_id", String(state.focusId));
    }
    img.src = `/api/frame?${params.toString()}`;
    img.style.visibility = "visible";

    reconcileOverlayButtons(cam, overlay, data.detections);

    let hasConfirmedFocused = false;
    for (const det of data.detections) {
      if (state.focusId !== null && det.global_id === state.focusId && det.confirmed) {
        hasConfirmedFocused = true;
      }
    }

    if (tile) {
      tile.classList.toggle("is-target-visible", state.focusId !== null && hasConfirmedFocused);
    }

    status.classList.remove("is-visible", "is-offline");
    if (state.focusId === null) {
      status.textContent = `${data.detections.length} in view`;
    } else if (hasConfirmedFocused) {
      status.classList.add("is-visible");
      status.textContent = `G${String(state.focusId).padStart(4, "0")} visible`;
    } else {
      status.textContent = "Blurred";
    }
  } catch (_err) {
    showNoSignal(cam, null);
  }
}

async function refreshMorePanel(seq) {
  if (state.focusId === null) {
    el.selectedIdBox.innerHTML =
      '<span class="muted-text">Everyone shown. Click a person or ID button to focus.</span>';
    el.metaCurrentCam.textContent = "—";
    el.metaLastSeen.textContent = "—";
    el.metaCameFrom.textContent = "—";
    el.cameraHistoryList.innerHTML =
      '<li class="muted-text">Select a person to see recent camera moves.</li>';
    return;
  }

  try {
    const q = new URLSearchParams({
      focus_id: String(state.focusId),
      full_trail: String(state.fullTrail),
    });
    if (state.activeCamera) {
      q.set("camera_id", state.activeCamera);
    }
    const res = await fetch(`/api/trail?${q.toString()}`, { cache: "no-store" });
    if (seq !== state.requestSeq) return;
    const data = await res.json();

    // If the matcher merged our focused ID into a new canonical ID, follow it.
    if (data.focus_id !== undefined && data.focus_id !== state.focusId) {
      state.focusId = data.focus_id;
      reconcileIdentityButtons();
    }

    el.selectedIdBox.innerHTML = "";
    const marker = document.createElement("span");
    marker.textContent = data.shape_symbol;
    marker.style.color = data.hex_color;
    marker.style.fontSize = "1.2rem";
    marker.setAttribute("aria-hidden", "true");

    const textWrap = document.createElement("div");
    const idLine = document.createElement("div");
    idLine.className = "selected-id-label";
    idLine.textContent = data.label;
    const metaLine = document.createElement("div");
    metaLine.className = "selected-id-meta";
    metaLine.textContent = `${data.color_name} ${data.shape}`;
    textWrap.append(idLine, metaLine);
    el.selectedIdBox.append(marker, textWrap);

    el.metaCurrentCam.textContent = data.visible_in.length > 0 ? data.visible_in.join(", ") : "Out of view";
    el.metaLastSeen.textContent = data.last_seen
      ? `${data.last_seen.camera_id} @ ${formatUnixClock(data.last_seen.timestamp)}`
      : "—";
    el.metaCameFrom.textContent = data.came_from ? data.came_from.note : "—";

    el.cameraHistoryList.innerHTML = "";
    const hist = data.camera_history || [];
    if (hist.length === 0) {
      el.cameraHistoryList.innerHTML = '<li class="muted-text">No camera moves yet.</li>';
    } else {
      for (const entry of hist) {
        const li = document.createElement("li");
        li.className = "history-item";
        const camSpan = document.createElement("span");
        camSpan.textContent = entry.camera_id;
        const timeSpan = document.createElement("span");
        timeSpan.textContent = formatUnixClock(entry.enter_time);
        li.append(camSpan, timeSpan);
        el.cameraHistoryList.appendChild(li);
      }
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
    state.redirects = data.redirects || {};
    state.identities = data.identities || [];

    if (state.focusId !== null) {
      state.focusId = resolveCanonicalId(state.focusId);
    }

    ensureCameraTiles(data.cameras || []);
    updateTopControls();
    reconcileIdentityButtons();

    await Promise.all([
      ...state.cameras.map((cam) => refreshCamera(cam, seq)),
      refreshMorePanel(seq),
    ]);
  } catch (_err) {
    for (const cam of state.cameras) {
      showNoSignal(cam, null);
    }
  } finally {
    state.polling = false;
  }
}

function toggleMorePanel() {
  const isHidden = el.morePanel.hasAttribute("hidden");
  if (isHidden) {
    el.morePanel.removeAttribute("hidden");
    el.moreToggleBtn.setAttribute("aria-expanded", "true");
  } else {
    el.morePanel.setAttribute("hidden", "");
    el.moreToggleBtn.setAttribute("aria-expanded", "false");
  }
}

function init() {
  el.showEveryoneBtn.addEventListener("click", () => setFocus(null));
  el.moreToggleBtn.addEventListener("click", toggleMorePanel);
  el.blurMethod.addEventListener("change", (e) => {
    state.blurMethod = e.target.value;
    pollOnce();
  });
  el.showTrail.addEventListener("change", (e) => {
    state.showTrail = e.target.checked;
    pollOnce();
  });
  el.fullTrail.addEventListener("change", (e) => {
    state.fullTrail = e.target.checked;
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
