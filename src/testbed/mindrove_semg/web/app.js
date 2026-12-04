// Browser side of semg.server: plots the stream, drives the recording
// protocol (manual and automated, with the demo videos) and the Live
// prediction tab. All data handling happens in the Python server; see the
// message list at the top of semg/server.py.

const RATE = 500;
const NCH = 8;
const COLORS = ["#d7191c", "#2c7fb8", "#1a9850", "#984ea3", "#ff7f00", "#a6761d", "#e7298a", "#666666"];
// Every motion starts from the demo videos' pose: forearm held straight up,
// elbow resting, fingers pointing at the ceiling.
const MOTIONS = [
  ["nothing", "Nothing (relaxed)", "Forearm upright, hand relaxed, fingers pointing up. Don't move."],
  ["grasp", "Grasp", "Forearm upright. Squeeze your hand into a firm fist."],
  ["flexion", "Flexion", "Forearm upright, palm facing sideways. Bend your wrist toward the palm until the hand is level."],
  ["extension", "Extension", "Forearm upright, palm facing sideways. Bend your wrist back, away from the palm, until the hand is level."],
  ["pronation", "Pronation", "Forearm upright. Rotate it so the back of your hand faces you."],
  ["supination", "Supination", "Forearm upright. Rotate it so your palm faces you."],
  ["open", "Open", "Forearm upright. Open your hand from a fist, fingers straight and pointing up."],
  ["left", "Left", "Forearm upright, back of the hand facing you. Tilt your hand to the left (thumb side)."],
  ["right", "Right", "Forearm upright, back of the hand facing you. Tilt your hand to the right (little-finger side)."],
].map(([key, label, instructions]) => ({ key, label, instructions, video: `motions/${key}.mp4` }));

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};

let ws = null;
let status = null;
let paused = false;
const pendingRecords = new Map(); // id -> resolve

// ---------------------------------------------------------------- socket --
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => setPill($("conn"), "connected", "good");
  ws.onclose = () => {
    setPill($("conn"), "disconnected", "bad");
    for (const resolve of pendingRecords.values()) resolve({ ok: false, error: "Connection lost" });
    pendingRecords.clear();
    setTimeout(connect, 1500);
  };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "samples") onSamples(m.emg);
    else if (m.type === "status") onStatus(m);
    else if (m.type === "prediction") onPrediction(m);
    else if (m.type === "recorded") {
      const resolve = pendingRecords.get(m.id);
      pendingRecords.delete(m.id);
      if (resolve) resolve(m);
    } else if (m.type === "message") $("message").textContent = m.text;
  };
}
// true if the command went out (WebSocket.send itself returns undefined)
function send(cmd) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  ws.send(JSON.stringify(cmd));
  return true;
}

function setPill(el, text, cls) {
  el.textContent = text;
  el.className = "pill" + (cls ? " " + cls : "");
}

// ------------------------------------------------------------------ plot --
// Redrawn at most PLOT_FPS times a second and only when new samples arrived
// (or the window/scale/size changed), and not at all while the plot is
// scrolled out of view or the browser tab is hidden. Each pixel column is
// filled from that column's min to max sample, straight into an ImageData.
const MAXS = 10 * RATE;
const PLOT_FPS = 15; // plenty for eyeballing signal; halves GPU work vs 30
const buf = Array.from({ length: NCH }, () => new Float32Array(MAXS));
let head = 0; // total samples written
let dirty = true;

function onSamples(rows) {
  if (paused) return;
  let i = head % MAXS;
  for (const r of rows) {
    for (let c = 0; c < NCH; c++) buf[c][i] = r[c];
    if (++i === MAXS) i = 0;
  }
  head += rows.length;
  dirty = true;
}

const canvas = $("plot");
// A CPU-backed canvas: the traces are written as pixels into one ImageData
// and handed over once per frame. Stroking thousands of tiny segments made
// Chrome's GPU process run at ~90% of a core and stall the whole browser.
const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
const css = getComputedStyle(document.documentElement);
const plotBg = css.getPropertyValue("--plot-bg").trim();
const plotGrid = css.getPropertyValue("--plot-grid").trim();
// "#rrggbb" -> 0xAABBGGRR, the byte order of ImageData on little-endian machines
function packColor(hex) {
  const v = parseInt(hex.replace("#", ""), 16);
  return (0xff000000 | ((v & 0xff) << 16) | (v & 0xff00) | ((v >> 16) & 0xff)) >>> 0;
}
const BG_PX = packColor(plotBg), GRID_PX = packColor(plotGrid), TRACE_PX = COLORS.map(packColor);
let img = null, pix = null;
let colLo = new Float32Array(0), colHi = new Float32Array(0);
const chScale = new Float32Array(NCH);
let lastDraw = -Infinity;
for (const id of ["span", "scale"]) $(id).addEventListener("change", () => (dirty = true));
new ResizeObserver(() => (dirty = true)).observe(canvas);
let plotOnScreen = true;
new IntersectionObserver(([e]) => {
  plotOnScreen = e.isIntersecting;
  if (plotOnScreen) dirty = true;
}).observe(canvas);

function draw(now) {
  requestAnimationFrame(draw);
  if (!dirty || !plotOnScreen || document.hidden || now - lastDraw < 1000 / PLOT_FPS - 2) return;
  dirty = false;
  lastDraw = now;

  const dpr = window.devicePixelRatio || 1;
  const W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
  if (W < 2 || H < NCH * 4) return;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  if (!img || img.width !== W || img.height !== H) {
    img = ctx.createImageData(W, H);
    pix = new Uint32Array(img.data.buffer);
  }
  if (colLo.length < W) { colLo = new Float32Array(W); colHi = new Float32Array(W); }
  pix.fill(BG_PX);

  const n = Math.min(head, +$("span").value * RATE);
  const lane = H / NCH;
  const fixed = +$("scale").value;

  for (let c = 0; c < NCH; c++) {
    const top = Math.round(lane * c), bottom = Math.round(lane * (c + 1));
    const mid = (top + bottom) >> 1;
    pix.fill(GRID_PX, mid * W, mid * W + W);
    if (n === 0) { chScale[c] = fixed || 0; continue; }

    // pass 1: min/max per pixel column (each column also includes the
    // previous column's last sample, so adjacent columns join up)
    const ch = buf[c];
    let idx = (head - n) % MAXS, s = 0, prev = ch[idx], peak = 1;
    for (let x = 0; x < W; x++) {
      const end = Math.floor(((x + 1) * n) / W);
      let lo = prev, hi = prev;
      for (; s < end; s++) {
        const v = ch[idx];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        prev = v;
        if (++idx === MAXS) idx = 0;
      }
      colLo[x] = lo;
      colHi[x] = hi;
      if (hi > peak) peak = hi;
      if (-lo > peak) peak = -lo;
    }

    // pass 2: fill each column's lo..hi span with the channel colour,
    // clipped to the lane
    const scale = fixed || peak;
    chScale[c] = scale;
    const k = ((bottom - top) / 2 - 2) / scale;
    const yMin = top + 1, yMax = bottom - 2, px = TRACE_PX[c];
    for (let x = 0; x < W; x++) {
      let y0 = Math.round(mid - colHi[x] * k), y1 = Math.round(mid - colLo[x] * k);
      if (y0 < yMin) y0 = yMin; else if (y0 > yMax) y0 = yMax;
      if (y1 < yMin) y1 = yMin; else if (y1 > yMax) y1 = yMax;
      for (let y = y0, o = y0 * W + x; y <= y1; y++, o += W) pix[o] = px;
    }
  }
  ctx.putImageData(img, 0, 0);

  // labels: a handful of text draws on top, in CSS pixels
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = "11px system-ui";
  const laneCss = canvas.clientHeight / NCH;
  for (let c = 0; c < NCH; c++) {
    const top = laneCss * c;
    const label = `EMG${c}  ±${Math.round(chScale[c])} µV`;
    ctx.fillStyle = plotBg;
    ctx.fillRect(2, top + 2, ctx.measureText(label).width + 8, 15);
    ctx.fillStyle = COLORS[c];
    ctx.fillText(label, 6, top + 13);
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

// ---------------------------------------------------------------- status --
function onStatus(s) {
  status = s;
  setPill($("src"), `source ${s.source}`, s.error ? "bad" : "");
  const r = s.rate_hz;
  setPill($("rate"), r ? `${r.toFixed(0)} Hz` : "no data", !r ? "bad" : Math.abs(r - RATE) > 25 ? "warn" : "good");
  if (s.battery != null) {
    $("battery").hidden = false;
    setPill($("battery"), `battery ${Math.round(s.battery)}%`, s.battery < 20 ? "warn" : "");
  }
  setPill($("gaps"), `gaps ${s.gaps} · lost packets ${s.skips}`, s.gaps || s.skips ? "warn" : "");
  if (s.message) $("message").textContent = s.error ? s.error : s.message;
  $("fakeTabBtn").hidden = s.source !== "fake";

  const rms = $("rms");
  rms.innerHTML = "";
  (s.rms_uv || []).forEach((v, c) => {
    const d = document.createElement("div");
    const flat = s.flat && s.flat[c];
    d.className = flat ? "flat" : "";
    d.style.borderLeft = `4px solid ${COLORS[c]}`;
    d.textContent = `EMG${c} ${flat ? "FLAT" : v.toFixed(1) + " µV"}`;
    d.title = flat ? "No signal change: check contact / armband" : "RMS over the last 0.5 s";
    rms.appendChild(d);
  });

  fillSelect($("condition"), [...s.conditions, "custom"], $("condition").value || store.get("condition", "baseline"));
  renderSessionInfo();
  renderLive();
}

function fillSelect(sel, values, current, labels) {
  const key = values.join("|");
  if (sel.dataset.key !== key) {
    sel.innerHTML = values.map((v, i) => `<option value="${v}">${labels ? labels[i] : v}</option>`).join("");
    sel.dataset.key = key;
  }
  if (current != null && values.includes(current)) sel.value = current;
}

function condition() {
  const c = $("condition").value;
  return c === "custom" ? $("customCond").value.trim() : c;
}
function sessionFields() {
  return { subject: $("subject").value.trim(), session: $("session").value.trim(),
           condition: condition(), notes: $("notes").value.trim() };
}
function renderSessionInfo() {
  $("customWrap").hidden = $("condition").value !== "custom";
  if (!status) return;
  const { subject, session } = sessionFields();
  const s = status.sessions.find((x) => x.subject === subject && x.session === session);
  $("sessionInfo").textContent = s
    ? `Existing session: ${s.recordings} recordings, condition ${s.condition}`
    : subject && session ? "New session (created on first recording)" : "";
}

// ------------------------------------------------------------- recording --
let recId = 0;
function record(gesture, duration, set) {
  const id = ++recId;
  return new Promise((resolve) => {
    pendingRecords.set(id, resolve);
    const ok = send({ cmd: "record", id, gesture, duration, set, ...sessionFields() });
    if (!ok) {
      pendingRecords.delete(id);
      resolve({ ok: false, error: "Not connected" });
    }
  });
}

function checkSession() {
  const f = sessionFields();
  if (!f.subject || !f.session) return "Set the subject and session first.";
  if (!f.condition) return "Name the attack condition.";
  if (f.condition !== "baseline" && !f.condition.startsWith("attack_")) return "Custom conditions must start with attack_";
  return null;
}

$("mRecord").onclick = async () => {
  const err = checkSession();
  if (err) return ($("mStatus").textContent = err);
  const dur = +$("mDuration").value;
  $("mRecord").disabled = true;
  $("mStatus").textContent = `Recording ${dur} s...`;
  const r = await record($("mGesture").value, dur, +$("mSet").value || null);
  $("mRecord").disabled = false;
  $("mStatus").textContent = r.ok
    ? `Saved ${r.folder}/${r.file} (${r.samples} samples${r.gaps || r.skips
        ? `, ${r.gaps} gaps / ${r.skips} lost packets — consider re-recording` : ""})`
    : `Failed: ${r.error}`;
  $("mSet").value = "";
};

// Automated protocol: same sequence as adc-live's Automated tab.
let stopAuto = false;
// phase -> subject-facing label; the box outline colour comes from style.css
const PHASES = { idle: "Idle", cooldown: "Relax", relax: "Relax", recording: "Recording",
                 between: "Next motion", done: "Done", stopped: "Stopped" };
function setPhase(phase, count = "") {
  $("aBox").dataset.phase = phase;
  $("aPhase").textContent = PHASES[phase] || phase;
  $("aCount").textContent = count;
}
async function countdown(seconds, phase, text) {
  $("aMsg").textContent = text;
  for (let s = seconds; s > 0; s--) {
    if (stopAuto) return false;
    setPhase(phase, `${s}s`);
    await new Promise((r) => setTimeout(r, 1000));
  }
  return !stopAuto;
}
// Record while counting the capture down on screen. The count is the
// browser's clock; the saved length is set by the server (samples received).
async function recordWithCountdown(gesture, seconds, set) {
  const end = performance.now() + seconds * 1000;
  const tick = () => {
    const left = Math.ceil((end - performance.now()) / 1000);
    setPhase("recording", left > 0 ? `${left}s` : "saving");
  };
  tick();
  const timer = setInterval(tick, 100);
  try {
    return await record(gesture, seconds, set);
  } finally {
    clearInterval(timer);
  }
}
function showMotion(m) {
  $("aMotion").textContent = m.label;
  $("aInstr").textContent = m.instructions;
  const v = $("aVideo");
  if (!v.src.endsWith(m.video)) v.src = m.video;
  syncVideo();
}
// The demo video only plays while the Automated tab is showing in a visible
// browser tab; otherwise it is paused so Chrome stops decoding it.
function syncVideo() {
  const v = $("aVideo");
  const show = !$("tab-auto").hidden && !document.hidden && v.getAttribute("src");
  if (show && v.paused) v.play().catch(() => {});
  else if (!show && !v.paused) v.pause();
}
document.addEventListener("visibilitychange", () => {
  syncVideo();
  if (!document.hidden) dirty = true;
});

$("aStart").onclick = async () => {
  const err = checkSession();
  if (err) return ($("aMsg").textContent = err);
  const sets = +$("aSets").value, prep = +$("aPrep").value, cap = +$("aCap").value;
  stopAuto = false;
  $("aStart").disabled = true;
  $("aStop").disabled = false;
  let saved = 0, failed = 0;
  showMotion(MOTIONS[0]);
  $("aSet").textContent = "";
  let ok = await countdown(+$("aCool").value, "cooldown", "Get ready. Watch the first motion's video.");
  outer: for (let mi = 0; ok && mi < MOTIONS.length; mi++) {
    const m = MOTIONS[mi];
    showMotion(m);
    for (let set = 1; set <= sets; set++) {
      $("aSet").textContent = `Set ${set} / ${sets}`;
      if (!(await countdown(prep, "relax", `Relax. ${m.label} starts when the box turns red.`))) break outer;
      $("aMsg").textContent = "Move into the motion now and hold it until the countdown ends.";
      const r = await recordWithCountdown(m.key, cap, set);
      if (r.ok) saved++;
      else {
        failed++;
        $("aMsg").textContent = `Save failed: ${r.error}`;
        if (/subject|session|condition|recorded as/i.test(r.error)) break outer;
      }
      if (stopAuto) break outer;
    }
    if (mi < MOTIONS.length - 1 && +$("aBetween").value > 0) {
      showMotion(MOTIONS[mi + 1]);
      $("aSet").textContent = "";
      ok = await countdown(+$("aBetween").value, "between", `Next: ${MOTIONS[mi + 1].label}. Watch the video.`);
    }
  }
  setPhase(stopAuto ? "stopped" : "done");
  $("aSet").textContent = "";
  $("aMsg").textContent = `${saved} recordings saved${failed ? `, ${failed} failed` : ""}.`;
  $("aStart").disabled = false;
  $("aStop").disabled = true;
};
$("aStop").onclick = () => {
  stopAuto = true;
  send({ cmd: "cancel_record" });
};

// ------------------------------------------------------------------ live --
let replayScore = { file: null, preds: [], windows: 0, ok: 0, recs: 0, recsOk: 0 };
const SETTLE_S = 0.6; // predictions this soon after a replayed file starts still see the previous one

function onPrediction(p) {
  $("pGesture").textContent = p.gesture;
  $("pConf").textContent = `confidence ${(p.confidence * 100).toFixed(0)}% · raw ${p.raw_gesture}`;
  $("probs").innerHTML = MOTIONS.map(({ key }) => {
    const v = p.probs[key] || 0;
    return `<div class="prob"><span>${key}</span><div class="track"><div class="fill" style="width:${v * 100}%"></div></div><span class="val">${(v * 100).toFixed(0)}%</span></div>`;
  }).join("");

  if (status && status.source === "replay" && status.replay_truth) {
    const sc = replayScore;
    if (sc.file !== status.replay_file) {
      if (sc.preds.length) {
        const counts = {};
        sc.preds.forEach((g) => (counts[g] = (counts[g] || 0) + 1));
        const maj = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
        sc.recs++;
        sc.recsOk += maj === sc.truth ? 1 : 0;
      }
      Object.assign(sc, { file: status.replay_file, truth: status.replay_truth, preds: [] });
    }
    if (Date.now() / 1000 - status.replay_started > SETTLE_S) {
      sc.preds.push(p.raw_gesture);
      sc.windows++;
      sc.ok += p.raw_gesture === sc.truth ? 1 : 0;
    }
    $("replay").hidden = false;
    $("replayInfo").textContent = `Playing ${sc.truth} (${sc.file}). Windows ${sc.ok}/${sc.windows} correct` +
      (sc.windows ? ` (${((sc.ok / sc.windows) * 100).toFixed(0)}%)` : "") +
      `; recordings ${sc.recsOk}/${sc.recs} by majority.`;
  }
}

function renderLive() {
  const s = status;
  fillSelect($("lModels"), s.models, s.model ? s.model.name : $("lModels").value);
  $("lInfo").textContent = s.model
    ? `Loaded ${s.model.name}: ${s.model.subject}, ${s.model.recordings} recordings from ${s.model.sessions.join(", ")}` +
      (s.model.corrections ? `, ${s.model.corrections} corrected windows` : "") + ` (${s.model.created})`
    : "No model loaded.";
  $("lTrain").disabled = s.training;
  $("lApply").disabled = s.training || !s.pending_corrections;
  $("lPending").textContent = s.pending_corrections ? `${s.pending_corrections} windows pending` : "";

  const subject = $("subject").value.trim();
  const sessions = s.sessions.filter((x) => x.subject === subject);
  const box = $("lSessions");
  const key = subject + "|" + sessions.map((x) => x.session + x.recordings).join(",");
  if (box.dataset.key !== key) {
    const checked = new Set([...box.querySelectorAll("input:checked")].map((i) => i.value));
    const first = !box.dataset.key || !box.dataset.key.startsWith(subject + "|");
    box.innerHTML = sessions.length
      ? sessions.map((x) => `<label><input type="checkbox" value="${x.session}" ${
          (first ? x.condition === "baseline" : checked.has(x.session)) ? "checked" : ""}> ${x.session}
          <span class="hint">${x.condition}, ${x.recordings} rec.</span></label>`).join("")
      : `<span class="hint">No sessions for subject "${subject || "-"}" yet. Record baselines first.</span>`;
    box.dataset.key = key;
  }
}

$("lLoad").onclick = () => $("lModels").value && send({ cmd: "live_load", name: $("lModels").value });
$("lTrain").onclick = () => {
  const sessions = [...$("lSessions").querySelectorAll("input:checked")].map((i) => i.value);
  send({ cmd: "live_train", name: $("lName").value.trim() || $("subject").value.trim(),
         subject: $("subject").value.trim(), sessions });
};
$("lApply").onclick = () => send({ cmd: "apply_corrections" });
$("lDiscard").onclick = () => send({ cmd: "discard_corrections" });

// ------------------------------------------------------------------ misc --
$("markOn").onclick = () => send({ cmd: "marker", value: 1 });
$("markOff").onclick = () => send({ cmd: "marker", value: 2 });
$("pause").onclick = () => {
  paused = !paused;
  $("pause").textContent = paused ? "Resume" : "Pause";
};
$("fApply").onclick = () => send({ cmd: "fake", gesture: $("fGesture").value,
                                   attack_hz: +$("fHz").value, attack_uv: +$("fUv").value });

document.querySelectorAll(".tabs button").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab").forEach((t) => (t.hidden = t.id !== `tab-${b.dataset.tab}`));
    store.set("tab", b.dataset.tab);
    syncVideo();
  };
});

for (const sel of [$("mGesture"), $("fGesture")]) fillSelect(sel, MOTIONS.map((m) => m.key), null, MOTIONS.map((m) => m.label));
$("lCorrect").innerHTML = MOTIONS.map((m) => `<button data-g="${m.key}">${m.key}</button>`).join("");
$("lCorrect").onclick = (e) => e.target.dataset.g && send({ cmd: "correct", gesture: e.target.dataset.g });

for (const id of ["subject", "session", "notes", "customCond", "condition"]) {
  $(id).value = store.get(id, $(id).value) || $(id).value;
  $(id).addEventListener("input", () => { store.set(id, $(id).value); renderSessionInfo(); if (status) renderLive(); });
}
const lastTab = store.get("tab", "manual");
document.querySelector(`.tabs button[data-tab="${lastTab}"]`)?.click();

connect();
requestAnimationFrame(draw);
