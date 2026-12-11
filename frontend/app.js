"use strict";
const $ = (id) => document.getElementById(id);
const state = { data: null, layer: "rain", frame: 0, timer: null, map: null, overlay: null, fallback: null };

// ---- colour scales ---------------------------------------------------------
const RAIN = [[0.5,[0,0,0,0]],[2,[170,215,255,150]],[5,[90,170,240,190]],[10,[40,120,200,210]],
              [20,[255,220,60,225]],[35,[255,140,0,235]],[60,[210,40,40,245]],[100,[130,0,90,250]]];
const FLOOD = [[0.05,[0,0,0,0]],[0.1,[170,215,255,170]],[0.3,[70,150,230,200]],[0.6,[20,70,170,225]],[1.2,[10,20,110,245]]];
const ALERT = [[0,[0,0,0,0]],[1,[242,194,0,170]],[2,[239,125,0,200]],[3,[198,40,40,225]]];
const LV = ["Green","Yellow","Orange","Red"];
const LVCOL = ["#2e7d32","#f2c200","#ef7d00","#c62828"];

function colour(scale, v) {
  let c = [0, 0, 0, 0];
  for (const [t, col] of scale) if (v >= t) c = col;
  return c;
}

function paint(grid, scale) {
  const h = grid.length, w = grid[0].length, cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const c = colour(scale, grid[y][x]), o = (y * w + x) * 4;
    img.data.set(c, o);
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

// ---- map -------------------------------------------------------------------
function initMap(bounds) {
  if (window.L) {
    state.map = L.map("map", { zoomControl: true }).fitBounds(bounds);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
      { maxZoom: 14, attribution: "&copy; OpenStreetMap contributors" }).addTo(state.map);
  } else {
    state.fallback = document.createElement("img");
    state.fallback.style.cssText = "width:100%;height:100%;object-fit:contain;image-rendering:pixelated";
    $("map").appendChild(state.fallback);
  }
}

function drawOverlay(canvas) {
  const url = canvas.toDataURL();
  if (state.map) {
    if (state.overlay) state.map.removeLayer(state.overlay);
    state.overlay = L.imageOverlay(url, state.data.bounds, { opacity: 0.85 }).addTo(state.map);
  } else if (state.fallback) state.fallback.src = url;
}

// ---- rendering -------------------------------------------------------------
function render() {
  const d = state.data; if (!d) return;
  const f = d.frames[state.frame];
  let cv;
  if (state.layer === "rain") cv = paint(f.rain, RAIN);
  else if (state.layer === "flood") cv = paint(d.inundation.depth, FLOOD);
  else cv = paint(d.alerts.level_grid, ALERT);
  drawOverlay(cv);
  const sign = f.lead_min > 0 ? "+" : "";
  $("tlabel").textContent = `${f.kind === "observed" ? "Observed" : "Forecast"}  T${sign}${f.lead_min} min`;
  renderLegend();
}

function renderLegend() {
  const el = $("legend");
  if (state.layer === "alert") {
    el.innerHTML = '<div class="sw">' + LV.map((n, i) => `<span><i style="background:${LVCOL[i]}"></i>${n}</span>`).join("") + "</div>";
    return;
  }
  const sc = state.layer === "rain" ? RAIN : FLOOD, unit = state.layer === "rain" ? "mm/h" : "m";
  const stops = sc.slice(1).map(([t, c], i) => `rgb(${c[0]},${c[1]},${c[2]}) ${(i / (sc.length - 2)) * 100}%`);
  el.innerHTML = `<div class="ramp" style="background:linear-gradient(90deg,${stops.join(",")})"></div>` +
    `<div class="ticks"><span>${sc[1][0]}</span><span>${sc[sc.length - 1][0]} ${unit}</span></div>`;
}

function renderSummary() {
  const d = state.data, o = d.alerts.overall;
  const b = $("overall");
  b.textContent = `Overall: ${o.level_name}`; b.style.background = LVCOL[o.level];
  if (o.level === 1) b.style.color = "#222"; else b.style.color = "#fff";
  $("domain").textContent = `${d.domain} - engine: ${d.engine}`;
  const fc = d.frames.filter((x) => x.kind === "forecast");
  $("k-int").textContent = Math.max(...fc.map((x) => Math.max(...x.rain.flat()))).toFixed(0);
  $("k-depth").textContent = Math.max(...d.inundation.depth.flat()).toFixed(2);
  $("k-rmse").textContent = d.verification.rain_rmse_mm_hr.toFixed(1);
  const tb = document.querySelector("#zones tbody");
  tb.innerHTML = d.alerts.zones.map((z) =>
    `<tr><td>${z.zone}</td><td><span class="lvl l${z.level}">${z.level_name}</span></td>` +
    `<td>${z.max_intensity_mm_hr}</td><td>${z.accum_mm}</td><td>${z.max_depth_m}</td>` +
    `<td>${z.flooded_area_pct}</td><td>${z.peak_lead_min}</td><td class="msg">${z.message}</td></tr>`).join("");
}

// ---- data ------------------------------------------------------------------
async function load() {
  const id = $("scene").value, eng = $("engine").value;
  const r = await fetch(`/api/forecast/${id}?engine=${eng}`);
  if (!r.ok) { alert(await r.text()); return; }
  state.data = await r.json();
  if (!state.map && !state.fallback) initMap(state.data.bounds);
  const s = $("slider"); s.max = state.data.frames.length - 1;
  state.frame = state.data.frames.findIndex((x) => x.kind === "forecast");
  s.value = state.frame;
  renderSummary(); render();
}

async function init() {
  const [health, scenes] = await Promise.all([fetch("/api/health").then((r) => r.json()), fetch("/api/scenes").then((r) => r.json())]);
  $("engine").innerHTML = ["auto", ...health.engines].map((e) => `<option>${e}</option>`).join("");
  const sorted = scenes.slice().sort((a, b) => b.peak_mm_hr - a.peak_mm_hr);
  $("scene").innerHTML = sorted.map((s) => `<option value="${s.id}">${s.id} - peak ${s.peak_mm_hr} mm/h</option>`).join("");
  $("scene").onchange = $("engine").onchange = load;
  $("slider").oninput = (e) => { state.frame = +e.target.value; render(); };
  document.querySelectorAll("#layers button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#layers button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on"); state.layer = b.dataset.layer; render();
  });
  $("play").onclick = () => {
    if (state.timer) { clearInterval(state.timer); state.timer = null; $("play").textContent = "Play"; return; }
    $("play").textContent = "Pause";
    state.timer = setInterval(() => {
      state.frame = (state.frame + 1) % state.data.frames.length;
      $("slider").value = state.frame; render();
    }, 600);
  };
  await load();
}
init();
