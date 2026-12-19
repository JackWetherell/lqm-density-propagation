// LQM training monitor. Polls the small files a run writes and draws them.
// Signed quantities use one blue / dark / red scale; magnitudes use dark to aqua.
"use strict";

const C = { ink: "#e6edf3", muted: "#8b98a9", line: "#263041", blue: "#4c9df3", orange: "#f58a4b",
            aqua: "#2fd1a5", red: "#f0625d", grey: "#6b7686", bg: "#0a0d12" };
const SERIES = [C.blue, C.orange, C.aqua, "#c792ea", "#e6c95c", C.red, "#7fb7ff", "#9aa4b2"];
const $ = (id) => document.getElementById(id);
const state = { run: null, meta: null, offset: 0, scalars: [], moved: {}, showChange: true,
                selected: null, follow: true, epochs: [], shownEpoch: null, charts: {}, lastUpdateSeen: 0,
                lastChange: Date.now(), weights: null };

// ---- small helpers

function decode(o) {
  const bytes = Uint8Array.from(atob(o.b64), (c) => c.charCodeAt(0));
  const Type = { float32: Float32Array, int8: Int8Array, uint8: Uint8Array }[o.dtype];
  return { data: new Type(bytes.buffer), shape: o.shape };
}
async function getJSON(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(path + " " + response.status);
  return response.json();
}
const sci = (v) => (v === null || v === undefined || !isFinite(v)) ? "none" : (v === 0 ? "0" : v.toExponential(2));
const fix = (v, d = 3) => (v === null || v === undefined || !isFinite(v)) ? "none" : v.toFixed(d);
function maxAbs(a) { let m = 0; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > m) m = v; } return m; }
function duration(s) {
  if (!isFinite(s) || s < 0) return "unknown";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${m} min` : (m ? `${m} min` : `${Math.round(s)} s`);
}

// Signed value in [-1, 1] to blue / dark / red.
function signedColour(v) {
  const t = Math.max(-1, Math.min(1, v)), a = Math.abs(t);
  const end = t < 0 ? [76, 157, 243] : [240, 98, 93], base = [18, 22, 30];
  return [0, 1, 2].map((i) => Math.round(base[i] + (end[i] - base[i]) * Math.pow(a, 0.75)));
}
// Magnitude in [0, 1] to dark / aqua / white.
function heatColour(v) {
  const t = Math.max(0, Math.min(1, v));
  const stops = [[10, 13, 18], [20, 96, 110], [47, 209, 165], [240, 255, 250]];
  const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i;
  return [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
}
// Draw rows x columns values, one pixel each; CSS stretches the canvas.
function drawMap(canvas, values, rows, columns, scale, colour = signedColour, flip = false) {
  canvas.width = columns; canvas.height = rows;
  const context = canvas.getContext("2d"), image = context.createImageData(columns, rows);
  const s = scale || 1;
  for (let r = 0; r < rows; r++) {
    const target = flip ? rows - 1 - r : r;
    for (let c = 0; c < columns; c++) {
      const rgb = colour(values[r * columns + c] / s), p = 4 * (target * columns + c);
      image.data[p] = rgb[0]; image.data[p + 1] = rgb[1]; image.data[p + 2] = rgb[2]; image.data[p + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
}
// A simple line plot on a canvas: series = [{y, colour, width, dash}], shared x.
function drawLines(canvas, x, series, opts = {}) {
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const g = canvas.getContext("2d"); g.scale(ratio, ratio); g.clearRect(0, 0, w, h);
  let lo = Infinity, hi = -Infinity;
  series.forEach((s) => s.y.forEach((v) => { if (v < lo) lo = v; if (v > hi) hi = v; }));
  if (opts.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (opts.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
  if (hi === lo) { hi += 1; lo -= 1; }
  const pad = { l: 46, r: 8, t: 8, b: 20 }, pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const X = (v) => pad.l + (v - x[0]) / (x[x.length - 1] - x[0]) * pw, Y = (v) => pad.t + (hi - v) / (hi - lo) * ph;
  g.strokeStyle = C.line; g.lineWidth = 1; g.fillStyle = C.muted; g.font = "10px ui-monospace, monospace";
  for (let i = 0; i <= 2; i++) {
    const v = lo + (hi - lo) * i / 2; g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(w - pad.r, Y(v)); g.stroke();
    g.textAlign = "right"; g.fillText(Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : v.toFixed(3), pad.l - 4, Y(v) + 3);
  }
  g.textAlign = "center";
  (opts.ticks || [x[0], (x[0] + x[x.length - 1]) / 2, x[x.length - 1]]).forEach((v) => g.fillText(String(Math.round(v * 10) / 10), X(v), h - 5));
  series.forEach((s) => {
    g.strokeStyle = s.colour; g.lineWidth = s.width || 1.6; g.setLineDash(s.dash || []);
    g.beginPath(); s.y.forEach((v, i) => (i ? g.lineTo(X(x[i]), Y(v)) : g.moveTo(X(x[i]), Y(v)))); g.stroke();
  });
  g.setLineDash([]);
}
function drawBars(canvas, groups, labels) {
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const g = canvas.getContext("2d"); g.scale(ratio, ratio); g.clearRect(0, 0, w, h);
  const hi = Math.max(1e-12, ...groups.flatMap((s) => s.y)), pad = { l: 46, r: 8, t: 8, b: 20 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b, n = labels.length, slot = pw / n, bar = slot / (groups.length + 1);
  g.fillStyle = C.muted; g.font = "10px ui-monospace, monospace"; g.textAlign = "right";
  g.fillText(hi.toExponential(1), pad.l - 4, pad.t + 8); g.fillText("0", pad.l - 4, pad.t + ph);
  g.strokeStyle = C.line; g.beginPath(); g.moveTo(pad.l, pad.t + ph); g.lineTo(w - pad.r, pad.t + ph); g.stroke();
  groups.forEach((s, j) => { g.fillStyle = s.colour; s.y.forEach((v, i) => {
    const height = v / hi * ph; g.fillRect(pad.l + i * slot + (j + 0.5) * bar, pad.t + ph - height, bar * 0.9, height); }); });
  g.fillStyle = C.muted; g.textAlign = "center";
  labels.forEach((l, i) => g.fillText(l, pad.l + (i + 0.5) * slot, h - 5));
}

// ---- the model diagram, built from meta.json

function buildDiagram(meta) {
  const stages = meta.stages, main = stages.filter((s) => s.id !== "condition");
  const bw = 132, bh = 96, gap = 22, top = 18, width = main.length * (bw + gap) + 20, height = top + bh + 150;
  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.grey}"/></marker></defs>`;
  const at = {};
  const box = (s, x, y) => {
    at[s.id] = { x, y };
    const count = s.parameters ? s.parameters.toLocaleString("en-GB") + " parameters" : "no parameters";
    const words = s.detail.split(" "), lines = [""];
    words.forEach((word) => { if ((lines[lines.length - 1] + " " + word).length > 25) lines.push(word); else lines[lines.length - 1] += (lines[lines.length - 1] ? " " : "") + word; });
    return `<g class="stage" data-id="${s.id}"><rect class="box" x="${x}" y="${y}" width="${bw}" height="${bh}" rx="8"/>
      <text x="${x + 10}" y="${y + 19}" font-weight="600">${s.label}</text>
      <text class="shape" x="${x + 10}" y="${y + 36}">${s.shape}</text>
      ${lines.slice(0, 3).map((line, i) => `<text class="detail" x="${x + 10}" y="${y + 51 + 11 * i}">${line}</text>`).join("")}
      <text class="count" x="${x + 10}" y="${y + bh - 13}">${count}</text>
      <rect class="track" x="${x + 10}" y="${y + bh - 9}" width="${bw - 20}" height="4" rx="2"/>
      <rect class="level" id="level-${s.id}" x="${x + 10}" y="${y + bh - 9}" width="0" height="4" rx="2"/></g>`;
  };
  main.forEach((s, i) => { svg += box(s, 10 + i * (bw + gap), top); });
  main.slice(1).forEach((s, i) => { const a = at[main[i].id], b = at[s.id]; svg += `<path class="flow" d="M${a.x + bw} ${a.y + bh / 2}L${b.x - 2} ${b.y + bh / 2}"/>`; });
  const condition = stages.find((s) => s.id === "condition"), norm = at["final_norm"];
  if (condition && norm) {
    const cx = norm.x - bw - gap, cy = top + bh + 44;
    svg += box(condition, cx, cy);
    svg += `<path class="flow" d="M${cx + bw} ${cy + bh / 2}L${norm.x + bw / 2} ${cy + bh / 2}L${norm.x + bw / 2} ${norm.y + bh + 2}"/>`;
    svg += `<text x="${cx - 12}" y="${cy + bh / 2 - 6}" text-anchor="end" fill="${C.muted}" font-size="11">drive rows k+1 … k+7</text>`;
    svg += `<text x="${cx - 12}" y="${cy + bh / 2 + 8}" text-anchor="end" fill="${C.muted}" font-size="11">forecast h sees only rows before k+h</text>`;
    svg += `<path class="flow" d="M${cx - 8} ${cy + bh / 2 + 18}L${cx - 2} ${cy + bh / 2 + 18}" transform="translate(0,-18)"/>`;
  }
  $("diagram").innerHTML = svg + "</svg>";
  document.querySelectorAll(".stage").forEach((node) => node.addEventListener("click", () => {
    state.selected = node.dataset.id;
    document.querySelectorAll(".stage").forEach((n) => n.classList.toggle("selected", n === node));
    drawWeights();
    const first = document.querySelector(".layer.selected"); if (first) first.scrollIntoView({ behavior: "smooth", block: "center" });
  }));
  $("params").textContent = `${meta.parameters.total.toLocaleString("en-GB")} parameters · λ = ${meta.settings.consistency} · batch ${meta.settings.batch_pairs} pairs · seed ${meta.settings.seed}`;
}
const STAGE_OF = (name) => name.startsWith("blocks.") ? "block" + name.split(".")[1] : name.startsWith("condition") ? "condition" : name.split(".")[0];

// ---- the live window

function drawLive(live) {
  const hist = decode(live.y_hist), uh = decode(live.u_hist), uf = decode(live.u_future);
  const pa = decode(live.pred_a), pb = decode(live.pred_b), target = decode(live.target);
  const n0 = decode(live.n0).data, points = hist.shape[1], truth = target.data.subarray(0, 8 * points);
  const scale = Math.max(maxAbs(truth), maxAbs(hist.data), 1e-12);
  drawMap($("c-hist"), hist.data, 8, points, scale);
  const drive = new Float32Array(16 * points); drive.set(uh.data, 0); drive.set(uf.data, 8 * points);
  const driveScale = Math.max(maxAbs(drive), 1e-12);
  drawMap($("c-drive"), drive, 16, points, driveScale);
  drawMap($("c-pred"), pa.data, 8, points, scale);
  drawMap($("c-true"), truth, 8, points, scale);
  const error = new Float32Array(8 * points); for (let i = 0; i < error.length; i++) error[i] = pa.data[i] - truth[i];
  const errorScale = Math.max(maxAbs(error), 1e-12);
  drawMap($("c-err"), error, 8, points, errorScale);
  $("s-hist").textContent = `full scale ±${sci(scale)} bohr⁻¹`; $("s-pred").textContent = `same scale`;
  $("s-true").textContent = `same scale`; $("s-err").textContent = `full scale ±${sci(errorScale)} (${fix(errorScale / scale, 2)} of the response scale)`;
  $("s-drive").textContent = `full scale ±${sci(driveScale)} Ha`;
  const x = state.x, last = 7 * points, row = (a, r) => Array.from(a.subarray(r, r + points));
  const solver8 = row(truth, last), model8 = row(pa.data, last), second7 = row(pb.data, 6 * points);
  drawLines($("c-density"), x, [{ y: Array.from(n0), colour: C.grey, width: 1.2 }, { y: solver8.map((v, i) => v + n0[i]), colour: C.ink },
    { y: model8.map((v, i) => v + n0[i]), colour: C.orange, dash: [5, 3] }], { zero: true, ticks: [-12, -6, 0, 6, 12] });
  drawLines($("c-response"), x, [{ y: solver8, colour: C.ink }, { y: model8, colour: C.orange }, { y: second7, colour: C.blue, dash: [4, 3], width: 1.2 }],
    { symmetric: true, ticks: [-12, -6, 0, 6, 12] });
  drawBars($("c-bars"), [{ y: live.error_a, colour: C.orange }, { y: live.change, colour: C.grey }], ["1", "2", "3", "4", "5", "6", "7", "8"]);
  const e = live.example;
  $("example").textContent = `${e.label} · ${e.cls} · ${e.split_name} · start k = ${live.k} (t = ${fix(live.t_au, 2)} a.u.) · weights at update ${live.update}`;
  const reference = Math.max(...Object.values(live.activation_rms), 1e-12);
  Object.entries(live.activation_rms).forEach(([id, value]) => { const bar = $("level-" + id); if (bar) bar.setAttribute("width", String(112 * Math.sqrt(value / reference))); });
  drawAttention(live.attention);
}
function drawAttention(attention) {
  const host = $("attention");
  if (!host.children.length) {
    Object.keys(attention).forEach((name, i) => {
      const div = document.createElement("div"); div.className = "att"; div.id = "att-" + name;
      div.innerHTML = `<b>Block ${i + 1}</b><canvas class="mean"></canvas><div class="heads">${Array.from({ length: 8 }, () => "<canvas></canvas>").join("")}</div>`;
      host.appendChild(div);
    });
  }
  Object.entries(attention).forEach(([name, item]) => {
    const div = $("att-" + name), mean = decode(item.mean), frames = decode(item.frames);
    drawMap(div.querySelector("canvas.mean"), mean.data, mean.shape[0], mean.shape[1], 255, heatColour);
    div.querySelectorAll(".heads canvas").forEach((canvas, head) => {
      const part = frames.data.subarray(head * 64, head * 64 + 64);
      drawMap(canvas, part, 8, 8, Math.max(...part), heatColour);
    });
  });
}

// ---- weights

function drawWeights() {
  const weights = state.weights; if (!weights) return;
  const host = $("weights");
  $("weights-at").textContent = `at update ${weights.update}`;
  weights.layers.forEach((layer) => {
    let card = document.getElementById("layer-" + layer.name);
    if (!card) {
      card = document.createElement("div"); card.className = "layer"; card.id = "layer-" + layer.name;
      card.innerHTML = `<b></b><small class="shape"></small><canvas class="map"></canvas><canvas class="hist"></canvas><small class="numbers"></small>`;
      host.appendChild(card);
    }
    card.classList.toggle("selected", state.selected !== null && STAGE_OF(layer.name) === state.selected);
    const picture = decode(state.showChange ? layer.dw : layer.w);
    drawMap(card.querySelector("canvas.map"), picture.data, picture.shape[0], picture.shape[1], 127);
    card.querySelector("b").textContent = layer.name.replace("blocks.", "block ").replace(".weight", "");
    card.querySelector(".shape").textContent = `${layer.shape[0]} × ${layer.shape[1]} · ${state.showChange ? "change" : "weights"} ±${sci((state.showChange ? layer.dw : layer.w).scale)}`;
    card.querySelector(".numbers").textContent = `moved ${(100 * layer.moved).toFixed(1)} % · last step ${sci(layer.step)}`;
    const canvas = card.querySelector("canvas.hist"), ratio = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * ratio; canvas.height = canvas.clientHeight * ratio;
    const g = canvas.getContext("2d"), top = Math.max(...layer.histogram, 1), bw = canvas.width / layer.histogram.length;
    g.fillStyle = C.blue; layer.histogram.forEach((v, i) => { const height = v / top * canvas.height; g.fillRect(i * bw, canvas.height - height, bw - 1, height); });
  });
}
function recordMoved(weights) {
  const groups = {};
  weights.layers.forEach((layer) => { const stage = STAGE_OF(layer.name); (groups[stage] = groups[stage] || []).push(layer.moved); });
  const last = state.moved.updates && state.moved.updates[state.moved.updates.length - 1];
  if (last === weights.update) return;
  state.moved.updates = (state.moved.updates || []).concat([weights.update]);
  Object.entries(groups).forEach(([stage, values]) => {
    state.moved[stage] = (state.moved[stage] || []).concat([values.reduce((a, b) => a + b, 0) / values.length]);
  });
}

// ---- charts (uPlot)

function chart(id, series, opts = {}) {
  const host = $(id), width = host.clientWidth || 420;
  const axis = { stroke: C.muted, grid: { stroke: C.line, width: 1 }, ticks: { stroke: C.line }, font: "11px system-ui", size: opts.log ? 58 : 50 };
  const plot = new uPlot({
    width, height: 220, cursor: { drag: { x: true, y: false } },
    scales: { x: { time: false }, y: opts.log ? { distr: 3 } : {} },
    axes: [{ ...axis, size: 30, label: opts.x || "update", labelSize: 16, labelFont: "11px system-ui", values: (u, ticks) => ticks.map((v) => v >= 1000 ? v / 1000 + "k" : v) },
           { ...axis, values: (u, ticks) => ticks.map((v) => v === 0 ? "0" : (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4 ? v.toExponential(0) : String(+v.toPrecision(3)))) }],
    series: [{ label: opts.x || "update" }].concat(series.map((s, i) => ({ label: s.label, stroke: s.colour || SERIES[i % SERIES.length], width: s.width || 1.4, dash: s.dash, points: { show: !!s.points, size: 5 } }))),
    legend: { live: true },
  }, [[]].concat(series.map(() => [])), host);
  state.charts[id] = plot;
  return plot;
}
function thin(rows, limit = 4000) {
  if (rows.length <= limit) return rows;
  const step = Math.ceil(rows.length / limit), out = [];
  for (let i = 0; i < rows.length; i += step) out.push(rows[i]);
  if (out[out.length - 1] !== rows[rows.length - 1]) out.push(rows[rows.length - 1]);
  return out;
}
const positive = (v) => (v > 0 ? v : null);
function buildCharts(meta) {
  ["p-loss", "p-lr", "p-grad", "p-moved", "p-r", "p-score"].forEach((id) => { $(id).innerHTML = ""; });
  chart("p-loss", [{ label: "loss" }, { label: "fit" }, { label: "overlap" }], { log: true });
  chart("p-lr", [{ label: "learning rate", colour: C.aqua }]);
  const parts = ["total", "embed"].concat(Array.from({ length: meta.config.blocks }, (_, i) => "blocks." + i), ["condition_in", "condition_out", "readout"]);
  state.gradParts = parts;
  chart("p-grad", parts.map((p) => ({ label: p.replace("blocks.", "block "), width: p === "total" ? 1.8 : 1.1 })), { log: true });
  state.movedParts = ["embed"].concat(Array.from({ length: meta.config.blocks }, (_, i) => "block" + i), ["condition", "readout"]);
  chart("p-moved", state.movedParts.map((p) => ({ label: p })));
  const horizons = Object.keys(meta.goals);
  chart("p-r", horizons.map((h) => ({ label: `R(${h} a.u.)`, points: true })).concat(horizons.map((h, i) => ({ label: `goal ${h}`, colour: SERIES[i], dash: [3, 4], width: 0.8 }))), { x: "epoch", log: true });
  chart("p-score", [{ label: "selection score", colour: C.orange, points: true, width: 1.8 }, { label: "training loss", colour: C.blue, points: true }], { x: "epoch", log: true });
}
function updateCharts() {
  const rows = thin(state.scalars);
  if (rows.length) {
    const u = rows.map((r) => r.u);
    state.charts["p-loss"].setData([u, rows.map((r) => positive(r.loss)), rows.map((r) => positive(r.fit)), rows.map((r) => positive(r.overlap))]);
    state.charts["p-lr"].setData([u, rows.map((r) => r.lr)]);
    state.charts["p-grad"].setData([u].concat(state.gradParts.map((p) => rows.map((r) => positive(p === "total" ? r.gn : (r.g || {})[p])))));
  }
  if (state.moved.updates) state.charts["p-moved"].setData([state.moved.updates].concat(state.movedParts.map((p) => state.moved[p] || [])));
  const history = state.history || [];
  if (history.length) {
    const e = history.map((h) => h.epoch), goals = Object.values(state.meta.goals);
    state.charts["p-r"].setData([e].concat(goals.map((_, i) => history.map((h) => positive(h.medians[i]))), goals.map((g) => history.map(() => g))));
    state.charts["p-score"].setData([e, history.map((h) => positive(h.score)), history.map((h) => positive(h.train_loss))]);
  }
}

// ---- rollouts

async function drawRollouts(epoch) {
  if (epoch === state.shownEpoch) return;
  const content = await getJSON(`/data/${state.run}/validation/epoch-${String(epoch).padStart(3, "0")}.json`);
  state.shownEpoch = epoch;
  $("epoch-shown").textContent = `${epoch} · score ${fix(content.score, 4)}`;
  $("rollout-at").textContent = `after epoch ${epoch}, update ${content.update}`;
  const host = $("rollouts");
  host.innerHTML = `<div class="roll head"><span></span><span>Solver</span><span>Model, on its own predictions</span><span>Error (model − solver)</span></div>`;
  content.rollouts.forEach((item, index) => {
    const info = state.meta.rollouts[index], solver = decode(item.solver), model = decode(item.model);
    const frames = solver.shape[0], points = solver.shape[1], scale = item.scale || 1;
    const transpose = (a) => { const out = new Float32Array(a.length); for (let f = 0; f < frames; f++) for (let p = 0; p < points; p++) out[p * frames + f] = a[f * points + p]; return out; };
    const error = new Float32Array(solver.data.length); for (let i = 0; i < error.length; i++) error[i] = model.data[i] - solver.data[i];
    const row = document.createElement("div"); row.className = "roll";
    const r = item.R ? item.R.map((v) => fix(v, 3)).join("  ") : "not scored";
    row.innerHTML = `<div><b>${info.label}</b><small>${info.cls}</small><small>R at ${content.horizons.join(", ")} a.u.</small><small>${r}</small><small>scale ±${sci(scale)} bohr⁻¹</small></div><canvas></canvas><canvas></canvas><canvas></canvas>`;
    host.appendChild(row);
    const canvases = row.querySelectorAll("canvas");
    drawMap(canvases[0], transpose(solver.data), points, frames, scale, signedColour, true);
    drawMap(canvases[1], transpose(model.data), points, frames, scale, signedColour, true);
    drawMap(canvases[2], transpose(error), points, frames, scale, signedColour, true);
  });
}

// ---- polling

async function loadRun(run) {
  state.run = run; state.offset = 0; state.scalars = []; state.moved = {}; state.shownEpoch = null; state.history = [];
  $("weights").innerHTML = ""; $("attention").innerHTML = ""; $("rollouts").innerHTML = "";
  state.meta = await getJSON(`/data/${run}/meta.json`);
  state.x = Array.from(decode(state.meta.x_bohr).data);
  buildDiagram(state.meta); buildCharts(state.meta);
}
async function poll() {
  try {
    const listed = (await getJSON("/api/runs")).runs, select = $("run");
    if (listed.join() !== Array.from(select.options).map((o) => o.value).join()) {
      select.innerHTML = listed.map((r) => `<option>${r}</option>`).join("");
      if (state.run && listed.includes(state.run)) select.value = state.run;
    }
    if (!listed.length) { $("state").textContent = "no run yet"; return; }
    if (!state.run || !listed.includes(state.run)) await loadRun(listed[0]);
    const run = state.run;
    const [status, live, weights, index] = await Promise.all([
      getJSON(`/data/${run}/status.json`).catch(() => null), getJSON(`/data/${run}/live.json`).catch(() => null),
      getJSON(`/data/${run}/weights.json`).catch(() => null), getJSON(`/data/${run}/validation/index.json`).catch(() => null)]);
    const tail = await fetch(`/api/scalars/${run}?from=${state.offset}`, { cache: "no-store" });
    if (tail.ok) {
      state.offset = Number(tail.headers.get("X-Next-Offset") || state.offset);
      (await tail.text()).split("\n").forEach((line) => { if (line) state.scalars.push(JSON.parse(line)); });
    }
    if (status) {
      if (status.update !== state.lastUpdateSeen) { state.lastUpdateSeen = status.update; state.lastChange = Date.now(); }
      const stale = status.state === "running" && Date.now() - state.lastChange > 15000;
      const pill = $("state"); pill.textContent = stale ? "no updates for 15 s" : status.state; pill.className = "pill " + (stale ? "stale" : status.state);
      const planned = state.meta.planned_updates;
      $("update").textContent = `${status.update.toLocaleString("en-GB")} / ${planned.toLocaleString("en-GB")}`;
      $("epoch").textContent = `${status.epoch} / ${state.meta.settings.max_epochs}`;
      $("rate").textContent = status.updates_per_s ? status.updates_per_s.toFixed(1) : "none";
      $("progress").style.width = (100 * status.update / planned).toFixed(2) + "%";
      $("eta").textContent = status.state === "finished" ? "done" : (status.updates_per_s ? "≤ " + duration((planned - status.update) / status.updates_per_s) : "unknown");
      const lastRow = state.scalars[state.scalars.length - 1]; if (lastRow) $("loss").textContent = sci(lastRow.loss);
    }
    if (live) drawLive(live);
    if (weights) { state.weights = weights; recordMoved(weights); drawWeights(); }
    if (index) {
      state.history = index.history;
      $("best").textContent = index.best ? `${fix(index.best.score, 4)} at epoch ${index.best.epoch}` : "none";
      const epochs = index.history.map((h) => h.epoch), slider = $("epoch-slider");
      if (epochs.length) {
        slider.min = epochs[0]; slider.max = epochs[epochs.length - 1];
        if (state.follow) slider.value = epochs[epochs.length - 1];
        await drawRollouts(Number(slider.value));
      }
    }
    updateCharts();
  } catch (error) { console.warn(error); }
}

$("run").addEventListener("change", (e) => loadRun(e.target.value).then(poll));
$("show-dw").addEventListener("click", () => { state.showChange = true; $("show-dw").classList.add("on"); $("show-w").classList.remove("on"); drawWeights(); });
$("show-w").addEventListener("click", () => { state.showChange = false; $("show-w").classList.add("on"); $("show-dw").classList.remove("on"); drawWeights(); });
$("epoch-slider").addEventListener("input", (e) => { state.follow = false; $("follow").classList.remove("on"); drawRollouts(Number(e.target.value)); });
$("follow").addEventListener("click", () => { state.follow = true; $("follow").classList.add("on"); });
window.addEventListener("resize", () => Object.entries(state.charts).forEach(([id, plot]) => plot.setSize({ width: $(id).clientWidth, height: 220 })));
poll(); setInterval(poll, 1000);
