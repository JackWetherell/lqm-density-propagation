// LQM E003 training monitor. Polls the small files a run writes and draws them.
// Signed quantities use one blue / dark / red scale; magnitudes use dark to aqua.
"use strict";

const C = { ink: "#e6edf3", muted: "#8b98a9", line: "#263041", blue: "#4c9df3", orange: "#f58a4b",
            aqua: "#2fd1a5", red: "#f0625d", grey: "#6b7686", violet: "#c792ea", yellow: "#e6c95c" };
const SERIES = [C.blue, C.orange, C.aqua, C.violet, C.yellow, C.red, "#7fb7ff", "#9aa4b2"];
const PHASES = ["quiet", "onset", "switch", "free"];
const $ = (id) => document.getElementById(id);
const state = { run: null, meta: null, offset: 0, scalars: [], moved: {}, showChange: true, selected: null,
                follow: true, shownEpoch: null, shown: null, charts: {}, lastUpdateSeen: 0, lastChange: Date.now(),
                weights: null, history: [], cursor: 1, selectedBlock: null, epoch: null, lastEpoch: null,
                pool: null, poolEpochs: null, poolCache: new Map(), film: null, sensFile: null, member: null };

// ---- helpers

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
function maxAbs(a) { let m = 0; for (let i = 0; i < a.length; i++) { const v = Math.abs(a[i]); if (v > m && isFinite(v)) m = v; } return m; }
function duration(s) {
  if (!isFinite(s) || s < 0) return "unknown";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${m} min` : (m ? `${m} min` : `${Math.round(s)} s`);
}
function signedColour(v) {
  if (!isFinite(v)) return [255, 255, 255];
  const t = Math.max(-1, Math.min(1, v)), a = Math.abs(t);
  const end = t < 0 ? [76, 157, 243] : [240, 98, 93], base = [18, 22, 30];
  return [0, 1, 2].map((i) => Math.round(base[i] + (end[i] - base[i]) * Math.pow(a, 0.75)));
}
function heatColour(v) {
  const t = Math.max(0, Math.min(1, v));
  const stops = [[10, 13, 18], [20, 96, 110], [47, 209, 165], [240, 255, 250]];
  const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i;
  return [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f));
}
// rows x columns values, one pixel each; `rows` may exceed the data, the rest is left dark.
function drawMap(canvas, values, rows, columns, scale, colour = signedColour, filled = rows) {
  canvas.width = columns; canvas.height = rows;
  const g = canvas.getContext("2d"), image = g.createImageData(columns, rows), s = scale || 1;
  for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) {
    const rgb = r < filled ? colour(values[r * columns + c] / s) : [10, 13, 18], p = 4 * (r * columns + c);
    image.data[p] = rgb[0]; image.data[p + 1] = rgb[1]; image.data[p + 2] = rgb[2]; image.data[p + 3] = 255;
  }
  g.putImageData(image, 0, 0);
}
// Line plot: series = [{y, colour, width, dash}], shared x. opts.log plots log10 of positive values.
function drawLines(canvas, x, series, opts = {}) {
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const g = canvas.getContext("2d"); g.scale(ratio, ratio); g.clearRect(0, 0, w, h);
  let floor = -Infinity;
  const tf = (v) => opts.log ? (v > 0 ? Math.max(Math.log10(v), floor) : NaN) : v;
  let lo = Infinity, hi = -Infinity;
  series.forEach((s) => s.y.forEach((v) => { const t = tf(v); if (isFinite(t)) { if (t < lo) lo = t; if (t > hi) hi = t; } }));
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  if (opts.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (opts.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
  if (opts.range !== undefined) { [lo, hi] = Array.isArray(opts.range) ? opts.range : [-opts.range, opts.range]; }
  if (opts.log) { hi = Math.ceil(hi); lo = Math.max(Math.floor(lo), hi - (opts.decades || 8)); }  // values below the floor are drawn at it
  if (hi === lo) { hi += 1; lo -= 1; }
  floor = lo;
  const pad = { l: 50, r: 8, t: 8, b: 20 }, pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const X = (v) => pad.l + (v - x[0]) / (x[x.length - 1] - x[0]) * pw, Y = (v) => pad.t + (hi - v) / (hi - lo) * ph;
  g.strokeStyle = C.line; g.lineWidth = 1; g.fillStyle = C.muted; g.font = "10px ui-monospace, monospace";
  const levels = opts.log ? Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((_, i, a) => a.length < 7 || i % 2 === 0) : [lo, (lo + hi) / 2, hi];
  levels.forEach((v) => {
    g.beginPath(); g.moveTo(pad.l, Y(v)); g.lineTo(w - pad.r, Y(v)); g.stroke(); g.textAlign = "right";
    g.fillText(opts.log ? "1e" + v : (Math.abs(v) < 1e-2 && v !== 0 ? v.toExponential(1) : v.toFixed(3)), pad.l - 4, Y(v) + 3);
  });
  g.textAlign = "center";
  (opts.ticks || [x[0], (x[0] + x[x.length - 1]) / 2, x[x.length - 1]]).forEach((v) => g.fillText(String(Math.round(v * 10) / 10), X(v), h - 5));
  if (opts.marker !== undefined) { g.strokeStyle = C.grey; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(opts.marker), pad.t); g.lineTo(X(opts.marker), pad.t + ph); g.stroke(); g.setLineDash([]); }
  g.save(); g.beginPath(); g.rect(pad.l, pad.t, pw, ph); g.clip();
  series.forEach((s) => {
    g.strokeStyle = s.colour; g.lineWidth = s.width || 1.6; g.setLineDash(s.dash || []);
    g.beginPath(); let open = false;
    s.y.forEach((v, i) => { const t = tf(v); if (!isFinite(t)) { open = false; return; } if (open) g.lineTo(X(x[i]), Y(t)); else { g.moveTo(X(x[i]), Y(t)); open = true; } });
    g.stroke();
  });
  g.restore();
  g.setLineDash([]);
}

// ---- the model diagram

function buildDiagram(meta) {
  const stages = meta.stages, bw = 150, bh = 96, gap = 18, top = 18, width = stages.length * (bw + gap) + 20, height = top + bh + 40;
  let svg = `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.grey}"/></marker></defs>`;
  stages.forEach((s, i) => {
    const x = 10 + i * (bw + gap), y = top;
    const count = s.parameters ? s.parameters.toLocaleString("en-GB") + " parameters" : "no parameters";
    const words = s.detail.split(" "), lines = [""];
    words.forEach((word) => { if ((lines[lines.length - 1] + " " + word).length > 27) lines.push(word); else lines[lines.length - 1] += (lines[lines.length - 1] ? " " : "") + word; });
    svg += `<g class="stage" data-id="${s.id}"><rect class="box" x="${x}" y="${y}" width="${bw}" height="${bh}" rx="8"/>
      <text x="${x + 10}" y="${y + 19}" font-weight="600">${s.label}</text><text class="shape" x="${x + 10}" y="${y + 36}">${s.shape}</text>
      ${lines.slice(0, 3).map((line, k) => `<text class="detail" x="${x + 10}" y="${y + 51 + 11 * k}">${line}</text>`).join("")}
      <text class="count" x="${x + 10}" y="${y + bh - 13}">${count}</text>
      <rect class="track" x="${x + 10}" y="${y + bh - 9}" width="${bw - 20}" height="4" rx="2"/><rect class="level" id="level-${s.id}" x="${x + 10}" y="${y + bh - 9}" width="0" height="4" rx="2"/></g>`;
    if (i) svg += `<path class="flow" d="M${x - gap} ${y + bh / 2}L${x - 2} ${y + bh / 2}"/>`;
  });
  const first = 10 + bw / 2, last = 10 + (stages.length - 1) * (bw + gap) + bw / 2;
  svg += `<path class="flow skip" d="M${first} ${top + bh + 2}L${first} ${top + bh + 22}L${last} ${top + bh + 22}L${last} ${top + bh + 4}"/>`;
  svg += `<text x="${(first + last) / 2}" y="${top + bh + 34}" text-anchor="middle" fill="${C.orange}" font-size="11">the incoming state (n, j) of the last row, in physical units, goes round the network to the update</text>`;
  $("diagram").innerHTML = svg + "</svg>";
  document.querySelectorAll(".stage").forEach((node) => node.addEventListener("click", () => {
    state.selected = node.dataset.id;
    document.querySelectorAll(".stage").forEach((n) => n.classList.toggle("selected", n === node));
    drawWeights();
  }));
  const s = meta.settings;
  $("params").textContent = `${meta.parameters.toLocaleString("en-GB")} parameters · peak rate ${s.learning_rate} · batch ${s.batch_trajectories} trajectories · ${meta.updates_per_epoch} updates per epoch · seed ${s.seed}`;
}
const STAGE_OF = (name) => name.startsWith("blocks.") ? "block" + name.split(".")[1] : (name === "marker" ? "embed" : name.split(".")[0]);

// ---- input -> model -> output: films of a pool of trajectories, one file per saved epoch

const LIVE_FRAME_MS = 80, CURSOR_FRAME_MS = 100, POOL_CACHE = 12;
const pad3 = (e) => String(e).padStart(3, "0");
function poolMember(index) {
  const m = state.pool.members[index];
  if (!m._rows) {
    m._rows = decode(m.rows).data; m._targets = decode(m.targets).data;
    const R = 383, row = (r) => m._rows.subarray(r * R, (r + 1) * R);
    // the maps are the token rows themselves: row 0 is the preparation [n0, 0, v0], row f + 1 holds frame f
    m._fn = new Float32Array(101 * 128); m._fj = new Float32Array(101 * 127); m._fv = new Float32Array(101 * 128);
    for (let r = 0; r <= 100; r++) {
      const q = row(r);
      m._fn.set(q.subarray(0, 128), r * 128); m._fj.set(q.subarray(128, 255), r * 127); m._fv.set(q.subarray(255, 383), r * 128);
    }
    const F = 0.01, T = m._targets;
    let zn = 0, zj = 0, nTop = 0;
    for (let k = 0; k < 100; k++) {
      for (let i = 0; i < 128; i++) zn = Math.max(zn, Math.abs(T[k * 255 + i]));
      for (let i = 128; i < 255; i++) zj = Math.max(zj, Math.abs(T[k * 255 + i]));
    }
    for (let i = 0; i < m._fn.length; i++) nTop = Math.max(nTop, m._fn[i]);
    m._nTop = Math.max(nTop, F); m._sj = Math.max(maxAbs(m._fj), F); m._vTop = Math.max(maxAbs(m._fv), F);
    m._rzn = 1.1 * Math.max(zn, F); m._rzj = 1.1 * Math.max(zj, F);
    m._rj = 1.1 * m._sj;
    m._row = row;
    m._drive = describeDrive(m);
  }
  return m;
}
// What perturbs a trajectory, read back from its own rows: u = (v0 + u) - v0 on each interval row.
function describeDrive(m) {
  const xs = state.xs, h = state.meta.scales.h_au, dx = xs[1] - xs[0], v0 = m._row(0).subarray(255, 383);
  const rows = Array.from({ length: 100 }, (_, k) => { const r = m._row(k + 1); return Array.from({ length: 128 }, (_, i) => r[255 + i] - v0[i]); });
  const same = (a, b) => a.every((v, i) => Math.abs(v - b[i]) <= 1e-9);
  const switches = [];                                  // intervals at which the drive changes, from rest
  rows.forEach((u, k) => { if (!same(u, k ? rows[k - 1] : u.map(() => 0))) switches.push(k); });
  const signed = (v, d) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
  const t = (k) => fix(k * h, 1);
  const field = (u) => `uniform field V = ${signed((u[127] - u[0]) / (xs[127] - xs[0]), 3)}·x Ha`;
  // A Gaussian's logarithm is a parabola, so three samples round the peak give its centre and height exactly.
  const peak = (u) => {
    let i = 1; for (let j = 1; j < 127; j++) if (u[j] > u[i]) i = j;
    const l = Math.log(u[i - 1]), c = Math.log(u[i]), r = Math.log(u[i + 1]), d = l - 2 * c + r;
    return d < 0 ? { x: xs[i] + dx * (l - r) / (2 * d), height: Math.exp(c - (r - l) ** 2 / (8 * d)) } : { x: xs[i], height: u[i] };
  };
  const bump = (u) => { const p = peak(u); return `${fix(p.height, 2)} Ha bump at x = ${signed(p.x, 2)} bohr`; };
  const [a, b] = switches;
  switch (m.drive) {
    case "C": return `${field(rows[0])}, on from t = 0`;
    case "L": return `${bump(rows[0])}, on from t = 0`;
    case "P": return `${field(rows[a])}, on for ${t(a)} ≤ t < ${t(b)} a.u.`;
    case "D": return `${bump(rows[a])} from t = ${t(a)}, then a second at x = ${signed(peak(rows[b].map((v, i) => v - rows[a][i])).x, 2)} bohr from t = ${t(b)} a.u.`;
    default: return switches.length ? "a drive" : "no perturbation";
  }
}
// The epoch whose file is shown: the newest when following, otherwise the latest saved at or before the chosen one.
function savedAtOrBefore(saved, epoch) {
  if (!saved || !saved.length) return null;
  if (epoch === null) return saved[saved.length - 1];
  let best = saved[0];
  for (const e of saved) if (e <= epoch) best = e;
  return best;
}
function poolFile(kind, epoch) {
  const cache = state.poolCache, key = `${kind}-${epoch}`;
  if (cache.has(key)) { const hit = cache.get(key); cache.delete(key); cache.set(key, hit); return hit; }
  const loading = getJSON(`/data/${state.run}/pool/${kind}-${pad3(epoch)}.json`).catch(() => null);
  cache.set(key, loading);
  while (cache.size > POOL_CACHE) cache.delete(cache.keys().next().value);
  return loading;
}
// Fetch the film and C files for the chosen epoch; a later call wins if two overlap.
async function selectPoolFiles() {
  if (!state.pool || !state.poolEpochs) return;
  const chosen = state.follow ? null : state.epoch;
  const filmEpoch = savedAtOrBefore(state.poolEpochs.films, chosen), sensEpoch = savedAtOrBefore(state.poolEpochs.sensitivity, chosen);
  if (state.film && state.film.epoch === filmEpoch && (state.sensFile ? state.sensFile.epoch : null) === sensEpoch) return;
  const ticket = (state.poolTicket = (state.poolTicket || 0) + 1), run = state.run;
  const [film, sens] = await Promise.all([filmEpoch === null ? null : poolFile("epoch", filmEpoch),
                                          sensEpoch === null ? null : poolFile("sensitivity", sensEpoch)]);
  if (ticket !== state.poolTicket || run !== state.run) return;
  state.film = film; state.sensFile = sens;
  syncSliders();
}
function pickMember() {
  const n = state.pool.members.length, previous = state.member;
  let next = Math.floor(Math.random() * n);
  if (n > 1 && next === previous) next = (next + 1 + Math.floor(Math.random() * (n - 1))) % n;
  state.member = next;
}
function tickLive() {
  if (!state.pool || !state.film) return;
  if (state.member === null || state.member === undefined || state.member >= state.pool.members.length) { pickMember(); state.liveK = null; }
  const m = poolMember(state.member);
  if (state.liveK === null || state.liveK === undefined) state.liveK = m.start;
  try { drawLive(m, state.member, state.liveK); } catch (error) { console.warn(error); }
  state.liveK += 1;
  if (state.liveK >= 100) { pickMember(); state.liveK = null; }   // a new trajectory, drawn at random
}
function drawLive(m, index, k) {
  const film = state.film.films[index], xs = state.xs, xl = state.xl, sc = state.meta.scales;
  if (!film._z) film._z = decode(film.z).data;
  // rows 0 … k + 1 are visible to the forecast from interval k
  drawMap($("h-n"), m._fn, 101, 128, m._nTop, heatColour, k + 2);
  drawMap($("h-j"), m._fj, 101, 127, m._sj, signedColour, k + 2);
  drawMap($("h-v"), m._fv, 101, 128, m._vTop, signedColour, k + 2);
  $("s-hn").textContent = `0 to ${fix(m._nTop, 3)} bohr⁻¹`; $("s-hj").textContent = `±${sci(m._sj)} a.u.`; $("s-hv").textContent = `±${fix(m._vTop, 2)} Ha`;
  const row = m._row(k + 1), rn = row.subarray(0, 128), rj = row.subarray(128, 255), rv = row.subarray(255, 383);
  drawMap($("r-n"), rn, 1, 128, m._nTop, heatColour);
  drawMap($("r-j"), rj, 1, 127, m._sj, signedColour);
  drawMap($("r-v"), rv, 1, 128, m._vTop, signedColour);
  $("s-row").textContent = `row ${k + 1}, position ${k}: max n ${fix(maxAbs(rn), 3)} bohr⁻¹ · max |j| ${sci(maxAbs(rj))} a.u. · min v ${fix(Math.min(...rv), 2)} Ha`;
  const phase = PHASES[m.phase[k]]; $("phase").textContent = phase; $("phase").className = "tag " + phase;
  const place = m.index === undefined ? m.split : `${m.split} index ${m.index} (of ${m.split_size})`;
  $("traj").textContent = `${place} · well family ${m.family} (${m.cls}) · perturbation ${m.drive}: ${m._drive}`;
  const z = film._z.subarray(k * 255, (k + 1) * 255), t = m._targets.subarray(k * 255, (k + 1) * 255);
  const zn = Array.from(z.subarray(0, 128)), zj = Array.from(z.subarray(128)), tn = Array.from(t.subarray(0, 128)), tj = Array.from(t.subarray(128));
  drawLines($("o-zn"), xs, [{ y: tn, colour: C.ink }, { y: zn, colour: C.orange, dash: [5, 3] }], { range: m._rzn, ticks: [-12, 0, 12] });
  drawLines($("o-zj"), xl, [{ y: tj, colour: C.ink }, { y: zj, colour: C.orange, dash: [5, 3] }], { range: m._rzj, ticks: [-12, 0, 12] });
  const hn = sc.h_au * sc.s_n, hj = sc.h_au * sc.s_j;
  // next density in full, on the same axis as the cuts below: 0 to the trajectory's peak
  drawLines($("o-n"), xs, [{ y: tn.map((v, i) => rn[i] + hn * v), colour: C.ink }, { y: zn.map((v, i) => rn[i] + hn * v), colour: C.orange, dash: [5, 3] }],
    { range: [-0.05 * m._nTop, 1.1 * m._nTop], ticks: [-12, 0, 12] });
  drawLines($("o-j"), xl, [{ y: tj.map((v, i) => rj[i] + hj * v), colour: C.ink }, { y: zj.map((v, i) => rj[i] + hj * v), colour: C.orange, dash: [5, 3] }], { range: m._rj, ticks: [-12, 0, 12] });
  let en = 0, ej = 0, cn = 0, cj = 0;
  for (let i = 0; i < 128; i++) { en += Math.abs(hn * (zn[i] - tn[i])); cn += Math.abs(hn * tn[i]); }
  for (let i = 0; i < 127; i++) { ej += Math.abs(hj * (zj[i] - tj[i])); cj += Math.abs(hj * tj[i]); }
  $("s-out").textContent = `one-step error ‖n̂ − n‖₁ ${sci(en)} against the true change ${sci(cn)} · ‖ĵ − j‖₁ ${sci(ej)} against ${sci(cj)}`;
  $("example").textContent = `${m.label} · ${m.cls} · drive ${m.drive} · ${m.split} · interval k = ${k} (t = ${fix(k * sc.h_au, 1)} a.u.) · weights at epoch ${state.film.epoch} (update ${state.film.update})`;
  const levels = Object.fromEntries(Object.entries(film.activation_rms).map(([id, o]) => {
    if (!o._d) o._d = decode(o).data; return [id, o._d[k + 1]]; }));
  const reference = Math.max(...Object.values(levels), 1e-12);
  Object.entries(levels).forEach(([id, value]) => { const bar = $("level-" + id); if (bar) bar.setAttribute("width", String(130 * Math.sqrt(value / reference))); });
  drawContributions(film, k + 1);
  drawSources(m, film, k + 1);
  drawSensitivity(index, k + 1);
  drawPatterns(m, film, k + 1);
}
// Every head's attention pattern for the film's trajectory, frame and epoch, in the Weights section.
function drawPatterns(m, film, query) {
  const host = $("attn-grid");
  $("attn-note").hidden = !!film.attention;
  if (!film.attention) { host.innerHTML = ""; return; }
  if (!film._a) film._a = decode(film.attention);
  const [blocks, heads, L] = film._a.shape, data = film._a.data;
  if (host.children.length !== blocks * heads) {
    host.innerHTML = "";
    for (let b = 0; b < blocks; b++) for (let h = 0; h < heads; h++) {
      const div = document.createElement("div"); div.className = "attncell";
      div.innerHTML = `<b>Block ${b + 1} · head ${h + 1}</b><canvas></canvas><small></small>`; host.appendChild(div);
    }
  }
  Array.from(host.children).forEach((div, cell) => {
    const offset = cell * L * L;
    drawMap(div.querySelector("canvas"), data.subarray(offset, offset + L * L), L, L, 1, codeHeat, query + 1);
    let total = 0, lag = 0;
    for (let r = 0; r <= query; r++) { const w = codeValue(data[offset + query * L + r]); total += w; lag += w * (query - r); }
    div.querySelector("small").textContent = total > 0 ? `newest looks back ${fix(lag / total, 1)} rows` : "";
  });
  $("attn-at").textContent = `${m.label} · interval k = ${query - 1} · weights at epoch ${state.film.epoch}`;
}
// B and C share one fixed log colour scale: 1e-4 is dark, 1 is white. The pool stores B as uint8 codes on it.
const LOG_FLOOR = -4;
const logLevel = (v) => (v > 0 ? Math.max(0, Math.min(1, (Math.log10(v) - LOG_FLOOR) / -LOG_FLOOR)) : 0);
const logHeat = (v) => heatColour(logLevel(v));
const codeHeat = (q) => heatColour(q / 255);
const codeValue = (q) => (q > 0 ? Math.pow(10, LOG_FLOOR * (1 - q / 255)) : 0);
const rowName = (r) => (r === 0 ? "preparation row" : `row ${r} (frame ${r - 1})`);
function contributionsOf(film) {
  if (!film._p) { film._p = decode(film.parts); film._w = decode(film.whole).data; }
  return film;
}
// B: one square matrix per block, rows changed (down) by the rows they read (across).
function drawContributions(film, query) {
  const host = $("contrib"), c = contributionsOf(film), [blocks, L] = c._p.shape;
  if (host.children.length !== blocks) {
    host.innerHTML = "";
    for (let b = 0; b < blocks; b++) {
      const div = document.createElement("div"); div.className = "attrow"; div.id = "contrib-block" + b;
      div.innerHTML = `<b>Block ${b + 1}</b><canvas></canvas><small></small>`; host.appendChild(div);
      div.addEventListener("click", () => { state.selectedBlock = state.selectedBlock === b ? null : b; markBlock(); });
    }
  }
  markBlock();
  for (let b = 0; b < blocks; b++) {
    const div = $("contrib-block" + b);
    drawMap(div.querySelector("canvas"), c._p.data.subarray(b * L * L, (b + 1) * L * L), L, L, 1, codeHeat, query + 1);
    div.querySelector("small").textContent = `newest: ${fix(c._w[b * L + query], 2)}`;
  }
}
function markBlock() {
  document.querySelectorAll("#contrib .attrow").forEach((div, i) => div.classList.toggle("selected", state.selectedBlock === i));
}
// The newest row's line of B, added over the blocks (or the block clicked), laid over the input maps.
function drawSources(m, film, query) {
  const c = contributionsOf(film), [blocks, L] = c._p.shape, total = new Float64Array(101);
  for (let b = 0; b < blocks; b++) {
    if (state.selectedBlock !== null && state.selectedBlock !== b) continue;
    for (let r = 0; r <= query; r++) total[r] += codeValue(c._p.data[(b * L + query) * L + r]);
  }
  const lit = Array.from(total, logLevel);
  drawOverlay($("a-n"), m._fn, 128, m._nTop, heatColour, query + 1, lit);
  drawOverlay($("a-j"), m._fj, 127, m._sj, signedColour, query + 1, lit);
  drawOverlay($("a-v"), m._fv, 128, m._vTop, signedColour, query + 1, lit);
  let best = 0;
  for (let r = 0; r < query; r++) if (total[r] > total[best]) best = r;
  const which = state.selectedBlock === null ? `all ${blocks} blocks added` : `block ${state.selectedBlock + 1}`;
  $("s-att").textContent = `${which} · largest earlier source: ${rowName(best)}, ${fix(total[best], 2)} · the newest row itself ${fix(total[query], 2)} · preparation row ${sci(total[0])}`;
}
// C: share of each forecast's dependence on each input row, end to end, at the nearest saved epoch.
function drawSensitivity(index, query) {
  const s = state.sensFile, film = s && s.films[index];
  $("sens-note").hidden = !!film;
  const canvas = $("sens");
  if (!film) { drawMap(canvas, [], 101, 101, 1, logHeat, 0); $("s-sens").textContent = ""; return; }
  if (!film._s) film._s = decode(film.shares);
  const L = film._s.shape[0], row = film._s.data.subarray(query * L, (query + 1) * L);
  drawMap(canvas, film._s.data, L, L, 1, logHeat, query + 1);
  let near = 0, far = 0;
  for (let r = 0; r < query; r++) { if (r >= query - 4) near += row[r]; else far += row[r]; }
  const pct = (v) => fix(100 * v, 1) + " %";
  const other = state.film && s.epoch !== state.film.epoch ? ` (the nearest saved; the film is at epoch ${state.film.epoch})` : "";
  const split = row[query] + near + far > 0
    ? `newest forecast: ${pct(row[query])} from its own row, ${pct(near)} from the 4 rows before, ${pct(far)} from further back`
    : "the forecast depends on no input yet (the readout starts at zero)";
  $("s-sens").textContent = `C at epoch ${s.epoch}, update ${s.update}${other} · ${split}`;
}
// The input map dimmed, each row blended towards the highlight colour by its level from 0 to 1.
function drawOverlay(canvas, values, columns, scale, colour, filled, lit) {
  canvas.width = columns; canvas.height = 101;
  const g = canvas.getContext("2d"), image = g.createImageData(columns, 101), DIM = 0.4;
  for (let r = 0; r < 101; r++) {
    const a = r < filled ? lit[r] : 0, top = heatColour(a), alpha = 0.85 * Math.pow(a, 0.75);
    for (let c = 0; c < columns; c++) {
      const under = r < filled ? colour(values[r * columns + c] / scale) : [10, 13, 18], p = 4 * (r * columns + c);
      for (let i = 0; i < 3; i++) image.data[p + i] = Math.round((1 - alpha) * DIM * under[i] + alpha * top[i]);
      image.data[p + 3] = 255;
    }
  }
  g.putImageData(image, 0, 0);
}

// ---- exact history beside autonomous

async function drawShowcase(epoch) {
  if (epoch === state.shownEpoch) return;
  state.shown = await getJSON(`/data/${state.run}/evaluation/epoch-${String(epoch).padStart(3, "0")}.json`);
  state.shownEpoch = epoch;
  $("show-at").textContent = `after epoch ${epoch}, update ${state.shown.update}`;
  const host = $("showcase"); host.innerHTML = "";
  state.shown.showcase.forEach((item, index) => {
    const info = state.meta.showcase[index];
    const dn = decode(info.dn), jj = decode(info.j), n0 = decode(info.n0).data;
    // the density is shown as n itself; the stored arrays hold n - n0, so add n0 back per site
    const absolute = (a) => { const out = new Float32Array(a.length); for (let i = 0; i < a.length; i++) out[i] = a[i] + n0[i % 128]; return out; };
    const SCALE_FLOOR = 0.01, sn = Math.max(maxAbs(dn.data), SCALE_FLOOR), sj = Math.max(maxAbs(jj.data), SCALE_FLOOR);
    const exn = decode(item.exact_dn), exj = decode(item.exact_j), aun = decode(item.auto_dn), auj = decode(item.auto_j);
    const block = document.createElement("div"); block.className = "show";
    block.innerHTML = `<div class="showhead"><b>${info.label}</b> <small>${info.cls} · drive ${info.drive} · ${info.split}</small></div>
      <div class="showmaps">${["Density n (maps 0 to peak; errors on the response scale ±max|n − n₀|)", "Current j"].map((field, f) => `<div class="field"><h4>${field}</h4><div class="four">
        <figure><figcaption>solver</figcaption><canvas></canvas></figure><figure><figcaption>exact-history error</figcaption><canvas></canvas></figure>
        <figure><figcaption>autonomous</figcaption><canvas></canvas></figure><figure><figcaption>autonomous error</figcaption><canvas></canvas></figure></div>
        <canvas class="plot cut"></canvas></div>`).join("")}
        <div class="field"><h4>Step error ‖q̂ − q‖₁ (log)</h4><canvas class="plot errs"></canvas><canvas class="plot errs"></canvas>
        <small><i class="k model"></i>autonomous <i class="k exact"></i>exact history <i class="k rest"></i>copy <i class="k lin"></i>linear <i class="k quad"></i>quadratic</small></div></div>`;
    host.appendChild(block);
    const maps = block.querySelectorAll(".four canvas");
    const minus = (a, b, offset) => { const out = new Float32Array(a.length); for (let i = 0; i < a.length; i++) out[i] = a[i] - b[i + offset]; return out; };
    // exact arrays hold frames 1..100; solver and autonomous hold 0..100
    const nSolver = absolute(dn.data), nAuto = absolute(aun.data), nTop = Math.max(maxAbs(nSolver), 1e-12);
    drawMap(maps[0], nSolver, 101, 128, nTop, heatColour); drawMap(maps[1], minus(exn.data, dn.data, 128), 100, 128, sn);
    drawMap(maps[2], nAuto, 101, 128, nTop, heatColour); drawMap(maps[3], minus(aun.data, dn.data, 0), 101, 128, sn);
    drawMap(maps[4], jj.data, 101, 127, sj); drawMap(maps[5], minus(exj.data, jj.data, 127), 100, 127, sj);
    drawMap(maps[6], auj.data, 101, 127, sj); drawMap(maps[7], minus(auj.data, jj.data, 0), 101, 127, sj);
    const errs = block.querySelectorAll(".errs"), steps = Array.from({ length: 100 }, (_, i) => i + 1);
    ["n", "j"].forEach((q, f) => {
      const lines = [{ y: Array.from(decode(item["auto_err_" + q]).data), colour: C.orange }, { y: Array.from(decode(item["exact_err_" + q]).data), colour: C.aqua }];
      if (info.baselines) [["copy", C.grey], ["linear", C.violet], ["quadratic", C.yellow]].forEach(([name, colour]) => {
        if (info.baselines[name]) lines.push({ y: Array.from(decode(info.baselines[name][q]).data), colour, width: 1, dash: [3, 3] }); });
      drawLines(errs[f], steps, lines, { log: true, ticks: [1, 50, 100] });
    });
    block.cuts = { dn, jj, exn, exj, aun, auj, sn, sj, n0, nTop };
  });
  drawCuts();
}
function drawCuts() {
  if (!state.shown) return;
  const f = state.cursor; $("cursor-at").textContent = `cursor at frame ${f} (t = ${(0.1 * f).toFixed(1)} a.u.)`;
  document.querySelectorAll(".show").forEach((block) => {
    const c = block.cuts; if (!c) return;
    const cuts = block.querySelectorAll(".cut");
    const frame = (a, width, index) => Array.from(a.data.subarray(index * width, (index + 1) * width));
    const plus0 = (a) => a.map((v, i) => v + c.n0[i]);
    drawLines(cuts[0], state.xs, [{ y: plus0(frame(c.dn, 128, f)), colour: C.ink }, { y: plus0(frame(c.exn, 128, f - 1)), colour: C.aqua, dash: [4, 3] },
      { y: plus0(frame(c.aun, 128, f)), colour: C.orange }], { range: [-0.05 * c.nTop, 1.1 * c.nTop], ticks: [-12, 0, 12] });
    drawLines(cuts[1], state.xl, [{ y: frame(c.jj, 127, f), colour: C.ink }, { y: frame(c.exj, 127, f - 1), colour: C.aqua, dash: [4, 3] },
      { y: frame(c.auj, 127, f), colour: C.orange }], { range: 1.1 * c.sj, ticks: [-12, 0, 12] });
  });
}

// ---- weights

const BLOCK_PARTS = { "attention.W_Q": "W_Q queries", "attention.W_K": "W_K keys", "attention.W_V": "W_V values",
                      "attention.out.weight": "W_O output", "mlp.0.weight": "MLP in", "mlp.2.weight": "MLP out" };
function weightLabel(name) {
  const inBlock = name.match(/^blocks\.(\d+)\.(.*)$/);
  if (inBlock) return `Block ${Number(inBlock[1]) + 1} · ${BLOCK_PARTS[inBlock[2]] || inBlock[2].replace(".weight", "")}`;
  return { "embed.weight": "Embedding W_E", "readout.weight": "Readout W_R" }[name] || name.replace(".weight", "");
}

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
    card.querySelector("b").textContent = weightLabel(layer.name);
    card.querySelector(".shape").textContent = `${layer.shape[0]} × ${layer.shape[1]} · ${state.showChange ? "change" : "weights"} ±${sci((state.showChange ? layer.dw : layer.w).scale)}`;
    card.querySelector(".numbers").textContent = `change ‖ΔW‖ ${sci(layer.absolute_moved)} · last step ${sci(layer.step)}`;
    const canvas = card.querySelector("canvas.hist"), ratio = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * ratio; canvas.height = canvas.clientHeight * ratio;
    const g = canvas.getContext("2d"), top = Math.max(...layer.histogram, 1), bw = canvas.width / layer.histogram.length;
    g.fillStyle = C.blue; layer.histogram.forEach((v, i) => { const height = v / top * canvas.height; g.fillRect(i * bw, canvas.height - height, bw - 1, height); });
  });
}

// ---- charts (uPlot)

function chart(id, series, opts = {}) {
  const host = $(id); host.innerHTML = "";
  const axis = { stroke: C.muted, grid: { stroke: C.line, width: 1 }, ticks: { stroke: C.line }, font: "11px system-ui", size: 54 };
  const plot = new uPlot({
    width: host.clientWidth || 420, height: 220, cursor: { drag: { x: true, y: false } }, scales: { x: { time: false }, y: opts.range ? { range: opts.range } : {} },
    axes: [{ ...axis, size: 30, label: opts.x || "epoch", labelSize: 16, labelFont: "11px system-ui", values: (u, t) => t.map((v) => v >= 1000 ? v / 1000 + "k" : v) },
           { ...axis, values: (u, ticks) => ticks.map((v) => opts.log ? (Number.isInteger(v) ? "1e" + v : "") : (v === 0 ? "0" : (Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4 ? v.toExponential(0) : String(+v.toPrecision(3))))) }],
    series: [{ label: opts.x || "epoch" }].concat(series.map((s, i) => ({ label: s.label, stroke: s.colour || SERIES[i % SERIES.length], width: s.width || 1.4, dash: s.dash,
      points: { show: !!s.points, size: 4 }, value: (u, v) => v == null ? "none" : (opts.log ? Math.pow(10, v).toExponential(2) : String(+v.toPrecision(4))) }))),
    legend: { live: true },
  }, [[]].concat(series.map(() => [])), host);
  state.charts[id] = plot;
  return plot;
}
const L10 = (v) => (v > 0 && isFinite(v) ? Math.log10(v) : null);
const val = (v) => (v === null || v === undefined || !isFinite(v) ? null : v);
function buildCharts(meta) {
  const tv = (label, colour, dash, points = true) => ({ label, colour, dash, points });
  chart("p-exact", [tv("train n", C.blue), tv("train j", C.aqua), tv("validation n", C.orange), tv("validation j", C.red),
    { label: "linear n", colour: C.violet, dash: [3, 4], width: 1 }, { label: "linear j", colour: C.violet, dash: [8, 4], width: 1 },
    { label: "quadratic n", colour: C.yellow, dash: [3, 4], width: 1 }, { label: "quadratic j", colour: C.yellow, dash: [8, 4], width: 1 }], { log: true });
  chart("p-roll", [tv("train R_n", C.blue), tv("train R_j", C.aqua), tv("validation R_n", C.orange), tv("validation R_j", C.red),
    { label: "frozen", colour: C.grey, dash: [3, 4], width: 1 }], { log: true });
  chart("p-score", [tv("validation", C.orange), tv("train", C.blue)], { log: true });
  chart("p-share", [tv("train n", C.blue), tv("train j", C.aqua), tv("validation n", C.orange), tv("validation j", C.red)], { range: [0, 1] });
  chart("p-phase", ["n", "j"].flatMap((q) => ["onset", "switch", "free", "quiet"].map((p, i) => ({ label: `${q} ${p}`, colour: SERIES[i], dash: q === "j" ? [6, 3] : undefined, points: true }))), { log: true });
  chart("p-branch", ["n", "j"].flatMap((q) => ["1", "4", "8"].map((s, i) => ({ label: `${q} after ${s}`, colour: [C.blue, C.aqua, C.orange][i], dash: q === "j" ? [6, 3] : undefined, points: true }))), { log: true });
  chart("p-drive", ["n", "j"].flatMap((q) => ["C", "P", "L", "D"].map((d, i) => ({ label: `${q} ${d}`, colour: SERIES[i], dash: q === "j" ? [6, 3] : undefined, points: true }))), { log: true });
  chart("p-mass", [tv("negative bulk", C.orange), tv("negative tail", C.red), tv("number error", C.blue)], { log: true });
  chart("p-cont", [tv("model bulk", C.orange), tv("model tail", C.red), { label: "solver bulk", colour: C.orange, dash: [4, 4], width: 1 }, { label: "solver tail", colour: C.red, dash: [4, 4], width: 1 }], { log: true });
  chart("p-feas", [tv("bulk links", C.orange), tv("tail links", C.red)]);
  chart("p-loss", [{ label: "loss" }, { label: "density" }, { label: "current" }], { log: true, x: "update" });
  chart("p-lr", [{ label: "learning rate", colour: C.aqua }], { x: "update" });
  state.gradParts = ["total", "embed", "marker"].concat(Array.from({ length: meta.config.blocks }, (_, i) => "blocks." + i), ["final_norm", "readout"]);
  chart("p-grad", state.gradParts.map((p) => ({ label: p.replace("blocks.", "block "), width: p === "total" ? 1.8 : 1.1 })), { log: true, x: "update" });
  state.movedParts = ["embed"].concat(Array.from({ length: meta.config.blocks }, (_, i) => "block" + i), ["readout"]);
  chart("p-moved", state.movedParts.map((p) => ({ label: p })), { x: "update" });
}
function thin(rows, limit = 4000) {
  if (rows.length <= limit) return rows;
  const step = Math.ceil(rows.length / limit), out = [];
  for (let i = 0; i < rows.length; i += step) out.push(rows[i]);
  if (out[out.length - 1] !== rows[rows.length - 1]) out.push(rows[rows.length - 1]);
  return out;
}
function updateCharts() {
  const rows = thin(state.scalars);
  if (rows.length) {
    const u = rows.map((r) => r.u);
    state.charts["p-loss"].setData([u, rows.map((r) => L10(r.loss)), rows.map((r) => L10(r.ln)), rows.map((r) => L10(r.lj))]);
    state.charts["p-lr"].setData([u, rows.map((r) => r.lr)]);
    state.charts["p-grad"].setData([u].concat(state.gradParts.map((p) => rows.map((r) => L10(p === "total" ? r.gn : (r.g || {})[p])))));
  }
  if (state.moved.updates) state.charts["p-moved"].setData([state.moved.updates].concat(state.movedParts.map((p) => state.moved[p] || [])));
  const h = state.history; if (!h.length) return;
  const e = h.map((x) => x.epoch), get = (f) => h.map((x) => { try { return f(x); } catch (err) { return null; } });
  const base = (name, q) => get((x) => L10(x.baselines.validation[name][q]));
  state.charts["p-exact"].setData([e, get((x) => L10(x.exact.train.n.all)), get((x) => L10(x.exact.train.j.all)), get((x) => L10(x.exact.validation.n.all)),
    get((x) => L10(x.exact.validation.j.all)), base("linear", "n"), base("linear", "j"), base("quadratic", "n"), base("quadratic", "j")]);
  const roll = (split, key) => get((x) => L10(x.rollout[split][key]));
  state.charts["p-roll"].setData([e, roll("train", "median_R_n"), roll("train", "median_R_j"), roll("validation", "median_R_n"), roll("validation", "median_R_j"), e.map(() => 0)]);
  state.charts["p-score"].setData([e, roll("validation", "score"), roll("train", "score")]);
  state.charts["p-share"].setData([e, get((x) => val(x.exact.train.n.share_switch_intervals)), get((x) => val(x.exact.train.j.share_switch_intervals)),
    get((x) => val(x.exact.validation.n.share_switch_intervals)), get((x) => val(x.exact.validation.j.share_switch_intervals))]);
  state.charts["p-phase"].setData([e].concat(["n", "j"].flatMap((q) => ["onset", "switch", "free", "quiet"].map((p) => get((x) => L10(x.exact.validation[q][p]))))));
  state.charts["p-branch"].setData([e].concat(["n", "j"].flatMap((q) => ["1", "4", "8"].map((s) => get((x) => L10(x.branches[q][s].median))))));
  state.charts["p-drive"].setData([e].concat(["n", "j"].flatMap((q) => ["C", "P", "L", "D"].map((d) => get((x) => L10(x.rollout.validation.by_drive[d][q].median))))));
  const phys = (key) => get((x) => L10(x.rollout.validation.physical[key].median));
  state.charts["p-mass"].setData([e, phys("negative_mass_bulk"), phys("negative_mass_tail"), phys("number_error")]);
  state.charts["p-cont"].setData([e, phys("continuity_rms_bulk"), phys("continuity_rms_tail"),
    get((x) => L10(x.rollout.validation.reference_continuity_rms.bulk.median)), get((x) => L10(x.rollout.validation.reference_continuity_rms.tail.median))]);
  state.charts["p-feas"].setData([e, get((x) => val(x.rollout.validation.physical.feasibility_violations_bulk.median)), get((x) => val(x.rollout.validation.physical.feasibility_violations_tail.median))]);
}

// ---- polling

async function loadRun(run) {
  state.run = run; state.liveK = null; state.offset = 0; state.scalars = []; state.moved = {}; state.shownEpoch = null; state.shown = null; state.history = [];
  state.follow = true; state.epoch = null; state.lastEpoch = null; state.pool = null; state.poolEpochs = null; state.poolCache = new Map();
  state.film = null; state.sensFile = null; state.member = null; state.poolTicket = (state.poolTicket || 0) + 1;
  $("weights").innerHTML = ""; $("contrib").innerHTML = ""; $("showcase").innerHTML = "";
  state.meta = await getJSON(`/data/${run}/meta.json`);
  state.pool = await getJSON(`/data/${run}/pool/index.json`).catch(() => null);   // the trajectories the film samples from
  state.xs = Array.from(decode(state.meta.x_sites).data); state.xl = Array.from(decode(state.meta.x_links).data);
  buildDiagram(state.meta); buildCharts(state.meta);
}
async function poll() {
  if (state.polling) return;                      // one poll at a time: the server queues only a few requests
  state.polling = true;
  try {
    const listed = (await getJSON("/api/runs")).runs, select = $("run");
    if (listed.join() !== Array.from(select.options).map((o) => o.value).join()) {
      select.innerHTML = listed.map((r) => `<option>${r}</option>`).join("");
      if (state.run && listed.includes(state.run)) select.value = state.run;
    }
    if (!listed.length) { $("state").textContent = "no run yet"; return; }
    // follow the newest run unless a run was picked by hand
    if (!state.run || !listed.includes(state.run) || (!state.pinned && listed[0] !== state.run)) {
      await loadRun(listed[0]); select.value = state.run;
    }
    const run = state.run;
    const [status, weights, index, poolEpochs] = await Promise.all([
      getJSON(`/data/${run}/status.json`).catch(() => null), getJSON(`/data/${run}/weights.json`).catch(() => null),
      getJSON(`/data/${run}/evaluation/index.json`).catch(() => null), getJSON(`/data/${run}/pool/epochs.json`).catch(() => null)]);
    if (run !== state.run) return;                // the run changed while these were loading
    state.poolEpochs = poolEpochs;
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
    $("live-note").hidden = !!state.pool;
    if (weights) { state.weights = weights; state.moved = weights.moved || {}; drawWeights(); }
    if (index) {
      state.history = index.history;
      const last = index.history[index.history.length - 1];
      $("score").textContent = last ? fix(last.rollout.validation.score, 4) : "none";
      $("best").textContent = index.best ? `${fix(index.best.score, 4)} at epoch ${index.best.epoch}` : "none";
      const epochs = index.history.map((x) => x.epoch);
      if (epochs.length) {
        state.lastEpoch = epochs[epochs.length - 1];
        if (state.follow) state.epoch = state.lastEpoch;
        syncSliders();
        await drawShowcase(state.epoch);
      }
    }
    await selectPoolFiles();
    updateCharts();
  } catch (error) { console.warn(error); } finally { state.polling = false; }
}

// ---- one chosen epoch for the model, input -> model -> output and exact-history sections

function syncSliders() {
  if (state.lastEpoch === null) return;
  const last = state.lastEpoch, chosen = state.follow ? last : Math.min(state.epoch ?? last, last);
  const filmEpoch = state.film ? state.film.epoch : null;
  document.querySelectorAll(".epoch-control").forEach((control) => {
    const range = control.querySelector(".epoch-range");
    range.min = 0; range.max = last; range.value = chosen;
    const note = control.dataset.part !== "show" && filmEpoch !== null && filmEpoch !== chosen ? ` · weights from epoch ${filmEpoch}, the nearest saved` : "";
    control.querySelector(".epoch-label").textContent = `epoch ${chosen}${note}`;
    control.querySelector(".follow-btn").classList.toggle("on", state.follow);
  });
}
let epochTimer = null;
function chooseEpoch(epoch) {
  state.follow = false; state.epoch = epoch; syncSliders();
  clearTimeout(epochTimer);
  epochTimer = setTimeout(() => { drawShowcase(epoch); selectPoolFiles(); }, 60);   // once the slider settles
}

$("run").addEventListener("change", (e) => { state.pinned = true; loadRun(e.target.value).then(poll); });
$("show-dw").addEventListener("click", () => { state.showChange = true; $("show-dw").classList.add("on"); $("show-w").classList.remove("on"); drawWeights(); });
$("show-w").addEventListener("click", () => { state.showChange = false; $("show-w").classList.add("on"); $("show-dw").classList.remove("on"); drawWeights(); });
document.querySelectorAll(".epoch-range").forEach((range) => range.addEventListener("input", (e) => chooseEpoch(Number(e.target.value))));
document.querySelectorAll(".follow-btn").forEach((button) => button.addEventListener("click", (e) => {
  e.preventDefault(); state.follow = true; syncSliders(); poll(); }));
window.addEventListener("resize", () => Object.entries(state.charts).forEach(([id, plot]) => plot.setSize({ width: $(id).clientWidth, height: 220 })));
setInterval(() => { state.cursor = state.cursor >= 100 ? 1 : state.cursor + 1; drawCuts(); }, CURSOR_FRAME_MS);
setInterval(tickLive, LIVE_FRAME_MS);
poll(); setInterval(poll, 1000);
