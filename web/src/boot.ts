// The matrix playground: edit A (and B), pick an operation, and the answer
// comes from the Rust library running as WebAssembly. A 2×2 A is also drawn
// as a transform of the plane, with the determinant as the signed area of the
// unit square's image; drag the arrow tips to change it.
import { load, type Engine, type M } from "./engine";
import type { Space, View3d } from "./mode3d";
import { loadScript } from "./vendor/scene-kit/load";

type Op = "det" | "inverse" | "rref" | "rank" | "trace" | "transpose" | "mul" | "mulvec";
const OPS: { id: Op; label: string; about: string; square?: true; b?: "matrix" | "vector" }[] = [
  { id: "det", label: "det A", square: true, about: "How much A scales area (2×2) or volume (3×3), by cofactor expansion. Zero means A flattens space and has no inverse." },
  { id: "inverse", label: "A⁻¹", square: true, about: "The matrix that undoes A: the adjugate (the transposed matrix of cofactors) divided by det A." },
  { id: "rref", label: "rref A", about: "Reduced row echelon form: Gaussian elimination with partial pivoting, each pivot scaled to 1." },
  { id: "rank", label: "rank A", about: "The number of independent rows, counted as the non-zero rows of the row echelon form." },
  { id: "trace", label: "tr A", square: true, about: "The sum of the diagonal, which is also the sum of the eigenvalues." },
  { id: "transpose", label: "Aᵀ", about: "Rows become columns." },
  { id: "mul", label: "A × B", b: "matrix", about: "Each entry is a row of A dotted with a column of B. B needs as many rows as A has columns." },
  { id: "mulvec", label: "A × v", b: "vector", about: "Where A sends the vector v: a mix of A's columns weighted by v." },
];

const PRESETS: Record<string, M> = {
  "scale ×2": [[2, 0], [0, 2]],
  "rotate 30°": [[0.866, -0.5], [0.5, 0.866]],
  shear: [[1, 1], [0, 1]],
  "flip": [[0, 1], [1, 0]],
  "flatten (singular)": [[1, 2], [2, 4]],
  "3×3 example": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
  "rank 2": [[1, 2, 0, 0], [2, 4, 0, 0], [-1, 2, 1, 1]],
  "4×4": [[8, 5, -2, 4], [4, 2.5, 20, 4], [8, 5, 1, 4], [28, -4, 17, 1]],
};

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const fmt = (v: number) => {
  if (!Number.isFinite(v)) return String(v);
  const r = Math.round(v * 1e4) / 1e4;
  return Object.is(r, -0) ? "0" : String(r);
};
const shape = (rows: number, cols: number, fill = 0): M => Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => (fill === 1 && r === c ? 1 : 0)));
const resize = (m: M, rows: number, cols: number): M => Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => m[r]?.[c] ?? (r === c ? 1 : 0)));

const state = { a: [[2, 1], [1, 3]] as M, b: [[1, 0], [0, 1]] as M, v: [1, 1], op: "det" as Op, space: false };
let engine: Engine;

// --- matrix editors -------------------------------------------------------

function editor(host: HTMLElement, name: string, get: () => M, set: (m: M) => void) {
  const m = get();
  host.style.setProperty("--cols", String(m[0].length));
  host.replaceChildren(...m.flatMap((row, r) => row.map((v, c) => {
    const input = document.createElement("input");
    input.type = "text";
    input.inputMode = "decimal";
    input.value = fmt(v);
    input.setAttribute("aria-label", `${name} row ${r + 1} column ${c + 1}`);
    input.addEventListener("input", () => {
      const n = Number(input.value.replace(",", "."));
      input.toggleAttribute("aria-invalid", input.value.trim() === "" || !Number.isFinite(n));
      if (input.value.trim() === "" || !Number.isFinite(n)) return;
      const next = get().map((row) => row.slice());
      next[r][c] = n;
      set(next);
      update(false);
    });
    input.addEventListener("focus", () => input.select());
    return input;
  })));
}

function sizeSelect(sel: HTMLSelectElement, value: number, onChange: (n: number) => void) {
  sel.replaceChildren(...[1, 2, 3, 4].map((n) => new Option(String(n), String(n), false, n === value)));
  sel.onchange = () => onChange(Number(sel.value));
}

function drawEditors() {
  const a = state.a, op = OPS.find((o) => o.id === state.op)!;
  sizeSelect($("#a-rows"), a.length, (n) => { state.a = resize(state.a, n, op.square ? n : state.a[0].length); if (op.square) drawEditors(); update(); });
  sizeSelect($("#a-cols"), a[0].length, (n) => { state.a = resize(state.a, op.square ? n : state.a.length, n); update(); });
  editor($("#a"), "A", () => state.a, (m) => (state.a = m));
  $("#b-card").hidden = !op.b;
  if (op.b === "matrix") {
    $("#b-title").textContent = "Matrix B";
    $("#b-size").hidden = false;
    sizeSelect($("#b-cols"), state.b[0].length, (n) => { state.b = resize(state.b, state.a[0].length, n); update(); });
    editor($("#b"), "B", () => state.b, (m) => (state.b = m));
  } else if (op.b === "vector") {
    $("#b-title").textContent = "Vector v";
    $("#b-size").hidden = true;
    editor($("#b"), "v", () => state.v.map((x) => [x]), (m) => (state.v = m.map((r) => r[0])));
  }
}

// --- results --------------------------------------------------------------

function table(m: M): HTMLElement {
  const t = document.createElement("div");
  t.className = "mat";
  t.style.setProperty("--cols", String(m[0]?.length ?? 1));
  for (const row of m) for (const v of row) { const s = document.createElement("span"); s.textContent = fmt(v); t.append(s); }
  return t;
}

function compute(): { value: number | M | null; note: string } {
  const { a, op } = { a: state.a, op: state.op };
  switch (op) {
    case "det": { const d = engine.det(a); return { value: d, note: d === 0 ? "Singular: A squashes space onto a line or a point." : a.length === 2 ? `The unit square becomes a parallelogram of area ${fmt(Math.abs(d))}${d < 0 ? ", flipped" : ""}.` : "" }; }
    case "inverse": { const inv = engine.inverse(a); return inv ? { value: inv, note: "A × A⁻¹ = I." } : { value: null, note: "A is singular (det A = 0), so it has no inverse." }; }
    case "rref": return { value: engine.rref(a), note: "" };
    case "rank": { const k = engine.rank(a); return { value: k, note: `${k} of ${a.length} rows are independent.` }; }
    case "trace": return { value: engine.trace(a), note: "" };
    case "transpose": return { value: engine.transpose(a), note: "" };
    case "mul": return { value: engine.mul(a, state.b), note: `${a.length}×${a[0].length} times ${state.b.length}×${state.b[0].length} gives ${a.length}×${state.b[0].length}.` };
    case "mulvec": return { value: engine.mulVec(a, state.v).map((x) => [x]), note: "" };
  }
}

function update(redrawEditors = true) {
  const op = OPS.find((o) => o.id === state.op)!;
  if (op.square && state.a.length !== state.a[0].length) state.a = resize(state.a, state.a.length, state.a.length);
  if (op.b === "matrix" && state.b.length !== state.a[0].length) state.b = resize(state.b, state.a[0].length, state.b[0]?.length ?? 2);
  if (op.b === "vector" && state.v.length !== state.a[0].length) state.v = Array.from({ length: state.a[0].length }, (_, i) => state.v[i] ?? 1);
  if (redrawEditors) drawEditors();
  $("#a-cols").toggleAttribute("disabled", !!op.square);
  document.querySelectorAll<HTMLButtonElement>("#ops button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.op === state.op)));

  $("#op-title").textContent = op.label;
  $("#op-about").textContent = op.about;
  const out = $("#result");
  try {
    const { value, note } = compute();
    out.replaceChildren(value === null ? text("no inverse") : typeof value === "number" ? text(fmt(value), "scalar") : table(value));
    $("#note").textContent = note;
    document.body.dataset.result = JSON.stringify(typeof value === "number" ? fmt(value) : value?.map((r) => r.map(fmt)) ?? null);
  } catch (e) {
    out.replaceChildren(text(String((e as Error).message ?? e)));
    $("#note").textContent = "";
    document.body.dataset.result = "error";
  }
  plane();
  history.replaceState(null, "", "#" + encode());
}

const text = (s: string, cls = "") => Object.assign(document.createElement("p"), { className: "value " + cls, textContent: s });

// --- the plane (2×2 A) ----------------------------------------------------

const canvas = () => $<HTMLCanvasElement>("#plane");
// Half-width of the view, in units: zoomed out so both arrows and the far
// corner of the parallelogram stay on screen, and held still while dragging.
let units = 3, held = false;
function fit() {
  if (held || state.a.length !== 2 || state.a[0].length !== 2) return;
  const [[a, b], [c, d]] = state.a;
  units = Math.max(3, Math.ceil(Math.max(...[a, b, c, d, a + b, c + d].map(Math.abs)) + 0.75));
}

function view() {
  const c = canvas(), r = c.getBoundingClientRect();
  const px = Math.min(r.width, r.height) / (2 * units);
  return { c, r, px, cx: r.width / 2, cy: r.height / 2 };
}

function plane() {
  const card = $("#plane-card");
  const square = state.a.length === state.a[0].length;
  const two = state.a.length === 2 && state.a[0].length === 2;
  card.dataset.mode = state.space ? "3d" : "2d";
  card.dataset.on = String(state.space ? square : two);
  $("#plane-title").textContent = state.space ? "A as a transform of space" : "A as a transform of the plane";
  $("#plane-off").textContent = state.space ? "Set A to a square matrix to draw it." : "Set A to 2×2 to draw it.";
  $("#btn3d").setAttribute("aria-pressed", String(state.space));
  if (state.space) return space(square);
  if (!two) return;
  fit();
  const { c, r, px, cx, cy } = view();
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  const g = c.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const css = getComputedStyle(document.documentElement);
  const col = (n: string) => css.getPropertyValue(n).trim();
  const [[a, b], [cc, d]] = state.a;
  const P = (x: number, y: number) => [cx + x * px, cy - y * px] as const;
  const T = (x: number, y: number) => P(a * x + b * y, cc * x + d * y);

  g.clearRect(0, 0, r.width, r.height);
  // the original grid, faint
  g.lineWidth = 1; g.strokeStyle = col("--border");
  const K = units * 3; for (let k = -K; k <= K; k++) { line(g, P(k, -K), P(k, K)); line(g, P(-K, k), P(K, k)); }
  // the transformed grid
  g.strokeStyle = col("--grid");
  for (let k = -K; k <= K; k++) { line(g, T(k, -K), T(k, K)); line(g, T(-K, k), T(K, k)); }
  // the unit square and its image
  const det = engine.det(state.a);
  g.fillStyle = det < 0 ? col("--flip-fill") : col("--area-fill");
  g.beginPath(); [T(0, 0), T(1, 0), T(1, 1), T(0, 1)].forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); g.fill();
  g.strokeStyle = col("--fg"); g.setLineDash([4, 4]);
  g.strokeRect(...P(0, 1), px, px);
  g.setLineDash([]);
  arrow(g, P(0, 0), T(1, 0), col("--i"), "î");
  arrow(g, P(0, 0), T(0, 1), col("--j"), "ĵ");
  const [mx, my] = T(0.5, 0.5);
  g.fillStyle = col("--fg"); g.font = `600 13px ${col("--mono")}`; g.textAlign = "center";
  g.fillText(`det ${fmt(det)}`, mx, my + 4);
}

function line(g: CanvasRenderingContext2D, [x0, y0]: readonly number[], [x1, y1]: readonly number[]) {
  g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
}

function arrow(g: CanvasRenderingContext2D, from: readonly number[], to: readonly number[], color: string, label: string) {
  g.strokeStyle = g.fillStyle = color; g.lineWidth = 3;
  line(g, from, to);
  g.beginPath(); g.arc(to[0], to[1], 9, 0, Math.PI * 2); g.fill();
  g.fillStyle = "#fff"; g.font = "600 12px sans-serif"; g.textAlign = "center"; g.fillText(label, to[0], to[1] + 4);
  g.lineWidth = 1;
}

function dragging() {
  const c = canvas();
  let which: 0 | 1 | null = null;
  const unit = (e: PointerEvent) => { const { r, px, cx, cy } = view(); return [(e.clientX - r.left - cx) / px, -(e.clientY - r.top - cy) / px]; };
  const snap = (v: number) => (Math.abs(v - Math.round(v * 4) / 4) < 0.06 ? Math.round(v * 4) / 4 : Math.round(v * 100) / 100);
  c.addEventListener("pointerdown", (e) => {
    if (state.a.length !== 2 || state.a[0].length !== 2) return;
    const [x, y] = unit(e), [[a, b], [cc, d]] = state.a;
    const di = Math.hypot(x - a, y - cc), dj = Math.hypot(x - b, y - d);
    const reach = 32 / view().px;
    which = di <= dj ? (di < reach ? 0 : null) : (dj < reach ? 1 : null);
    if (which !== null) { held = true; c.setPointerCapture(e.pointerId); e.preventDefault(); }
  });
  c.addEventListener("pointermove", (e) => {
    if (which === null) return;
    const [x, y] = unit(e).map(snap);
    const m = state.a.map((r) => r.slice());
    m[0][which] = x; m[1][which] = y;
    state.a = m;
    update();
  });
  const stop = () => { which = null; held = false; plane(); };
  c.addEventListener("pointerup", stop);
  c.addEventListener("pointercancel", stop);
}

// --- space (3D, an extra view loaded on demand) ---------------------------

let view3d: View3d | null = null, loading = false;

// Where A sends the point p of space. 2×2 and 1×1 leave the other axes alone;
// a 4×4 acts on (x, y, z, 1) and divides by w, so it can translate and project.
function image(p: number[]): number[] {
  const n = state.a.length;

  if (n === 4) {
    const [x, y, z, w] = engine.mulVec(state.a, [...p, 1]);

    return [x / w, y / w, z / w];
  }

  return [...engine.mulVec(state.a, p.slice(0, n)), ...p.slice(n)];
}

function space(square: boolean) {
  if (!view3d || !square) return;

  const css = getComputedStyle(document.documentElement);
  const col = (n: string) => css.getPropertyValue(n).trim();
  const n = state.a.length;
  const s: Space = {
    corners: window.matrix3d.CORNERS.map(image),
    basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(image),
    det: n <= 3 ? engine.det(state.a) : null,
    colors: { fg: col("--fg"), faint: col("--faint"), fill: col("--accent"), flip: col("--err"), i: col("--i"), j: col("--j"), k: col("--k"), bg: col("--bg") },
  };
  view3d.update(s);
}

async function setSpace(on: boolean) {
  if (loading) return;

  if (!on) {
    view3d?.dispose();
    view3d = null;
    state.space = false;
    update(false);

    return;
  }

  const btn = $("#btn3d");
  loading = true;
  btn.setAttribute("aria-busy", "true");
  try {
    await loadScript("mode3d.js");
    view3d = window.matrix3d.mount($("#space"));
    state.space = true;
  } catch (e) {
    $("#plane-off").textContent = String((e as Error).message ?? e);
  } finally {
    loading = false;
    btn.removeAttribute("aria-busy");
  }

  update(false);
}

// --- share links: #op=det&a=2,1;1,3&b=…&v=… ---------------------------------

const enc = (m: M) => m.map((r) => r.map(fmt).join(",")).join(";");
const dec = (s: string | null): M | null => {
  if (!s) return null;
  const m = s.split(";").map((r) => r.split(",").map(Number));
  const ok = m.length >= 1 && m.length <= 4 && m.every((r) => r.length === m[0].length && r.length <= 4 && r.every(Number.isFinite));
  return ok ? m : null;
};
function encode() {
  const p = new URLSearchParams({ op: state.op, a: enc(state.a) });
  const op = OPS.find((o) => o.id === state.op)!;
  if (op.b === "matrix") p.set("b", enc(state.b));
  if (op.b === "vector") p.set("v", state.v.map(fmt).join(","));
  if (state.space) p.set("m", "3d");
  return p.toString().replace(/%2C/g, ",").replace(/%3B/g, ";");
}
function decode() {
  const p = new URLSearchParams(location.hash.slice(1));
  const op = p.get("op") as Op | null;
  if (op && OPS.some((o) => o.id === op)) state.op = op;
  state.a = dec(p.get("a")) ?? state.a;
  state.b = dec(p.get("b")) ?? state.b;
  const v = dec(p.get("v"));
  if (v) state.v = v[0];
  return p.get("m") === "3d";
}

// --- start ----------------------------------------------------------------

async function main() {
  engine = await load();
  const open3d = decode();
  $("#ops").replaceChildren(...OPS.map((o) => {
    const b = document.createElement("button");
    b.dataset.op = o.id; b.textContent = o.label;
    b.onclick = () => { state.op = o.id; update(); };
    return b;
  }));
  const presets = $<HTMLSelectElement>("#presets");
  presets.append(...Object.keys(PRESETS).map((k) => new Option(k, k)));
  presets.onchange = () => { if (PRESETS[presets.value]) { state.a = PRESETS[presets.value].map((r) => r.slice()); if (state.a.length !== state.a[0].length && OPS.find((o) => o.id === state.op)!.square) state.op = "rank"; update(); } presets.value = ""; };
  $("#identity").onclick = () => { state.a = shape(state.a.length, state.a[0].length, 1); update(); };
  dragging();
  $("#btn3d").onclick = () => setSpace(!state.space);
  window.addEventListener("keydown", (e) => {
    if (e.key === "t" && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) && !e.metaKey && !e.ctrlKey) setSpace(!state.space);
  });
  new ResizeObserver(() => plane()).observe(canvas());
  window.addEventListener("hashchange", () => { if (decode() !== state.space) void setSpace(!state.space); update(); });
  document.querySelector<HTMLButtonElement>("[data-share]")!.onclick = async () => {
    const url = location.href;
    try { if (navigator.share) await navigator.share({ title: document.title, url }); else { await navigator.clipboard.writeText(url); $("[data-share]").textContent = "Copied"; } } catch { /* cancelled */ }
  };
  update();
  if (open3d) await setSpace(true);
  document.body.dataset.ready = "true";
}

// For tests: the engine, and a way to set the state directly.
Object.assign(globalThis, { mx: { get engine() { return engine; }, get view3d() { return view3d; }, state } });
main().catch((e) => { document.body.dataset.ready = "error"; $("#result").textContent = String(e); });
