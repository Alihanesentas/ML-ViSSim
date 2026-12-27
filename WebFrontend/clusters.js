// The page that finds groups in points without labels.
import { ApiError, get, post } from "./api.js";
import { showTries } from "./clustertries.js";
import { EXAMPLES, FIRST, USUAL } from "./clusterexamples.js";
import { Plane } from "./clusterplane.js";
import { ClusterSpace } from "./clusterspace.js";
import { filmButton } from "./film.js";
import { element, short } from "./format.js";
import { plot } from "./plot.js";
import { showPages } from "./pages.js";
import { fill, slider } from "./slider.js";
import { offerTour } from "./tour.js";

const $ = (id) => document.getElementById(id);
const pick = (name, label, only) => ({ name, label, pick: true, only });
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const whole = { whole: true }, fine = { fine: true };
const blobs = { only: (p) => p.kind === "blobs" }, shapes = { only: (p) => !["blobs", "own"].includes(p.kind) }, made = { only: (p) => p.kind !== "own" };
const centred = { only: (p) => p.method !== "density" }, mixture = { only: (p) => p.method === "mixture" }, density = { only: (p) => p.method === "density" };
const CONTROLS = {
  "search-controls": [
    amount("groups", "Groups to find", 1, 8, { ...whole, ...centred }), pick("start", "First centres", centred.only),
    amount("seed", "Seed of the start", 0, 99, { ...whole, only: (p) => p.method !== "density" && p.start !== "own" }),
    pick("shape", "Group shape", mixture.only), amount("narrowest", "Smallest width allowed", 0.01, 0.5, { ...fine, ...mixture }), amount("most", "Steps at most", 1, 200, { ...whole, ...centred }),
    amount("near", "Near means closer than", 0.02, 1, { ...fine, ...density }), amount("enough", "Neighbours needed", 1, 30, { ...whole, ...density }),
  ],
  "data-controls": [
    pick("kind", "Shape"), amount("rows", "Points", 10, 600, { ...whole, ...made }), amount("noise", "Noise", 0, 1, { ...fine, ...shapes }),
    amount("blobs", "Blobs", 1, 8, { ...whole, ...blobs }), amount("spread", "Width", 0.02, 0.6, { ...fine, ...blobs }), amount("stretch", "Stretched, times", 1, 20, { ...fine, ...blobs }),
    amount("unlike", "Different widths", 0, 1, blobs), amount("uneven", "Different numbers", 0, 1, blobs),
    amount("strays", "Stray points", 0, 0.5, made), amount("data_seed", "Seed of the points", 0, 99, { ...whole, ...made }),
  ],
};
const METHODS = {
  means: "Every point joins its nearest centre, every centre moves to the middle of its points, and so on until nothing changes.",
  mixture: "Every group is a Gaussian. A point can belong to several groups in part, and each group takes the shape of its points (EM).",
  density: "A point with enough neighbours pulls them into its group, and they pull theirs. What nobody reaches stays alone.",
};

const state = { plan: structuredClone({ ...USUAL, ...FIRST }), choices: null, run: null, frame: 0, playing: false, only: undefined, cross: null };
const plane = new Plane($("plane"));
let space = null;

// ---- One search

const inSpace = () => !$("space").hidden;
let working = false, again = false;

/** Ask the backend for all steps with the present settings, then show them. */
async function find(then = () => setFrame(state.run.count - 1)) {
  again = true;
  find.then = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  try {
    while (again) {
      again = false;
      const plan = structuredClone(state.plan), run = missing(plan) ? { points: plan.added } : await post("find_groups", { ...plan, surface: inSpace() });
      if (!again) take(run, plan);
    }
    say("");
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    working = false;
    document.body.removeAttribute("aria-busy");
  }
  if (again) return find(find.then);
  for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  if (state.run) find.then();
  remember();
}

/** How many points a person still has to add before there is anything to calculate. */
const missing = (plan) => (plan.kind === "own" ? Math.max((plan.method === "density" ? 1 : plan.groups) - plan.added.length, 0) : 0);

let quiet;
function say(text, bad = !!text) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  clearTimeout(quiet);
  if (text && !bad) quiet = setTimeout(() => say(""), 4000);
}

const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const floats = (text) => new Float32Array(bytes(text).buffer);

function take(answer, plan) {
  const { method } = plan, empty = !answer.settled && !answer.frames && !answer.events;
  const run = { reach: 2, ...answer, plan, method: empty ? "none" : method, enough: plan.enough, count: empty ? 1 : (answer.frames?.length ?? answer.events.length + 1) };
  for (const [name, read] of [["labels", bytes], ["owners", bytes], ["parts", floats], ["heights", floats], ["field", floats]]) if (answer[name] !== undefined) run[name] = read(answer[name]);
  const rows = run.points.length;
  run.labelsAt = {
    none: () => run.points.map(() => -1),
    means: (k) => run.labels.subarray(k * rows, (k + 1) * rows),
    mixture: (k) => run.points.map((_, i) => largest(partsOf(run, k, i))),
    density: (k) => {
      const labels = run.points.map(() => -1);
      for (const [point, , group] of run.events.slice(0, k)) labels[point] = group;
      return labels;
    },
  }[run.method];
  const { method: before } = state.run ?? {};
  state.run = run;
  $("time").max = Math.max(run.count - 1, 1);
  if (before !== run.method) $("groups").replaceChildren();
}

const partsOf = (run, k, i) => {
  const groups = run.frames[k].shares.length, at = (k * run.points.length + i) * groups;
  return run.parts.subarray(at, at + groups);
};
const largest = (list) => list.indexOf(Math.max(...list));

function remember() {
  const tab = document.querySelector("[role=tab][aria-selected=true]").id.slice(4);
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify({ ...state.plan, show: inSpace() ? "space" : "plane", tab }))}`);
}

// ---- One step

function setFrame(frame) {
  const { run } = state;
  if (!run) return;
  state.frame = Math.min(Math.max(frame, 0), run.count - 1);
  const k = Math.floor(state.frame), last = run.count - 1;
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.frame : k;
  $("time").setAttribute("aria-valuetext", `Step ${k}`);
  fill($("time"));
  $("now").textContent = `Step ${k} of ${last}`;
  if (state.shown?.run === run && state.shown.k === k) return;
  state.shown = { run, k };
  draw(k);
  // What it says belongs to one step.
  if (!$("tip").hidden) showTip(showTip.at);
  showFacts(run, k);
  drawCharts(k);
}

function draw(k = Math.floor(state.frame)) {
  const { run } = state;
  if (!run) return;
  if (!inSpace()) return plane.draw(run, k, { only: state.only, cross: state.cross, near: run.plan.near });
  if (!run.field?.length) return;
  space ??= new ClusterSpace($("surface"), $("labels"));
  if (space.run !== run) space.setRun(run);
  space.setFrame(k);
}

const groupsAt = (run, k) => new Set(run.labelsAt(k).filter((g) => g >= 0)).size;
const percent = (part) => `${(100 * part).toFixed(1)} %`;
const place = (at) => at.map((v) => short(Number(v.toFixed(3)))).join(", ");
const box = (value, text) => element("div", {}, element("strong", {}, value), element("span", {}, text));

function showFacts(run, k) {
  const frame = run.frames?.[k], { method } = run, agree = frame ? frame.agreement : run.agreements?.[k];
  const main = { means: () => box(short(frame.score, 5), "inertia"), mixture: () => box(short(frame.score, 5), "log-likelihood per point"), density: () => box(String(groupsAt(run, k)), k === run.count - 1 ? "groups" : "groups so far"), none: () => box("–", "") }[method]();
  $("scores").replaceChildren(main, box(agree === null || agree === undefined ? "–" : agree.toFixed(3), "agreement with the truth"));
  $("say").textContent = verdict(run, k);
  $("scale").textContent = { means: "Height: squared distance to the nearest centre", mixture: "Height: density of the mixture, as a square root", density: "Height: number of neighbours", none: "" }[inSpace() ? method : "none"];
  showGroups(run, k);
  const rows = {
    means: () => [["Rounds", String(Math.ceil((run.count - 1) / 2))], ["Largest move in this step", short(frame.moved, 3)], ["Points that changed group", String(frame.changed)]],
    mixture: () => [["Steps", String(run.count - 1)], ["Largest move in this step", short(frame.moved, 3)], ["BIC at the end", short(run.bic, 6)]],
    density: () => {
      const labels = run.labelsAt(k);
      return [["Points looked at", `${new Set(run.events.slice(0, k).map((e) => e[0])).size} of ${run.points.length}`], ["Core points", String(run.counts.filter((c) => c >= run.enough).length)], ["In no group", String(labels.filter((g) => g < 0).length)]];
    },
    none: () => [],
  }[method]();
  $("about").replaceChildren(...[...rows, ["Points", String(run.points.length)]].flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
}

function verdict(run, k) {
  const { method, count, settled, events, frames } = run, end = k === count - 1;
  if (method === "none") {
    const more = missing(run.plan);
    return `Click into the plane: ${more} more ${more === 1 ? "point is" : "points are"} needed.`;
  }
  if (method === "density") {
    if (!k) return "No point has been looked at yet.";
    if (end) return run.groups ? `Done: ${run.groups} ${run.groups === 1 ? "group" : "groups"}, found without being told how many.` : "No point has enough neighbours, so there is no group.";
    const [point, from, group, what] = events[k - 1];
    return {
      first: `Point ${point + 1} has enough neighbours and begins group ${group + 1}.`, core: `Point ${point + 1} is near point ${from + 1}, and has enough neighbours to go on from.`,
      edge: `Point ${point + 1} is near point ${from + 1}, but has too few neighbours: an edge of the group.`, stray: `Point ${point + 1} has too few neighbours. It stays alone unless a group reaches it.`,
    }[what];
  }
  const empty = frames[k].shares.filter((share) => share < 1e-9).length;
  const note = empty ? ` ${empty} ${empty === 1 ? "centre has" : "centres have"} no points.` : "";
  if (end && k) return (settled ? (method === "means" ? "Settled: another step would change nothing." : "Settled: the last step added less than a millionth.") : "Stopped at the largest number of steps, before it settled.") + note;
  return { start: "The first centres, and what belongs to them.", join: "Every point joins its nearest centre.", move: "Every centre moves to the middle of its points.", fit: "Every group takes the place and shape of its points, each counted as far as it belongs." }[frames[k].did] + note;
}

const MOST_LISTED = 10;
function showGroups(run, k) {
  let groups;
  if (run.frames) groups = run.frames[k].centres.map((centre, g) => ({ share: run.frames[k].shares[g], where: place(centre) }));
  else {
    const sizes = [];
    for (const g of run.labelsAt(k)) if (g >= 0) sizes[g] = (sizes[g] ?? 0) + 1;
    groups = Array.from(sizes, (size) => ({ share: size / run.points.length, where: `${size} points` }));
  }
  const list = $("groups"), shown = groups.slice(0, MOST_LISTED);
  $("groups-title").hidden = !groups.length;
  // The rows stay, so that a group remains marked while the steps go on.
  while (list.children.length > shown.length) list.lastChild.remove();
  shown.forEach(({ share, where }, g) => {
    const row = list.children[g]?.matches(".group") ? list.children[g] : element("div", { class: "group", onpointerenter: () => mark(g), onpointerleave: () => mark(undefined) }, element("i"), element("span", {}, `Group ${g + 1}`), element("span", { class: "where" }), element("span", { class: "share" }), element("span", { class: "bar" }));
    row.style.setProperty("--of", `var(--group-${(g % 8) + 1})`);
    row.style.setProperty("--part", `${100 * share}%`);
    row.children[2].textContent = where;
    row.children[3].textContent = percent(share);
    if (!row.parentElement) list.append(row);
  });
  if (groups.length > MOST_LISTED) list.lastChild.after(element("p", { class: "hint" }, `and ${groups.length - MOST_LISTED} more`));
}

function mark(group) {
  state.only = group;
  if (!inSpace()) draw();
}

// ---- Charts

const open = (name) => !$(`panel-${name}`).hidden;

function drawCharts(k) {
  const { run } = state;
  if (open("progress")) drawProgress(run, k);
  if (open("near") && run.distances) {
    const { near, enough } = run.plan;
    const inside = run.distances.filter((d) => d <= near).length;
    $("near-text").textContent = `Every point with its distance to neighbour number ${enough}, itself included, from the smallest to the largest. The ${inside} below the line are core points. A good line lies where the curve turns up.`;
    plot($("distances"), { x: { title: "Points, sorted", range: [1, run.points.length] }, y: { title: "Distance" }, lines: [{ name: "distance", color: "var(--run-1)", points: run.distances.map((d, i) => [i + 1, d]) }], references: [{ axis: "y", at: near, name: "near:" }], tooltip: true });
  }
  if (open("starts") || open("counts")) {
    showTries(run, { onstart: (start, seed) => adopt({ start, seed }, () => play(true)), ongroups: (groups) => adopt({ groups, ...(state.plan.start === "own" && { start: "spread" }) }), onproblem: say });
  }
}

function drawProgress(run, k) {
  const x = { title: "Step", range: [0, Math.max(run.count - 1, 1)] };
  const line = (name, list, color = "var(--run-1)") => ({ name, color, points: list.map((value, i) => [i, value]) });
  const spec = {
    means: () => ({ y: { title: "Inertia: the squared distances of all points to their centre" }, lines: [line("inertia", run.frames.map((f) => f.score))] }),
    mixture: () => ({ y: { title: "Log-likelihood per point" }, lines: [line("log-likelihood", run.frames.map((f) => f.score))] }),
    density: () => {
      const labels = run.points.map(() => -1);
      let inside = 0;
      const list = run.events.map(([point, , group]) => { inside += group >= 0 && labels[point] < 0; labels[point] = group; return inside; });
      return { y: { title: "Points that belong to a group" }, lines: [line("points", [0, ...list])] };
    },
    none: () => ({ y: { title: "" }, lines: [] }),
  }[run.method]();
  // Few steps are shown one by one.
  const dots = run.count <= 60 ? spec.lines.map(({ points, color }) => ({ points, color, radius: 2.5 })) : [];
  plot($("progress"), { ...spec, x, dots, cursor: k, tooltip: true });
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

// ---- Playback

let moving;
function play(on) {
  state.playing = on;
  cancelAnimationFrame(moving);
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("play-icon").setAttribute("d", on ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  if (!on || !state.run) return setFrame(Math.floor(state.frame));
  if (state.frame >= state.run.count - 1) setFrame(0);
  let before = performance.now();
  const tick = (now) => {
    // A few steps are shown slowly, many of them in about ten seconds.
    const pace = Math.min(600, 10000 / state.run.count) / Number($("speed").value);
    setFrame(state.frame + (now - before) / pace);
    before = now;
    if (state.frame >= state.run.count - 1) play(false);
    else moving = requestAnimationFrame(tick);
  };
  moving = requestAnimationFrame(tick);
}

// ---- The video

const flat = { canvas: $("plane"), labels: element("div", { hidden: true }), draw() { this.ondrawn?.(); } };
$("stage").append(flat.labels);

/** The steps once, from the first to the last, as a plane or as a surface. */
function filmOf() {
  const { run } = state, on = inSpace();
  if (!run || run.method === "none" || (on && !space)) return null;
  play(false);
  setFrame(0);
  const words = () => {
    const k = Math.floor(state.frame), frame = run.frames?.[k], name = state.choices.method.find((m) => m.name === run.method).label;
    const now = { means: () => `inertia ${short(frame.score)}`, mixture: () => `log-likelihood per point ${short(frame.score)}`, density: () => `${groupsAt(run, k)} groups` }[run.method]();
    return [{ color: "--run-1", text: `${name}, step ${k}: ${now}` }];
  };
  return { scene: on ? space : flat, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run || inSpace() !== on };
}

// ---- Settings

function changed(then) {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  find(then);
}

function adopt(settings, then) {
  Object.assign(state.plan, settings);
  showControls();
  changed(then);
}

function set(name, value) {
  const { plan, run } = state;
  plan[name] = value;
  // Centres that were put somewhere by hand fit only as many groups as there were.
  if (name === "groups" && plan.start === "own") plan.start = "spread";
  if (name === "start" && value === "own") {
    const first = run?.frames?.[Math.floor(state.frame)].centres;
    if (first?.length === plan.groups) plan.centres = first.map(rounded);
    else if (plan.centres.length !== plan.groups) plan.start = "spread";
  }
  if (["kind", "method", "start", "groups"].includes(name)) showControls(name);
  changed();
}

const rounded = (at) => at.map((v) => Number(v.toFixed(3)));

function showControls(from) {
  const { plan, choices } = state;
  for (const [id, controls] of Object.entries(CONTROLS)) {
    // A slider that is being dragged must stay the same element.
    if (from === "groups" && plan.start !== "own" && $("search-controls").querySelector("[aria-label='First centres']")?.value === plan.start) break;
    $(id).replaceChildren(...controls.filter(({ only }) => !only || only(plan)).map((control) => {
      const { name, label } = control;
      if (!control.pick) return slider(control, plan[name], (value) => set(name, value));
      return element("label", { class: "row" }, label, element("select", { "aria-label": label, onchange: (event) => set(name, event.target.value) },
        ...choices[name].map((c) => element("option", { value: c.name, selected: c.name === plan[name] }, c.label))));
    }));
  }
  for (const radio of document.getElementsByName("method")) radio.checked = radio.value === plan.method;
  $("method-text").textContent = METHODS[plan.method];
  $("clear").hidden = !plan.added.length;
  $("clear").textContent = `Remove my ${plan.added.length === 1 ? "point" : `${plan.added.length} points`}`;
  const dense = plan.method === "density";
  $("clicks").hidden = dense || inSpace();
  $("tab-near").hidden = !dense;
  $("tab-starts").hidden = $("tab-counts").hidden = dense;
  if (document.querySelector("[role=tab][aria-selected=true]").hidden) openTab("progress");
}

// ---- The plane as a place to click

const clicking = () => ($("clicks").hidden ? "add" : document.querySelector("[name=click]:checked").value);

function nearestCentre([x, y], within) {
  const centres = state.run?.frames?.[Math.floor(state.frame)].centres ?? [];
  const far = centres.map((centre) => { const at = plane.at(centre); return Math.hypot(at[0] - x, at[1] - y); });
  const g = far.indexOf(Math.min(...far));
  return far[g] <= within ? g : -1;
}

function nearestPoint([x, y], within) {
  let best = -1, least = within;
  state.run?.points.forEach((point, i) => {
    const at = plane.at(point), far = Math.hypot(at[0] - x, at[1] - y);
    if (far < least) [best, least] = [i, far];
  });
  return best;
}

const inside = (at) => at.every((v) => Math.abs(v) <= 5);

/** Add a point, or take one of the added points away again. Any other point says what it is. */
function click(x, y) {
  const { plan, run } = state, i = nearestPoint([x, y], 8), first = run.points.length - run.plan.added.length;
  if (i >= first) plan.added.splice(i - first, 1);
  else if (i >= 0) return showTip([x, y]);
  else {
    const at = rounded(plane.place(x, y));
    if (!inside(at) || plan.added.length >= 200) return;
    plan.added.push(at);
  }
  showControls();
  changed();
}

/** Start again from the centres as they are now, with one of them somewhere else. */
function moveCentre(g, at, then) {
  if (!inside(at)) return;
  const { plan } = state;
  plan.centres[g] = rounded(at);
  if (plan.start !== "own") { plan.start = "own"; showControls(); }
  changed(then);
}

function connectPlane() {
  const canvas = $("plane");
  let held = null;
  const where = (event) => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button || !state.run) return;
    const at = where(event), move = clicking() === "move", g = nearestCentre(at, move ? Infinity : 13);
    held = { from: at, g, moved: false };
    if (g < 0) return;
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("dragging");
    play(false);
    state.plan.centres = state.run.frames[Math.floor(state.frame)].centres.map(rounded);
    if (move) moveCentre(g, plane.place(...at), () => setFrame(0));
  });
  canvas.addEventListener("pointermove", (event) => {
    const at = where(event);
    if (!held || held.g < 0) return showTip(at);
    if (!held.moved && Math.hypot(at[0] - held.from[0], at[1] - held.from[1]) < 3) return;
    held.moved = true;
    moveCentre(held.g, plane.place(...at), () => setFrame(0));
  });
  canvas.addEventListener("pointerup", (event) => {
    const now = held, at = where(event);
    held = null;
    canvas.classList.remove("dragging");
    if (!now) return;
    if (now.g >= 0 && (now.moved || clicking() === "move")) return find(() => play(true));
    if (Math.hypot(at[0] - now.from[0], at[1] - now.from[1]) < 6 && clicking() === "add") click(...at);
  });
  canvas.addEventListener("pointercancel", () => {
    if (held?.moved) find(() => play(true));
    held = null;
    canvas.classList.remove("dragging");
  });
  // A finger leaves as soon as it is lifted, and what it has asked for should stay.
  canvas.addEventListener("pointerleave", ({ pointerType }) => { if (pointerType !== "touch") $("tip").hidden = true; });
  canvas.addEventListener("blur", () => { state.cross = null; draw(); });
  canvas.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (step) {
      const { reach } = state.run, by = reach / (event.shiftKey ? 200 : 40);
      state.cross = (state.cross ?? [0, 0]).map((v, i) => Math.min(Math.max(v + step[i] * by, -reach), reach));
      draw();
      showTip(plane.at(state.cross));
    } else if (event.key === "Enter" && state.cross) {
      const at = plane.at(state.cross);
      if (clicking() === "add") click(...at);
      else {
        const g = nearestCentre(at, Infinity);
        state.plan.centres = state.run.frames[Math.floor(state.frame)].centres.map(rounded);
        moveCentre(g, state.cross, () => play(true));
      }
    } else return;
    event.preventDefault();
    event.stopPropagation();
  });
}

/** What the point under the pointer is, and to which groups it belongs. */
function showTip([x, y]) {
  const { run } = state, tip = $("tip"), i = nearestPoint([x, y], 9), k = Math.floor(state.frame);
  tip.hidden = i < 0;
  showTip.at = [x, y];
  if (i < 0) return;
  const lines = [], name = (g) => [element("i", { style: `--of:var(--group-${(g % 8) + 1})` }), `Group ${g + 1}`];
  if (run.method === "mixture") {
    const parts = Array.from(partsOf(run, k, i), (part, g) => [g, part]).filter(([, part]) => part >= 0.001).sort((a, b) => b[1] - a[1]);
    lines.push(...parts.slice(0, 4).map(([g, part]) => element("span", {}, ...name(g), ` ${percent(part)}`)));
  } else {
    const g = run.labelsAt(k)[i];
    lines.push(element("span", {}, ...(g < 0 ? ["In no group"] : name(g))));
    if (run.counts) lines.push(element("span", {}, `${run.counts[i]} of ${run.enough} neighbours needed`));
  }
  tip.replaceChildren(`Point ${i + 1}: ${place(run.points[i])}`, ...lines);
  const [px, py] = plane.at(run.points[i]), left = px + tip.offsetWidth + 24 > plane.width;
  tip.style.translate = `${left ? px - tip.offsetWidth - 14 : px + 14}px ${Math.max(py - tip.offsetHeight / 2, 8)}px`;
}

// ---- The page

function openTab(name) {
  for (const tab of document.querySelectorAll("[role=tab]")) {
    const on = tab.id === `tab-${name}`;
    tab.setAttribute("aria-selected", on);
    tab.tabIndex = on ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !on;
  }
}

function openView(show) {
  const on = show === "space";
  document.querySelector(`[name=show][value=${on ? "space" : "plane"}]`).checked = true;
  $("plane").hidden = on;
  $("space").hidden = $("places").hidden = !on;
  $("tip").hidden = true;
  $("clicks").hidden = on || state.plan.method === "density";
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1))), { plan, choices } = state;
    const places = (list, most) => Array.isArray(list) && list.length <= most && list.every((at) => Array.isArray(at) && at.length === 2 && at.every(Number.isFinite) && inside(at));
    for (const control of [...Object.values(CONTROLS).flat(), pick("method")]) {
      const value = kept[control.name];
      const fits = control.pick ? choices[control.name].some((c) => c.name === value) : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value));
      if (fits) plan[control.name] = value;
    }
    if (places(kept.added, 200)) plan.added = kept.added;
    if (places(kept.centres, 8)) plan.centres = kept.centres;
    if (plan.start === "own" && plan.centres.length !== plan.groups) plan.start = USUAL.start;
    if (["starts", "near", "counts"].includes(kept.tab)) openTab(kept.tab);
    openView(kept.show);
  } catch {
    // An address from elsewhere, or none.
  }
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("methods").append(...state.choices.method.map(({ name, label }) => element("label", {}, element("input", { type: "radio", name: "method", value: name, onchange: () => set("method", name) }), element("span", {}, label))));
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan, tab = "progress"] = EXAMPLES[event.target.value];
    state.plan = structuredClone({ ...USUAL, ...plan });
    openTab(tab);
    showControls();
    $("example-text").textContent = text;
    play(false);
    find(() => play(true));
  });
  $("clear").addEventListener("click", () => adopt({ added: [] }));
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0); });
  $("time").addEventListener("input", (event) => { const frame = Math.round(event.target.valueAsNumber); play(false); setFrame(frame); });
  for (const radio of document.getElementsByName("show")) {
    radio.addEventListener("change", () => {
      openView(radio.value);
      const { frame, playing } = state;
      play(false);
      // Pictures of the whole plane are large, so they are asked for only when they are seen.
      find(() => { setFrame(frame); if (playing) play(true); });
    });
  }
  for (const radio of document.getElementsByName("click")) radio.addEventListener("change", () => $("plane").classList.toggle("move", radio.value === "move"));
  filmButton($("film"), filmOf, say);
  for (const button of document.querySelectorAll("[data-place]")) button.addEventListener("click", () => space?.cameras.visit(button.dataset.place));
  const tabs = [...document.querySelectorAll("[role=tab]")];
  const change = (tab) => { openTab(tab.id.slice(4)); redraw(); remember(); };
  for (const tab of tabs) {
    tab.addEventListener("click", () => change(tab));
    tab.addEventListener("keydown", (event) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!move) return;
      event.stopPropagation();
      const shown = tabs.filter((other) => !other.hidden), next = shown[(shown.indexOf(tab) + move + shown.length) % shown.length];
      change(next);
      next.focus();
    });
  }
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
    if (inSpace() && space?.cameras.press(event.key.toLowerCase(), true)) return;
    const action = { " ": () => play(!state.playing), ArrowRight: () => { play(false); setFrame(state.frame + 1); }, ArrowLeft: () => { play(false); setFrame(state.frame - 1); }, r: () => { play(false); setFrame(0); } }[event.key];
    if (!action || !state.run) return;
    event.preventDefault();
    action();
  });
  document.addEventListener("keyup", (event) => space?.cameras.press(event.key.toLowerCase(), false));
  connectPlane();
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record"]) watcher.observe($(id));
}

const TOUR = [
  ["#stage", "Points without labels", "Nobody has told the computer which points belong together. k-means puts a few centres among them. Every point joins the nearest one, and every centre moves to the middle of its points."],
  ["#player", "Watch it search", "Every step is really calculated, and nothing in between is made up. The thin trail shows where a centre has come from.", () => { play(false); setFrame(0); play(true); }],
  ["#methods", "Three ways to look", "A mixture lets a point belong to several groups and a group stretch. DBSCAN walks from neighbour to neighbour and needs no number of groups."],
  ["#view", "Change it yourself", "Choose a place on the plane to add a point there, or pull a numbered centre away to start from there. “Surface” shows the plane in space."],
  ["#example", "Begin with an example", "A bad start gets stuck and never finds out. Two moons fool one method, and another follows them easily."],
];

showPages();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
state.choices = await get("group_choices").catch((error) => { say(error.message); throw error; });
connect();
if (shared) recall();
showControls();
find(() => {
  play(true);
  offerTour("finding-groups", TOUR, !shared);
});
