// The page on which a small transformer learns a task, with everything it looks at.
import { ApiError, get, post } from "./api.js";
import { drawLines, drawMaps, layout, tone } from "./arcs.js";
import { EXAMPLES, FIRST, TASKS, USUAL } from "./attentionexamples.js";
import { drawing, element, short } from "./format.js";
import { showPages } from "./pages.js";
import { plot } from "./plot.js";
import { fill, slider } from "./slider.js";

const $ = (id) => document.getElementById(id);
const pause = (time) => new Promise((done) => setTimeout(done, time));
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const percent = (part, digits = 1) => `${(100 * part).toFixed(digits)}\u00a0%`;
const many = (count) => count.toLocaleString("en");
const NAMES = { " ": "␣" };
const MOST_TEXT = 6000;

const state = {
  plan: { ...USUAL }, sequence: FIRST.reverse, choices: null,
  job: null, run: null, loss: [], reading: null, // `run` is the plan of the training on show
  off: new Set(), // heads that are off, as "layer head"
  frame: 0, place: 0, all: true, hover: null, playing: null, heads: new Map(), space: null,
};

const controls = () => {
  const { lengths, symbols } = TASKS[state.plan.task], whole = true;
  return {
    "task-controls": [
      { name: "length", label: state.plan.task === "text" ? "Characters it looks back" : state.plan.task === "repeat" ? "Different symbols in a row" : "Symbols in a sequence", low: lengths[0], high: lengths[1], whole },
      ...(symbols ? [{ name: "symbols", label: "Kinds of symbols", low: symbols[0], high: symbols[1], whole }] : []),
    ],
    "net-controls": [
      { name: "layers", label: "Layers", low: 1, high: 4, whole }, { name: "heads", label: "Heads in every layer", low: 1, high: 4, whole },
      { name: "width", label: "Numbers per symbol", low: 4, high: 64, whole },
      { name: "network", label: "Small network after attention", flag: true }, { name: "positions", label: "Positions", flag: true },
    ],
    "training-controls": [
      { name: "rate", label: "Learning rate", low: 0.0001, high: 0.1, fine: true }, { name: "steps", label: "Steps", low: 10, high: 3000, whole },
      { name: "seed", label: "Seed", low: 0, high: 99, whole },
    ],
  };
};

// ---- Training. Every new wish gets a turn; what an older one still brings is thrown away.

let turn = 0;
function drop() {
  const { job } = state;
  if (job?.state === "running") {
    job.state = "cancelled";
    post("cancel_attention", { id: job.id }).catch(() => {});
  }
  return ++turn;
}

async function learn({ wait = 0 } = {}) {
  const mine = drop();
  play(null);
  document.body.setAttribute("aria-busy", "true");
  if (wait) await pause(wait);
  if (mine !== turn) return;
  // Without threads in the backend the answer only comes when the training is over.
  const late = setTimeout(() => { if (mine === turn) showProgress("Training …"); }, 300);
  try {
    const { text, ...rest } = state.plan;
    const job = await post("train_attention", rest.task === "text" ? { ...rest, text } : rest);
    clearTimeout(late);
    if (mine !== turn) return void post("cancel_attention", { id: job.id }).catch(() => {});
    Object.assign(state, { job, run: rest, loss: job.loss, reading: null, off: new Set(), heads: new Map(), space: null, all: true, stopped: false });
    say("");
    $("text-problem").textContent = "";
    showKeys();
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
    await watch(mine);
  } catch (error) {
    clearTimeout(late);
    failed(error, mine);
  }
}

/** `part` is missing as long as nobody knows how far the training is. */
function showProgress(text, part) {
  $("learning").hidden = false;
  $("learned").hidden = $("cancel").hidden = part === undefined;
  $("learned").value = part ?? 0;
  $("learning-text").textContent = text;
}

function failed(error, mine) {
  if (mine !== turn) return;
  $("learning").hidden = true;
  document.body.removeAttribute("aria-busy");
  if (!(error instanceof ApiError)) throw error;
  const text = state.plan.task === "text" && error.status === 400;
  $("text-problem").textContent = text ? error.message : "";
  say(text ? "" : error.message);
}

/** Follows a running training and shows what the network can do so far. */
async function watch(mine) {
  for (;;) {
    const { job } = state, running = job.state === "running";
    if (running) showProgress(`Step ${many(job.step)} of ${many(job.steps)}`, job.step / job.steps);
    else $("learning").hidden = true;
    if (job.moments.length > (state.reading?.frames.length ?? 0)) await readOut(mine);
    if (mine !== turn) return;
    if (!running && job.moments.length) break;
    await pause(running ? 60 : 200);
    const next = await get("attention_training", { id: job.id, since: state.loss.length });
    if (mine !== turn) return;
    state.loss = state.loss.concat(next.loss);
    state.job = next;
  }
  // Another page, or this one before it was loaded again, has stopped it.
  if (state.job.state === "cancelled" && !state.stopped) return learn();
  if (state.job.state === "failed") say("The training failed. The backend prints why.");
  if (state.job.state === "diverged") say("The numbers became too large. Try a smaller learning rate.");
  document.body.removeAttribute("aria-busy");
  if (calm()) setFrame(state.frame);
  else play("time");
}

/** Lets every network that is new write behind the sequence. `anew` forgets what the old ones wrote. */
async function readOut(mine, anew = false) {
  const { job } = state, known = anew ? null : state.reading, off = [...state.off].map((name) => name.split(" ").map(Number));
  const ask = (sequence) => post("read_attention", { id: job.id, sequence, off, since: known?.frames.length ?? 0 });
  state.sequence ||= job.examples[0];
  const reading = await ask(state.sequence).catch((error) => {
    // The old sequence does not fit the new settings, so take one that does.
    if (error.status !== 400 || anew) throw error;
    return ask(state.sequence = job.examples[0]);
  });
  if (mine !== turn) return;
  for (const frame of reading.frames) Object.assign(frame, { attention: numbers(frame.attention), chances: numbers(frame.chances) });
  if (known) reading.frames.unshift(...known.frames);
  const first = !state.reading;
  state.reading = reading;
  if (document.activeElement !== $("sequence")) $("sequence").value = state.sequence;
  remember();
  if (first || state.place > places() - 1) state.place = begin();
  setFrame(anew ? state.frame : reading.frames.length - 1);
}

const numbers = (text) => new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
const begin = () => state.reading.given.length - 1; // the first place that has to write
const places = () => state.reading.given.length + state.reading.frames[0].written.length - 1;
const sign = (k) => NAMES[state.job.alphabet[k]] ?? state.job.alphabet[k];
const isOn = (layer, head) => !state.off.has(`${layer} ${head}`);
const color = (head) => `var(--head-${head + 1})`;
/** The sequence at the moment shown: what was given, then what was written behind it. */
const tokens = (frame = state.reading.frames[state.frame]) => [...state.reading.given, ...frame.written];

function say(text) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", !!text);
}

/** Reads the sequence again, for example with other heads. The training stays as it is. */
async function again() {
  const mine = ++turn;
  document.body.setAttribute("aria-busy", "true");
  try {
    await readOut(mine, true);
    if (mine === turn) $("sequence-problem").textContent = "";
    if (mine === turn && state.job.state === "running") return watch(mine);
  } catch (error) {
    if (mine !== turn) return;
    if (error.status === 404) return learn();
    if (error.status !== 400) return failed(error, mine);
    $("sequence-problem").textContent = error.message;
    if (state.job.state === "running") {
      state.sequence = state.job.examples[0];
      return watch(mine);
    }
  } finally {
    $("sequence").setAttribute("aria-invalid", !!$("sequence-problem").textContent);
  }
  if (mine === turn) document.body.removeAttribute("aria-busy");
}

// ---- One moment of the training, one symbol of the answer

function setFrame(frame) {
  if (!state.reading) return;
  const { frames } = state.reading, last = frames.length - 1;
  state.frame = Math.min(Math.max(Math.round(frame), 0), last);
  const { step } = frames[state.frame];
  show($("time"), last, state.frame, `${step} steps`);
  $("now").textContent = `after ${many(step)} step${step === 1 ? "" : "s"}`;
  redraw();
}

function setPlace(place, all = false) {
  if (!state.reading) return;
  Object.assign(state, { place: Math.min(Math.max(place, 0), places() - 1), all });
  $("all").checked = all;
  redraw();
}

function show(range, max, value, text) {
  Object.assign(range, { max, value });
  range.setAttribute("aria-valuetext", text);
  fill(range);
}

function redraw() {
  const { reading, place, all } = state;
  if (!reading) return;
  const from = begin(), count = places() - from, k = place - from;
  show($("place"), count - 1, Math.max(k, 0), `Symbol ${k + 1} of ${count}`);
  $("place").disabled = count < 2;
  $("place-text").textContent = k < 0 ? "reading" : `symbol ${k + 1} of ${count}`;
  drawStage();
  drawFacts();
  drawRecord();
  $("stage").dataset.all = all;
}

const view = () => {
  const { run: plan, reading, frame, place, all, hover } = state;
  return {
    ...reading.frames[frame], layers: plan.layers, heads: plan.heads, places: places(),
    on: Array.from({ length: plan.layers }, (_, l) => Array.from({ length: plan.heads }, (_, h) => isOn(l, h))),
    place: hover ?? place, all: all && hover === null, idle: plan.task === "text" ? 0 : begin(), colours: [1, 2, 3, 4].map((h) => tone($("lines"), `--head-${h}`)),
  };
};

let maps = [];
function drawStage() {
  const lines = document.querySelector("[name=look]:checked").value === "lines", top = $("view").offsetHeight + 20, low = $("player").offsetHeight + 16;
  const { clientWidth: width, clientHeight: height } = $("lines"), now = view();
  if (!width) return;
  $("tiles").hidden = !lines;
  if (!lines) {
    maps = drawMaps($("lines"), top, low, now, tokens().map(sign));
    return;
  }
  const at = layout(width, height, now, top, low);
  drawLines($("lines"), at, now);
  placeTiles(at, now);
}

/** One button for every symbol in every layer. The last symbol is only written, never read. */
function placeTiles(at, { layers, place, all }) {
  const { reading, run: plan } = state, row = tokens(), box = $("tiles"), from = begin();
  const count = layers * row.length + (reading.right ? row.length - from - 1 : 0);
  if (box.children.length !== count || box.dataset.row !== `${row.length}`) {
    box.dataset.row = row.length;
    box.replaceChildren(...Array.from({ length: count }, (_, n) => (n < layers * row.length ? element("button", { type: "button", tabindex: n === 0 ? 0 : -1, "data-k": n % row.length }) : element("span", { class: "right" }))));
  }
  const size = `${at.tile}px`, font = `${Math.max(9, Math.min(at.tile * 0.52, 19))}px`;
  [...box.children].forEach((tile, n) => {
    const answer = n >= layers * row.length, k = answer ? from + 1 + n - layers * row.length : n % row.length, layer = answer ? layers - 1 : Math.floor(n / row.length);
    const right = reading.right?.[k - from - 1], wrong = k > from && right !== undefined && right !== row[k];
    Object.assign(tile.style, { left: `${at.x(k) - at.tile / 2}px`, top: `${at.y(layer) + (answer ? at.tile / 2 + 3 : -at.tile / 2)}px`, width: size, height: answer ? "16px" : size, fontSize: answer ? "" : font });
    if (answer) {
      tile.textContent = wrong ? sign(right) : "✓";
      tile.classList.toggle("bad", wrong);
      tile.classList.toggle("later", !all && k > place + 1);
      return;
    }
    tile.textContent = sign(row[k]);
    tile.setAttribute("aria-label", `${sign(row[k])}, place ${k + 1}${wrong ? ", wrong" : ""}`);
    for (const [name, is] of Object.entries({ told: k > from, wrong, later: !all && k > place + 1, reading: !all && k === place, next: !all && k === place + 1 })) tile.classList.toggle(name, is);
  });
  box.classList.toggle("tight", at.tile < 22);
  box.dataset.task = plan.task;
}

function drawFacts() {
  const { job, reading, frame, place, run: plan } = state, now = reading.frames[frame], { exam } = now;
  const size = job.alphabet.length, chances = [...now.chances.subarray(place * size, (place + 1) * size)];
  const next = tokens()[place + 1], right = place >= begin() ? reading.right?.[place - begin()] : undefined;
  $("next-title").textContent = `Next symbol, behind “${sign(tokens()[place])}”`;
  let order = chances.map((_, k) => k);
  // What is never written needs no bar. Of many symbols only the likeliest ones are shown.
  if (plan.task === "brackets") order = order.slice(3);
  if (order.length > 13) order = order.sort((a, b) => chances[b] - chances[a]).slice(0, 8);
  $("next").replaceChildren(...order.map((k) => element("div", { role: "listitem", class: k === next && place >= begin() ? "chosen" : null, "data-sign": sign(k) },
    element("b", {}, sign(k)), element("i", { style: `--share:${(100 * chances[k]).toFixed(3)}%` }), element("span", {}, percent(chances[k])), element("em", { title: k === right ? "the right one" : null }, k === right ? "✓" : ""))));
  const pairs = [[exam.answers, "whole answers right"], [places() - begin() > 1 || plan.task === "text" ? exam.right : null, plan.task === "text" ? "of the characters guessed right" : "symbols right, each behind right ones"]];
  $("scores").replaceChildren(...pairs.filter(([value]) => value !== null).map(([value, text]) => element("div", {}, element("strong", {}, percent(value)), element("span", {}, text))));
  $("say").textContent = verdict(exam);
  const rows = [
    [plan.task === "text" ? "Pieces of text tested" : "New sequences tested", many(job.tests)], ["Loss on them", short(exam.loss, 5)],
    ["Numbers learned", many(job.numbers)],
  ];
  $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
  showHeads();
}

function verdict(exam) {
  const { reading, place, off, run: plan, job, frame } = state, from = begin(), { step } = reading.frames[frame], end = job.moments[frame];
  if (off.size && end) {
    const [name, before, after] = plan.task === "text" ? ["characters", end.right, exam.right] : ["answers", end.answers, exam.answers];
    return `With all heads ${percent(before)} of the ${name} are right, now ${percent(after)}.`;
  }
  if (place < from && !state.all && plan.task !== "text") return "Here it is only reading. What it would write is not asked, so the bars mean nothing.";
  if (step === 0) return "It has learned nothing yet: these are the random numbers it begins with.";
  if (plan.task === "text") return "Tested on the end of the text, which it never reads in training.";
  if (exam.answers > 0.98) return "It has found the rule: these sequences were not in its training.";
  return exam.answers < 0.05 ? "It gets hardly any new sequence fully right." : "";
}

// ---- Heads: where each one looks, and what is left without it

function showKeys() {
  const { heads, layers } = state.run;
  $("head-keys").replaceChildren(...Array.from({ length: heads }, (_, h) => element("span", { style: `--run:${color(h)}` }, element("i"), `head ${h + 1}`)));
  $("heads").replaceChildren(...Array.from({ length: layers * heads }, (_, n) => {
    const layer = Math.floor(n / heads), head = n % heads;
    const box = element("input", { type: "checkbox", checked: true, onchange: () => { state.off[box.checked ? "delete" : "add"](`${layer} ${head}`); play(null); again(); } });
    return element("div", { class: "head", style: `--run:${color(head)}` }, element("label", { class: "toggle" }, box, element("i"), ` Layer ${layer + 1}, head ${head + 1}`), element("strong"), element("small"));
  }));
}

let asking = null;
async function showHeads() {
  const { frame, job, playing, run: plan } = state, known = state.heads.get(frame);
  if (known) {
    $("heads-title").textContent = "Heads: what is right without each one";
    known.forEach((row, l) => row.forEach(({ answer, before, without }, h) => {
      const [, strong, small] = $("heads").children[l * plan.heads + h].children;
      strong.textContent = percent(without.answers ?? without.right);
      const looks = plan.task === "brackets" ? "" : `${percent(answer, 0)} on the right symbol, `;
      small.textContent = `Looks ${looks}${percent(before, 0)}\u00a0one\u00a0back`;
    }));
    $("heads").dataset.frame = frame;
    return;
  }
  // While something moves, the numbers of the last stop stay; asking for each moment would take too long.
  if (playing === "time" || asking || job.state === "running") return;
  asking = frame;
  try {
    const { heads } = await post("heads_attention", { id: job.id, moment: frame });
    if (job === state.job) state.heads.set(frame, heads);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    return;
  } finally {
    asking = null;
  }
  showHeads();
}

// ---- The tabs below

function drawRecord() {
  const { job, loss, reading, frame, run: plan, off } = state, { step } = reading.frames[frame];
  const x = { title: "Training step", range: [0, job.steps] };
  const line = (name, color, key, list = job.moments) => ({ name, color, points: list.map((m) => [m.step, (m.exam ?? m)[key]]) });
  if (!$("panel-right").hidden) {
    const text = plan.task === "text", key = text ? "right" : "answers", names = text ? ["characters guessed right"] : ["whole answers right", "symbols right"];
    const lines = [line(names[0], "var(--run-1)", key), ...(text ? [] : [line(names[1], "var(--run-3)", "right")]), ...(off.size ? [line(`${names[0]}, with ${off.size} head${off.size > 1 ? "s" : ""} off`, "var(--run-2)", key, reading.frames)] : [])];
    $("right-keys").replaceChildren(...lines.map((l) => element("span", { style: `--run:${l.color}` }, element("i"), l.name)));
    plot($("right"), { x, y: { title: "Share right, on sequences it has never seen", range: [0, 1] }, lines, cursor: step, tooltip: true });
  }
  if (!$("panel-loss").hidden) {
    plot($("loss"), { x, y: { title: "Loss", log: true }, lines: [{ name: "this step", color: "var(--soft)", points: loss.map((value, k) => [k + 1, value]), faded: true }, line("never seen", "var(--run-2)", "loss", reading.frames)], cursor: step, tooltip: true });
  }
  if (!$("panel-weights").hidden) drawWeights();
  if (!$("panel-space").hidden) drawSpace();
}

function drawWeights() {
  const { run: plan, reading, frame, place } = state, { attention } = reading.frames[frame], row = tokens(), count = places();
  $("weights-title").textContent = `“${sign(row[place])}” at place ${place + 1} looks at:`;
  const head = element("tr", {}, element("th", { scope: "col" }, "Percent"), ...row.slice(0, place + 1).map((k) => element("th", { scope: "col" }, sign(k))));
  const body = Array.from({ length: plan.layers * plan.heads }, (_, n) => {
    const layer = Math.floor(n / plan.heads), h = n % plan.heads, weights = [...attention.subarray((n * count + place) * count, (n * count + place) * count + place + 1)];
    return element("tr", { style: `--run:${color(h)}` }, element("th", { scope: "row" }, `Layer ${layer + 1}, head ${h + 1}`),
      ...weights.map((w) => element("td", { class: w >= 0.5 ? "strong" : null, style: `--share:${(38 * w).toFixed(1)}%` }, (100 * w).toFixed(2))));
  });
  $("weights").replaceChildren(head, ...body);
}

async function drawSpace() {
  const { job, frame, run: plan } = state, count = job.moments.length;
  if (state.space?.count !== count) {
    if (state.space?.asked === count) return;
    state.space = { ...state.space, asked: count };
    const found = await post("symbols_attention", { id: job.id }).catch(() => null);
    if (job.id !== state.job.id || !found) return;
    state.space = { ...found, count: found.symbols.points.length };
    if (found.symbols.points.length !== state.job.moments.length) return;
    return drawSpace();
  }
  const { symbols, places: spots } = state.space;
  $("places-figure").hidden = !spots;
  $("symbols-title").textContent = `Symbols: this plane shows ${percent(symbols.explained[frame])} of their spread`;
  points($("symbols"), symbols.points, frame, (k) => sign(k), plan.task === "sort");
  if (!spots) return;
  $("places-title").textContent = `Places: ${percent(spots.explained[frame])}`;
  points($("places-map"), spots.points, frame, (k) => k + 1, true);
}

/** Both directions have the same scale, and it stays the same during the whole training. */
function points(svg, all, frame, name, joined) {
  const width = svg.clientWidth, height = svg.clientHeight, spread = (axis) => Math.max(...all.flat().map((p) => Math.abs(p[axis]))) || 1;
  if (!width || !all[frame]) return;
  const scale = Math.min((width / 2 - 22) / spread(0), (height / 2 - 14) / spread(1));
  const spots = all[frame].map(([a, b]) => [width / 2 + a * scale, height / 2 - b * scale]);
  // The arrow is no digit, so the line through the digits leaves it out.
  const way = state.run.task === "sort" && svg.id === "symbols" ? spots.slice(0, -1) : spots;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren(...(joined ? [drawing("path", { class: "way", d: `M${way.map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L")}` })] : []),
    ...spots.map(([cx, cy]) => drawing("circle", { cx, cy, r: 4 })), ...spots.map(([x, y], k) => drawing("text", { x: x + 7, y: y - 4 }, name(k))));
}

// ---- Playback: through the training, or through the answer

let moving;
function play(what) {
  clearTimeout(moving);
  state.playing = what;
  $("play").setAttribute("aria-label", what === "time" ? "Pause" : "Play");
  $("play-icon").setAttribute("d", what === "time" ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  $("write").setAttribute("aria-pressed", what === "write");
  if (!what || !state.reading) return;
  const time = what === "time", last = () => (time ? state.reading.frames.length - 1 : places() - 1);
  const value = () => (time ? state.frame : state.place), set = time ? setFrame : setPlace;
  if (value() >= last() || (!time && (state.all || state.place < begin()))) set(time ? 0 : begin());
  const tick = () => {
    if (state.playing !== what || !state.reading) return;
    if (value() >= last()) return stop();
    set(value() + 1);
    moving = setTimeout(tick, time ? 110 : places() > 24 ? 260 : 520);
  };
  moving = setTimeout(tick, time ? 260 : 700);
}

function stop() {
  play(null);
  redraw();
}

function goTo(set, value) {
  play(null);
  set(value);
}

// ---- Settings

function remember() {
  const { text, ...rest } = state.plan;
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify({ ...rest, ...(rest.task === "text" ? { text } : {}), sequence: state.sequence }))}`);
}

function changed(wait = 0) {
  $("example").value = "";
  $("example-text").textContent = "";
  learn({ wait });
}

function chooseTask(task) {
  Object.assign(state.plan, { task, ...TASKS[task].plan });
  state.sequence = FIRST[task] ?? "";
}

function showControls() {
  const { plan, choices } = state, { label, hint } = choices.task.find((task) => task.name === plan.task);
  for (const [id, list] of Object.entries(controls())) {
    $(id).replaceChildren(...list.map((control) => {
      const { name } = control, set = (value, live) => { plan[name] = value; fit(name); changed(live ? 350 : 0); };
      if (control.flag) return element("label", { class: "toggle flag" }, control.label, element("input", { type: "checkbox", checked: plan[name], onchange: (event) => set(event.target.checked) }), element("i"));
      return slider(control, plan[name], set);
    }));
  }
  $("task-controls").prepend(element("select", { "aria-label": "Task", onchange: (event) => { chooseTask(event.target.value); showControls(); changed(); } },
    ...choices.task.map((task) => element("option", { value: task.name, selected: task.name === plan.task }, task.label))));
  $("task-hint").textContent = hint;
  $("text-field").hidden = plan.task !== "text";
  $("text").value = plan.text;
  $("sequence-title").textContent = plan.task === "text" ? "Your beginning" : "Your sequence";
  $("sequence").value = state.sequence;
  $("sequence-problem").textContent = "";
  $("sequence").setAttribute("aria-invalid", false);
  $("another").setAttribute("aria-label", `Another one: ${label}`);
}

/** Different symbols in a row need at least as many kinds of symbols. */
function fit(name) {
  const { plan } = state;
  if (["length", "symbols"].includes(name) && plan.task !== "text") state.sequence = "";
  if (plan.task !== "repeat" || plan.symbols >= plan.length) return;
  const other = name === "length" ? "symbols" : "length";
  plan[other] = plan[name];
  const row = document.querySelector(`#task-controls [data-name=${other}]`), [exact, drag] = row.querySelectorAll("input");
  const { low, high } = controls()["task-controls"].find((control) => control.name === other);
  exact.value = plan[other];
  drag.value = (plan[other] - low) / (high - low);
  fill(drag);
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    if (Object.hasOwn(TASKS, kept.task)) chooseTask(kept.task);
    for (const { name, low, high, whole, flag } of Object.values(controls()).flat()) {
      const value = kept[name];
      if (flag ? typeof value === "boolean" : Number.isFinite(value) && value >= low && value <= high && (!whole || Number.isInteger(value))) state.plan[name] = value;
    }
    if (typeof kept.text === "string" && kept.text.length <= MOST_TEXT) state.plan.text = kept.text;
    if (typeof kept.sequence === "string") state.sequence = kept.sequence.slice(0, 64);
  } catch {
    // An address from elsewhere, or none.
  }
}

// ---- The pointer on the picture

function hovered(event) {
  if ($("tiles").hidden === false) return null;
  const box = $("lines").getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
  const map = maps.find((m) => x >= m.x && x < m.x + m.side && y >= m.y && y < m.y + m.side);
  return map && { ...map, to: Math.floor((x - map.x) / map.cell), from: Math.floor((y - map.y) / map.cell), left: x, top: y };
}

function point(event) {
  const spot = state.reading && hovered(event);
  $("hover").hidden = !spot;
  if (!spot) return;
  const { run: plan, reading, frame } = state, count = places(), row = tokens(), n = spot.layer * plan.heads + spot.head;
  const weight = reading.frames[frame].attention[(n * count + spot.from) * count + spot.to];
  $("hover").textContent = spot.to > spot.from ? "It cannot look ahead" : `“${sign(row[spot.from])}” at ${spot.from + 1} looks at “${sign(row[spot.to])}” at ${spot.to + 1}: ${percent(weight, 2)}`;
  const wide = $("hover").offsetWidth;
  Object.assign($("hover").style, { left: `${Math.min(Math.max(spot.left - wide / 2, 8), $("stage").clientWidth - wide - 8)}px`, top: `${Math.max(spot.top - 46, 8)}px` });
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan] = EXAMPLES[event.target.value];
    state.plan = { ...USUAL };
    chooseTask(plan.task);
    Object.assign(state.plan, plan);
    showControls();
    learn();
    $("example-text").textContent = text;
  });
  const retype = () => { state.sequence = $("sequence").value; play(null); if (state.job) again(); };
  let typing;
  $("sequence").addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(retype, 350); });
  $("sequence").addEventListener("keydown", (event) => { if (event.key === "Enter") { clearTimeout(typing); retype(); } });
  $("another").addEventListener("click", () => {
    if (!state.job) return;
    const { examples } = state.job;
    $("sequence").value = examples[(examples.indexOf(state.sequence) + 1) % examples.length];
    retype();
  });
  $("text").addEventListener("change", () => { state.plan.text = $("text").value; changed(); });
  $("cancel").addEventListener("click", () => { state.stopped = true; post("cancel_attention", { id: state.job.id }).catch(() => {}); });
  $("play").addEventListener("click", () => play(state.playing === "time" ? null : "time"));
  $("write").addEventListener("click", () => play(state.playing === "write" ? null : "write"));
  $("reset").addEventListener("click", () => goTo(setFrame, 0));
  $("time").addEventListener("input", (event) => goTo(setFrame, event.target.valueAsNumber));
  $("place").addEventListener("input", (event) => goTo(setPlace, begin() + event.target.valueAsNumber));
  $("all").addEventListener("change", () => { play(null); setPlace(state.place, $("all").checked); });
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", redraw);
  $("time").addEventListener("change", redraw);

  const tiles = $("tiles"), placeOf = (event) => event.target.closest("button")?.dataset.k;
  tiles.addEventListener("click", (event) => { const k = placeOf(event); if (k !== undefined) goTo(setPlace, Number(k)); });
  const look = (k) => { state.hover = k === undefined ? null : Math.min(Number(k), places() - 1); if (state.reading) drawStage(); };
  tiles.addEventListener("pointerover", (event) => { if (event.pointerType === "mouse") look(placeOf(event)); });
  tiles.addEventListener("pointerout", (event) => { if (event.pointerType === "mouse") look(); });
  tiles.addEventListener("keydown", (event) => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key], all = [...tiles.querySelectorAll("button")];
    const next = move && all[all.indexOf(event.target) + move];
    if (!next) return;
    event.stopPropagation();
    event.preventDefault();
    next.focus();
    next.click();
  });
  $("lines").addEventListener("pointermove", point);
  $("lines").addEventListener("pointerleave", () => { $("hover").hidden = true; });
  $("lines").addEventListener("click", (event) => { const spot = state.reading && hovered(event); if (spot) goTo(setPlace, spot.from); });

  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => {
      for (const other of tabs) {
        other.setAttribute("aria-selected", other === tab);
        other.tabIndex = other === tab ? 0 : -1;
        $(other.getAttribute("aria-controls")).hidden = other !== tab;
      }
      if (state.reading) drawRecord();
    });
    tab.addEventListener("keydown", (event) => {
      const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!move) return;
      event.stopPropagation();
      const next = tabs[(i + move + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button, textarea") || event.metaKey || event.ctrlKey || event.altKey) return;
    const action = {
      " ": () => play(state.playing === "time" ? null : "time"), w: () => play(state.playing === "write" ? null : "write"), r: () => goTo(setFrame, 0),
      ArrowRight: () => goTo(setPlace, state.all ? begin() : state.place + 1), ArrowLeft: () => goTo(setPlace, state.place - 1),
      ArrowUp: () => goTo(setFrame, state.frame + 1), ArrowDown: () => goTo(setFrame, state.frame - 1), Escape: () => goTo((place) => setPlace(place, true), state.place),
    }[event.key];
    if (!action || !state.reading) return;
    event.preventDefault();
    action();
  });
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record"]) watcher.observe($(id));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
}

showPages();
state.choices = await get("attention_choices").catch((error) => { say(error.message); throw error; });
if (location.hash.length > 1) recall();
showControls();
connect();
learn();
