// The page on which a whole network is trained, with all its numbers.
import { ApiError, get, post } from "../core/api.js";
import { Fold } from "./fold.js";
import { FEATURES, MOST, PLANE, addFeature, bytesOf } from "./features.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { drawAnswer, drawNet, layoutOf, picture, unpack } from "../core/neurons.js";
import { $, say, showScores, showAbout, connectTabs, connectKeys, clock, calm } from "../core/page.js";
import { plot } from "../core/plot.js";
import { showPages } from "../core/pages.js";
import { Scene } from "../surface/scene.js";
import { Board, chooseColumns } from "./own.js";
import { BEND, Signals, addActivation } from "./signals.js";
import { fill, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { PARTS, Split, meaning, open, percent } from "./split.js";
import { drawWall, frameAt, networkAt } from "./wall.js";

const pick = (name, label) => ({ name, label, pick: true });
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const CONTROLS = {
  "data-controls": [
    pick("shape", "Shape"), amount("rows", "Points", 10, 1000, { whole: true }), amount("noise", "Noise", 0, 1, { fine: true }),
    amount("wrong", "Wrong labels", 0, 0.5), amount("data_seed", "Seed of the data", 0, 99, { whole: true }),
  ],
  "split-controls": [
    amount("validation", "Validation, in %", 5, 40, { whole: true }), amount("test", "Test, in %", 5, 40, { whole: true }), amount("split_seed", "Seed of the split", 0, 95, { whole: true }),
  ],
  "network-controls": [
    pick("activation", "Activation"), pick("beginning", "First weights"), amount("seed", "Seed of the training", 0, 99, { whole: true }),
  ],
  "training-controls": [
    pick("optimizer", "Algorithm"), pick("schedule", "Rate over time"), amount("rate", "Learning rate", 0.0001, 10, { fine: true }), amount("batch", "Points per step", 1, 1000, { whole: true }),
    amount("penalty", "Penalty λ (L2)", 0, 0.1, { fine: true }), amount("epochs", "Epochs", 2, 1000, { whole: true }),
  ],
};
const USUAL = {
  shape: "moons", rows: 200, noise: 0.15, wrong: 0, data_seed: 0, features: PLANE, layers: [6, 6], activation: "tanh", beginning: "xavier", seed: 0,
  optimizer: "adam", schedule: "constant", rate: 0.01, batch: 32, penalty: 0, epochs: 200,
  validation: 20, test: 20, split_seed: 0,
};
const EXAMPLES = [
  ["Two spirals", "The hard one: a straight line is of no use here. The first layer finds edges, the next ones bend them into arms. With a rate of 0.01 this very start gets stuck at 63 %; another seed does not.", { shape: "spirals", rows: 400, noise: 0.03, layers: [16, 16, 16], rate: 0.005, epochs: 400 }],
  ["Learning by heart", "Fifty points, some with the wrong label, and far too many neurons. The loss on its own points goes on falling while the loss on new points climbs: the network learns the mistakes.", { rows: 50, noise: 0.2, wrong: 0.15, layers: [32, 32], rate: 0.02, epochs: 600 }],
  ["Slope that vanishes", "Six layers with sigmoid. Open “Slope of every layer”: the first layer gets a slope thousands of times smaller than the last one, so it hardly learns. Try ReLU with He weights.", { activation: "sigmoid", layers: [8, 8, 8, 8, 8, 8], optimizer: "sgd", rate: 0.5, epochs: 200 }],
  ["One neuron is too few", "Four corners need two lines, and one neuron can only draw one. Add neurons to the layer and watch the corners come apart.", { shape: "squares", noise: 0.05, layers: [1], rate: 0.05, epochs: 200 }],
  ["The right features", "A ring around a core, and a single neuron. With x₁ and x₂ it can only draw a straight line. Given their squares, it knows how far a point is from the middle, and one line is enough. Press x₁² to take it away.", { shape: "circles", features: ["x1_squared", "x2_squared"], layers: [1], rate: 0.05 }],
  ["A matter of luck", "Four corners and only three neurons. The same training begins 16 times with other numbers, and only a few of the networks find the rule. The others are stuck. Often two of their neurons look at the same corner, or one is 0 for every point and can learn no more. Choose a network to look into it.", { shape: "squares", noise: 0.05, layers: [3], activation: "relu", rate: 0.05, epochs: 200 }, "many"],
  ["What a score is worth", "Sixty points, and twelve of them are the test. All sixteen networks are about equally good: 82 to 89 % on new points. But their tests say anything from 58 to 100 %. Take 1,000 points, and the scores move together.", { rows: 60, noise: 0.3, rate: 0.02 }, "split"],
  ["Chosen by its score", "Sixteen networks learn, and validation chooses the best. That is a good choice, but its 95 % are too good to be true, since they were the reason to choose it. Only the test, which chose nothing, comes close to what new points say.", { shape: "spirals", noise: 0.1, layers: [12, 12], rate: 0.02, seed: 14, validation: 10, split_seed: 1 }, "split", "start"],
  ["Which one learns fastest?", "Two moons and every algorithm there is here, each at the learning rate that suits it. All begin with the same numbers and read the points in the same order. Press play and see who finds the bend first. Choose a picture to look into that network.", { epochs: 60 }, "algorithms"],
  ["A bend of your own", "This activation is not in the list. It was typed in as z * sigmoid(z), and the network learns with its exact slope. Write another one below “Network”: sin(z) + z / 2, or exp(-z^2).", { shape: "circles", activation: "z * sigmoid(z)", rate: 0.02 }],
  ["Steps that are too long", "Plain gradient descent with a large rate. The ball jumps from wall to wall instead of walking down.", { optimizer: "sgd", rate: 8, batch: 200, layers: [6, 6], epochs: 150 }],
];

const state = { plan: structuredClone(USUAL), view: "net", vary: "split", many: undefined, algorithms: undefined, split: undefined, choices: null, run: null, frame: 0, playing: false };
const scene = new Scene($("surface"), $("labels"), { names: ["main direction", "second direction", "loss"] });
const signals = new Signals($("signals"), () => {
  const { run, frame } = state;
  if (!run || state.view !== "net" || $("net").clientWidth < 200 || $("net").clientHeight < 220) return null;
  return { run, frame: run.frames[Math.floor(frame)], layout: layoutOf($("net"), run.sizes) };
});

/** The neurons and the sheet have no labels, but a video wants to know where they would be. */
const bare = $("stage").appendChild(element("div"));
const fold = new Fold($("folds"), showStage, bare);

const parts = new Split($("parts"), choose);

/** The buttons of the layers, and what the sheet shows at one of them. */
function showStage(stage, wider) {
  const { sizes, folds } = state.run, last = folds.length;
  const button = (text, more) => element("button", { type: "button", ...more }, text);
  $("stages").replaceChildren(
    button("Fold", { title: "From the data through all layers", onclick: () => fold.replay() }),
    ...sizes.slice(0, -1).map((_, l) => button(l ? (last > 3 ? `${l}` : `Layer ${l}`) : "Data", { "aria-pressed": String(l === stage), "aria-label": l ? `Layer ${l}` : "Data", onclick: () => fold.to(l) })),
  );
  const { shown } = folds[stage - 1] ?? {}, count = sizes[stage];
  const seen = count > 3 ? `${count} neurons are ${count} directions. The three shown hold ${(100 * shown).toFixed(0)} %.` : `${count === 1 ? "Its one neuron is" : `Its ${count} neurons are`} all there is to see.`;
  $("fold-note").replaceChildren(
    element("strong", {}, stage ? `The data as layer ${stage} sees it` : "The plane of the data"),
    stage ? seen + (stage === last ? ` One flat cut is left: orange above, blue below.${wider ? " Drawn wider than it is." : ""}` : "") : "Every layer bends and stretches it, until one flat cut parts the two colours.",
  );
}

// ---- Training

let working = false, again = false;
async function train(then) {
  again = true;
  if (then) train.then = then;
  if (working) return;
  await busy(async () => {
    while (again) {
      again = false;
      // The split says nothing about the network of the other views.
      const [plan] = SIXTEEN.many.ask(state.plan), key = JSON.stringify(plan);
      const run = state.run?.key === key ? state.run : await post("train_network", plan);
      if (again && JSON.stringify(SIXTEEN.many.ask(state.plan)[0]) !== key) continue;
      if (run !== state.run) show(run, key);
      remember();
      await loadSixteen();
    }
  });
  if (again) return train();
  const { then: next } = train;
  train.then = null;
  if (state.run) next?.();
}

/** Only one calculation runs at a time. */
async function busy(work) {
  working = true;
  document.body.setAttribute("aria-busy", "true");
  try {
    await work();
    say("");
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    working = false;
    document.body.removeAttribute("aria-busy");
  }
}

/** The views that show many trainings. They are asked for once, however many of them are looked at. */
const SIXTEEN = {
  many: {
    path: "train_many",
    ask: ({ validation, test, split_seed, ...plan }) => [plan, "seed"],
    open: (many) => ({ ...many, pictures: many.pictures.map(unpack) }),
  },
  algorithms: {
    path: "train_algorithms",
    // Every algorithm takes the rate that suits it, so the one of the page does not matter.
    ask: ({ validation, test, split_seed, optimizer, rate, ...plan }) => [plan],
    open: (many) => ({ ...many, pictures: many.pictures.map(unpack), labels: many.algorithms.map((name) => optimizerOf(name).label) }),
  },
  split: { path: "train_splits", ask: (plan) => [{ ...plan, vary: state.vary }, SEED[state.vary]], open },
};
const optimizerOf = (name) => state.choices.optimizer.find((o) => o.name === name);

/** Which seed tells the sixteen apart. */
const SEED = { split: "split_seed", start: "seed" };

async function loadSixteen() {
  const { view } = state, kind = SIXTEEN[view];
  if (!kind) return;
  const [plan, seed] = kind.ask(state.plan), key = JSON.stringify(seed ? { ...plan, [seed]: Math.floor(plan[seed] / 16) } : plan);
  if (state[view]?.key === key) return redraw();
  state[view] = null;
  redraw();
  try {
    state[view] = { ...kind.open(await post(kind.path, plan)), key };
  } catch (error) {
    state[view] = undefined;
    throw error;
  } finally {
    redraw();
  }
}

/** Another one of the sixteen networks of the split. */
function choose(seed) {
  if (working || !state.split || state.plan[SEED[state.vary]] === seed) return;
  state.plan[SEED[state.vary]] = seed;
  const { playing, frame } = state;
  showControls();
  play(false);
  train(() => { setFrame(Math.min(frame, state.run.frames.length - 1)); if (playing) play(true); });
}

function remember() {
  // Many points make an address too long, and those of a table are private.
  if (state.plan.points && (state.table || state.plan.points.y.length > 300)) return history.replaceState(null, "", location.pathname);
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(state.plan))}`);
}

function show(run, key) {
  for (const frame of run.frames) Object.assign(frame, { output: unpack(frame.output), neurons: unpack(frame.neurons) });
  state.run = Object.assign(run, { key, sizes: [state.plan.features.length, ...state.plan.layers, 1], features: state.plan.features, activation: state.plan.activation });
  const { surface, frames } = run;
  $("time").max = frames.length - 1;
  const lowest = Math.min(...[...surface.path_cost, ...surface.cost.flat()].filter((cost) => cost !== null));
  scene.setSurface(surface, { places: [], cost: lowest }, null, true);
  const none = surface.path0.map(() => 0);
  scene.setRuns([{ color: "--run-1", w0: surface.path0, w1: surface.path1, cost: surface.path_cost, slope0: none, slope1: none }]);
  $("slope-keys").replaceChildren(...run.history.slopes.map((_, k) => element("span", { style: `--run:${layerColor(k)}` }, element("i"), layerName(k))));
  setFrame(frames.length - 1);
}

const layerName = (k) => (k === state.run.history.slopes.length - 1 ? "output" : `layer ${k + 1}`);
/** The layers have an order, so their colours go in one line from blue to ink. */
const layerColor = (k) => `color-mix(in oklab, var(--ink) ${(80 * k) / Math.max(state.run.history.slopes.length - 1, 1)}%, var(--run-1))`;

// ---- One moment of the training

function setFrame(frame) {
  const { run } = state;
  if (!run) return;
  state.frame = Math.min(Math.max(frame, 0), run.frames.length - 1);
  const k = Math.floor(state.frame), { epoch } = run.frames[k], last = run.frames.at(-1).epoch, { history: past } = run;
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.frame : k;
  $("time").setAttribute("aria-valuetext", `Epoch ${epoch}`);
  fill($("time"));
  $("now").textContent = `Epoch ${epoch} of ${last}`;
  if (state.shown?.run === run && state.shown.k === k) return;
  state.shown = { run, k };
  if (state.view === "split") return showSplit(epoch);
  drawAnswer($("answer"), run.frames[k].output, run.points, run.reach);
  if (state.view === "net") drawNet($("net"), run, k);
  else if (state.view === "many") drawWall($("wall"), state.many, state.many && frameAt(state.many, epoch), state.plan.seed % 16);
  else if (state.view === "algorithms") drawWall($("wall"), state.algorithms, state.algorithms && frameAt(state.algorithms, epoch), state.algorithms?.algorithms.indexOf(state.plan.optimizer), "Every algorithm trains the same network …");
  else if (state.view === "fold") fold.set(run, run.frames[k]);
  else scene.setTime(k);
  showShares([["seen", "its own points"], ["unseen", "new points"]].map(([name, text]) => [past[`right_${name}`][epoch], `right on ${text}`]));
  const slopes = past.slopes.map((list) => list[epoch]);
  const rows = [
    ["Loss, own points", short(past.loss_seen[epoch], 6)], ["Loss, new points", short(past.loss_unseen[epoch], 6)],
    ["Lowest on new points", `epoch ${past.best_epoch}`], ["Slope, first layer", short(slopes[0], 3)], ["Slope, output", short(slopes.at(-1), 3)],
    ["Numbers learned", String(run.numbers)], ["Way shown by the surface", percent(run.surface.explained)],
  ];
  showAbout(rows);
  $("say").textContent = verdict(past, epoch, run.stopped === "diverged" && epoch === last);
  drawCharts(epoch);
}

/** What stands for the world: new points of the same rule, or own ones that no network learns from. */
const newOnes = () => (state.plan.points ? `${state.split.sizes.world} points kept aside` : "2,000 new points");
const showShares = (scores) => showScores(scores.map(([share, text]) => [percent(share), text]));

/** The view of the three parts. All numbers next to it are those of the network it shows. */
function showSplit(epoch) {
  const { split } = state, seed = state.plan[SEED[state.vary]], k = split ? frameAt(split, epoch) : 0;
  parts.set(split, seed, k);
  if (!split) return;
  const { i } = parts, { right, loss, sizes, best } = split, cells = split.side ** 2, at = best[i];
  drawAnswer($("answer"), split.pictures[k].subarray(i * cells, (i + 1) * cells), split.points, state.run.reach);
  showShares(PARTS.map(({ name, label }) => [right[name][k][i], name === "world" ? `right on ${newOnes()}` : `${label}, ${sizes[name]} points`]));
  showAbout([
    ...PARTS.map(({ name, label }) => [`Loss, ${label.toLowerCase()}`, short(loss[name][k][i], 6)]),
    ["Validation stops at", `epoch ${split.epochs[at]}`], ["Test score there", percent(right.test[at][i])], ["New points there", percent(right.world[at][i])],
  ]);
  $("say").textContent = split.ended[i] ? "The numbers became too large here. Try a smaller learning rate." : meaning(split, i, k);
  const x = { title: "Epoch", range: [0, split.epochs.at(-1)] };
  const lines = (of) => PARTS.map(({ name, label, color }) => ({ name: label.toLowerCase(), color: `var(${color})`, points: of[name].map((row, n) => [split.epochs[n], row[i]]), faded: name === "world" ? 0.45 : undefined }));
  const more = { cursor: epoch, tooltip: true };
  keys(PARTS.map(({ name, label, color }) => [color, name === "world" ? newOnes() : label]));
  if (!$("panel-loss").hidden) plot($("loss"), { x, y: { title: "Loss", log: true }, lines: lines(loss), references: [{ axis: "x", at: split.epochs[at], name: "validation stops here: epoch" }], ...more });
  if (!$("panel-right").hidden) plot($("right"), { x, y: { title: "Share of right answers" }, lines: lines(right), references: [{ axis: "x", at: split.epochs[at], name: "validation stops here: epoch" }], ...more });
  drawSlopes(epoch);
}

/** The names of the lines in the charts of loss and right answers. */
function keys(names) {
  for (const list of document.querySelectorAll("[data-of=scores]")) list.replaceChildren(...names.map(([color, text]) => element("span", { style: `--run:var(${color})` }, element("i"), text)));
}

function verdict(past, epoch, diverged) {
  if (diverged) return "The numbers became too large here. Try a smaller learning rate.";
  const { best_epoch: best, loss_unseen: fresh, loss_seen: own } = past;
  if (past.right_unseen[epoch] > 0.95) return "It has found the rule behind the points.";
  if (epoch > best && fresh[epoch] > 1.2 * fresh[best] && own[epoch] < own[best]) return `Learning by heart since epoch ${best}: its own points get better, new ones worse.`;
  if (past.right_seen[epoch] < 0.6) return "Hardly better than guessing.";
  return "";
}

const line = (name, color, list) => ({ name, color, points: list.map((value, k) => [k, value]) });

function drawSlopes(epoch) {
  const { history: past, frames } = state.run;
  if (!$("panel-slopes").hidden) plot($("slopes"), { x: { title: "Epoch", range: [0, frames.at(-1).epoch] }, y: { title: "Length of the slope", log: true }, lines: past.slopes.map((list, k) => line(layerName(k), layerColor(k), list)), cursor: epoch, tooltip: true });
}

function drawCharts(epoch) {
  const { history: past, frames } = state.run, x = { title: "Epoch", range: [0, frames.at(-1).epoch] };
  const pair = (name) => [line("own points", "var(--run-1)", past[`${name}_seen`]), line("new points", "var(--run-2)", past[`${name}_unseen`])];
  keys([["--run-1", "points it learns from"], ["--run-2", state.plan.points ? `${state.run.new} points kept aside` : "1,000 new points"]]);
  if (!$("panel-loss").hidden) plot($("loss"), { x, y: { title: "Loss", log: true }, lines: pair("loss"), references: [{ axis: "x", at: past.best_epoch, name: "lowest on new points: epoch" }], cursor: epoch, tooltip: true });
  if (!$("panel-right").hidden) plot($("right"), { x, y: { title: "Share of right answers" }, lines: pair("right"), cursor: epoch, tooltip: true });
  drawSlopes(epoch);
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

const moving = clock((passed) => {
  setFrame(state.frame + passed / 80);
  if (state.frame >= state.run.frames.length - 1) play(false);
  return state.playing;
});
function play(on) {
  state.playing = on;
  if (!on || !state.run) {
    moving(false);
    return setFrame(Math.floor(state.frame));
  }
  if (state.frame >= state.run.frames.length - 1) setFrame(0);
  moving(true);
}

// The neurons and the lights lie on two canvases, and the wall on one. They draw themselves.
const wall = { canvas: $("wall"), labels: bare, draw() { this.ondrawn?.(); } };
parts.labels = bare;
const plain = { canvas: $("net"), layers: [$("net"), $("signals")], labels: bare, draw() { this.ondrawn?.(); } };

/** For a video: the sheet is folded once, and the other views show the training. */
function filmOf() {
  const { run, view } = state;
  if (!run) return null;
  play(false);
  const changed = () => state.view !== view || state.run !== run;
  if (view === "fold") {
    const { epoch } = run.frames[Math.floor(state.frame)];
    fold.rewind();
    const words = () => [{ color: "--run-2", text: `Epoch ${epoch}, ${fold.at < 0.5 ? "the data" : `layer ${Math.round(fold.at)}`}` }];
    return { scene: fold, words, play: () => fold.replay(), over: () => fold.at >= run.folds.length, gone: changed };
  }
  setFrame(0);
  const words = () => {
    if (view === "split" && state.split) return [{ color: "--ink", text: `Epoch ${state.split.epochs[parts.k]}` }];
    const { epoch } = run.frames[Math.floor(state.frame)], share = (list) => `${(100 * list[epoch]).toFixed(0)} % right`;
    return [{ color: "--run-1", text: `Epoch ${epoch}, own points: ${share(run.history.right_seen)}` }, { color: "--run-2", text: `New points: ${share(run.history.right_unseen)}` }];
  };
  return { scene: { net: plain, many: wall, algorithms: wall, split: parts, space: scene }[view], words, play: () => play(true), over: () => !state.playing, gone: changed };
}

// ---- Settings

function changed() {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  train();
}

function showControls() {
  const { plan, choices } = state;
  for (const [id, controls] of Object.entries(CONTROLS)) {
    // An algorithm that needs all points at every step leaves nothing to choose there.
    const used = controls.filter(({ name }) => (name === "batch" ? !optimizerOf(plan.optimizer).whole : !plan.points || !["rows", "noise", "wrong"].includes(name)));
    $(id).replaceChildren(...used.map((given) => {
      const control = plan.points && given.name === "data_seed" ? { ...given, label: "Seed of those kept aside" } : given;
      const { name, label } = control, set = (value) => { if (name === "optimizer") return setOptimizer(value); if (name === "shape") return setShape(value); plan[name] = value; changed(); };
      if (!control.pick) return slider(control, plan[name], set);
      return element("label", { class: "row" }, label, element("select", { "aria-label": label, onchange: (event) => set(event.target.value) },
        ...choices[name].map((c) => element("option", { value: c.name, selected: c.name === plan[name] }, c.label))));
    }));
  }
  $("own-points").hidden = !plan.points;
  if (plan.points) board.show(plan.points);
  showFeatures();
  showLayers();
}

/** Own points begin with those that are there, to go on from. */
function setShape(shape) {
  const { plan, run } = state;
  plan.shape = shape;
  if (shape === "own") plan.points = state.mine ?? { x: run.points.x.map((point) => point.map((v) => Number(Math.min(Math.max(v, -1.8), 1.8).toFixed(2)))), y: run.points.y };
  else delete plan.points;
  showControls();
  changed();
}

const board = new Board($("board"), $("board-count"), () => document.querySelector("[name=brush]:checked").value, (points) => {
  state.table = null;
  $("points-columns").hidden = true;
  setPoints(points);
});

function setPoints(points) {
  state.plan.points = state.mine = points;
  board.show(points);
  changed();
}

async function readTable(content, name, chosen = {}) {
  try {
    const { points, rows, ...table } = await post("read_points", { content, ...chosen });
    state.table = { content, name };
    $("points-note").textContent = `${name}: ${points.y.length === rows ? rows : `${points.y.length} of ${rows}`} rows. Blue is ${table.names[0]}, orange is ${table.names[1]}. Each column is scaled to fill the picture.`;
    chooseColumns($("points-columns"), table, (next) => readTable(content, name, next));
    setPoints(points);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  }
}

/** An activation somebody typed in becomes one more choice. */
async function learnActivation(formula) {
  if (BEND[formula]) return;
  const read = await post("read_activation", { formula });
  addActivation(formula, read);
  state.choices.activation.push({ name: formula, label: read.label });
}

async function ownActivation() {
  const field = $("own-activation"), formula = field.value.trim();
  if (!formula) return field.focus();
  try {
    await learnActivation(formula);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    $("activation-problem").textContent = error.message;
    return field.setAttribute("aria-invalid", "true");
  }
  $("activation-problem").textContent = "";
  field.removeAttribute("aria-invalid");
  state.plan.activation = formula;
  showControls();
  changed();
}

/** Every algorithm begins with the learning rate that suits it: 0.3 is usual for one and far too much for another. */
function setOptimizer(name) {
  Object.assign(state.plan, { optimizer: name, rate: optimizerOf(name).rate });
  showControls();
  changed();
}

const KNOWN = new Set(Object.keys(FEATURES));

/** Each one is a button with its picture, as in the network. One of them always stays. */
function showFeatures() {
  const { plan } = state;
  $("features").replaceChildren(...Object.entries(FEATURES).map(([name, [label]]) => {
    const used = plan.features.includes(name), image = element("canvas", { width: 20, height: 20 });
    image.getContext("2d").drawImage(picture(bytesOf(name, 20, 1.8), 20, 0.95), 0, 0);
    return element("button", {
      type: "button", class: KNOWN.has(name) ? "" : "own", title: label, "aria-pressed": String(used), "aria-disabled": String(used && plan.features.length === 1),
      onclick: () => {
        const names = Object.keys(FEATURES).filter((other) => (other === name ? !used : plan.features.includes(other)));
        if (!names.length) return say("The network needs at least one feature.");
        if (names.length > MOST) return say(`A network can have ${MOST} features.`);
        plan.features = names;
        showFeatures();
        $("features").children[Object.keys(FEATURES).indexOf(name)].focus();
        changed();
      },
    }, image, element("span", {}, label));
  }));
}

/** Adds what somebody typed in. The backend says how it reads it, or why it cannot. */
async function ownFeature() {
  const field = $("own-feature"), formula = field.value.trim(), { plan } = state;
  const wrong = (problem) => { $("feature-problem").textContent = problem; field.toggleAttribute("aria-invalid", Boolean(problem)); };
  if (!formula) return field.focus();
  if (plan.features.length >= MOST && !plan.features.includes(formula)) return wrong(`A network can have ${MOST} features.`);
  try {
    await learnFeature(formula);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    return wrong(error.message);
  }
  wrong("");
  field.value = "";
  if (state.plan.features.includes(formula)) return;
  state.plan.features = [...state.plan.features, formula];
  showFeatures();
  changed();
}

async function learnFeature(formula) {
  if (!FEATURES[formula]) addFeature(formula, await post("read_feature", { formula }));
}

function showLayers() {
  const { layers } = state.plan;
  $("layers").replaceChildren(...layers.map((count, k) => {
    const row = slider({ name: `layer${k}`, label: `Neurons in layer ${k + 1}`, low: 1, high: 32, whole: true }, count, (value) => { layers[k] = value; changed(); });
    row.className = "layer";
    row.children[1].after(element("button", { type: "button", "aria-label": `Remove layer ${k + 1}`, disabled: layers.length === 1, onclick: () => { layers.splice(k, 1); showLayers(); changed(); } }, "×"));
    return row;
  }));
  $("add").hidden = layers.length >= 8;
}

async function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    if (typeof kept.activation === "string") await learnActivation(kept.activation).catch(() => {});
    const { x, y } = kept.points ?? {};
    if (kept.shape === "own" && (!Array.isArray(x) || !Array.isArray(y) || x.length !== y.length || !x.every((point) => Array.isArray(point) && point.length === 2 && point.every((v) => Math.abs(v) <= 1.8)))) delete kept.shape;
    if (kept.shape === "own") state.plan.points = state.mine = { x, y };
    for (const control of Object.values(CONTROLS).flat()) {
      const value = kept[control.name];
      const fits = control.pick ? state.choices[control.name].some((c) => c.name === value) : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value));
      if (fits) state.plan[control.name] = value;
    }
    const wanted = Array.isArray(kept.features) ? kept.features.filter((name) => typeof name === "string").slice(0, MOST) : [];
    // A formula that cannot be read is left out.
    for (const name of wanted) await learnFeature(name).catch(() => {});
    const names = Object.keys(FEATURES).filter((name) => wanted.includes(name));
    if (names.length) state.plan.features = names;
    const { layers } = kept;
    if (Array.isArray(layers) && layers.length && layers.length <= 8 && layers.every((n) => Number.isInteger(n) && n > 0 && n <= 32)) state.plan.layers = layers;
  } catch {
    // An address from elsewhere, or none.
  }
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", async (event) => {
    const [, text, plan, view = SIXTEEN[state.view] ? "net" : state.view, vary = "split"] = EXAMPLES[event.target.value];
    if (plan.activation) await learnActivation(plan.activation);
    state.plan = structuredClone({ ...USUAL, ...plan });
    document.querySelector(`[name=vary][value=${vary}]`).click();
    document.querySelector(`[name=show][value=${view}]`).click();
    showControls();
    $("example-text").textContent = text;
    play(false);
    train(() => play(true));
  });
  $("add-feature").addEventListener("click", ownFeature);
  $("add-activation").addEventListener("click", ownActivation);
  $("own-activation").addEventListener("keydown", (event) => { if (event.key === "Enter") ownActivation(); });
  $("board-empty").addEventListener("click", () => board.empty());
  $("points-file").addEventListener("change", async ({ target }) => {
    const [file] = target.files;
    if (file?.size > 5e6) say("The table is larger than 5 MB.");
    else if (file) await readTable(await file.text(), file.name);
    target.value = "";
  });
  $("own-feature").addEventListener("keydown", (event) => { if (event.key === "Enter") ownFeature(); });
  $("add").addEventListener("click", () => { state.plan.layers.push(state.plan.layers.at(-1)); showLayers(); changed(); });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0); });
  $("best").addEventListener("click", () => {
    const { split, view, run } = state, best = view === "split" && split ? split.epochs[split.best[parts.i]] : run.history.best_epoch;
    play(false);
    setFrame(run.frames.findLastIndex((f) => f.epoch <= best));
  });
  $("time").addEventListener("input", (event) => { const frame = Math.round(event.target.valueAsNumber); play(false); setFrame(frame); });
  for (const radio of document.getElementsByName("show")) {
    radio.addEventListener("change", () => {
      const view = (state.view = radio.value), bar = $("view");
      // On a phone the switches are wider than the window, and what belongs to the view stands behind them.
      bar.scrollLeft += radio.parentElement.getBoundingClientRect().left - bar.getBoundingClientRect().left - 90;
      for (const [name, id] of [["net", "net"], ["fold", "folds"], ["space", "space"], ["many", "wall"], ["split", "parts"]]) {
        for (const part of [$(id), ...document.querySelectorAll(`.in-${name}`)]) part.hidden = name !== view;
      }
      $("wall").hidden = view !== "many" && view !== "algorithms";
      fold.show(view === "fold");
      $("scale").textContent = view === "space" ? "Compressed heights. The ball stands at its real loss, which can lie off this cut." : "";
      redraw();
      // While a training runs, it brings the other fifteen along.
      if (SIXTEEN[view] && !working && state.run) train();
    });
  }
  for (const radio of document.getElementsByName("vary")) {
    radio.addEventListener("change", () => {
      state.vary = radio.value;
      $("next").textContent = state.vary === "split" ? "Next split" : "Next start";
      if (state.view === "split") train();
    });
  }
  $("next").addEventListener("click", () => {
    const { split } = state, seed = state.plan[SEED[state.vary]];
    // After the last one comes the first one again.
    if (split) choose(split.seeds[(split.seeds.indexOf(seed) + 1) % split.seeds.length]);
  });
  $("lights").addEventListener("change", () => signals.set($("lights").checked));
  // Whoever wants less movement on the screen can still switch it on.
  $("lights").checked = !calm();
  signals.set($("lights").checked);
  $("wall").addEventListener("click", (event) => {
    const many = state[state.view];
    if (!many) return;
    const box = $("wall").getBoundingClientRect(), at = networkAt($("wall"), many, event.clientX - box.left, event.clientY - box.top);
    if (at < 0) return;
    if (many.algorithms) return many.algorithms[at] === state.plan.optimizer ? undefined : setOptimizer(many.algorithms[at]);
    if (many.seeds[at] === state.plan.seed) return;
    state.plan.seed = many.seeds[at];
    showControls();
    play(false);
    train();
  });
  $("answer").addEventListener("click", (event) => {
    if (!state.run) return;
    const { points, reach } = state.run, box = $("answer").getBoundingClientRect();
    const a = ((event.clientX - box.left) / box.width) * 2 * reach - reach, b = reach - ((event.clientY - box.top) / box.height) * 2 * reach;
    const far = points.x.map(([x, y]) => Math.hypot(x - a, y - b));
    signals.send(far.indexOf(Math.min(...far)));
  });
  for (const radio of document.getElementsByName("look")) radio.addEventListener("change", () => scene.setLook(radio.value));
  $("depth").addEventListener("change", () => scene.setDepth($("depth").checked));
  filmButton($("film"), filmOf, say);
  const follow = (on) => { $("follow").setAttribute("aria-pressed", on); scene.follow(on); };
  $("follow").addEventListener("click", () => follow($("follow").getAttribute("aria-pressed") !== "true"));
  document.querySelector("[data-place]").addEventListener("click", () => { follow(false); scene.cameras.visit("whole"); });
  connectTabs(redraw);
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => { play(false); setFrame(state.frame + 1); }, ArrowLeft: () => { play(false); setFrame(state.frame - 1); }, r: () => { play(false); setFrame(0); } }, () => state.run, (key, down) => (!down || state.view === "space") && scene.cameras.press(key, down));
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record", "answer-figure"]) watcher.observe($(id));
}

const TOUR = [
  ["#stage", "Every small picture is a neuron", "Its colours show what it answers for every place of the data: blue for one class, orange for the other. A thick line is a strong connection. The lights show one point after the other on its way to the answer."],
  ["#player", "Watch it learn", "At first the network guesses. With every epoch, one round through the data, its neurons bend into a better answer.", () => { play(false); setFrame(0); play(true); }],
  ["#view .switch", "See it fold", "Choose Folding. Every layer bends the plane of the data a little further, until one flat cut parts the two colours."],
  ["#answer-figure", "What it has learned", "The dots are the data. The colours behind them are the answer of the whole network."],
  ["#example", "Begin with an example", "Two spirals are the hard one. Another example shows a network that learns its own mistakes by heart."],
];

showPages();
const shared = location.hash.length > 1;
state.choices = await get("network_choices").catch((error) => { say(error.message); throw error; });
state.choices.shape.push({ name: "own", label: "Own points" });
if (location.hash.length > 1) await recall();
showControls();
connect();
train(() => {
  play(true);
  offerTour("whole-network", TOUR, !shared);
});
