// The page on which a whole network is trained, with all its numbers.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { context, onContext, stamp } from "../core/context.js";
import { myBorder, onMine, wordsOfMine } from "../core/mine.js";
import { Fold } from "./fold.js";
import { FEATURES, MOST, PLANE, addFeature, bytesOf } from "./features.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { drawAnswer, drawNet, layoutOf, picture, unpack } from "../core/neurons.js";
import { chartTime } from "../core/linked.js";
import { linkNeurons } from "./links.js";
import { $, say, showScores, showAbout, connectTabs } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { fits, row } from "../core/planform.js";
import { connectPlayer, player } from "../core/player.js";
import { showCourse } from "../core/course.js";
import { connectPast, pale } from "../core/past.js";
import { plot } from "../core/plot.js";
import { Scene } from "../surface/scene.js";
import { Board, chooseColumns } from "./own.js";
import { BEND, Signals, addActivation } from "./signals.js";
import { fill, slider } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { tell } from "../core/told.js";
import { PARTS, Split, meaning, open, percent } from "./split.js";
import { drawWall, frameAt, networkAt } from "./wall.js";

const pick = (name, label) => ({ name, label, pick: true });
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const CONTROLS = {
  "data-controls": [
    pick("shape", "Shape"), amount("rows", "Points", 10, 1000, { whole: true }), amount("noise", "Noise", 0, 1, { fine: true }),
    amount("wrong", "Label noise", 0, 0.5), amount("data_seed", "Seed of the data", 0, 99, { whole: true }),
  ],
  "split-controls": [
    amount("validation", "Validation, in %", 5, 40, { whole: true }), amount("test", "Test, in %", 5, 40, { whole: true }), amount("split_seed", "Seed of the split", 0, 95, { whole: true }),
  ],
  "network-controls": [
    pick("activation", "Activation"), pick("beginning", "Weight initialization"), amount("seed", "Seed of the training", 0, 99, { whole: true }),
  ],
  "training-controls": [
    pick("optimizer", "Algorithm"), pick("schedule", "Learning rate schedule"), amount("rate", "Learning rate", 0.0001, 10, { fine: true }), amount("batch", "Batch size", 1, 1000, { whole: true }),
    amount("penalty", "Penalty λ (L2)", 0, 0.1, { fine: true }), amount("epochs", "Epochs", 2, 1000, { whole: true }),
  ],
};
const USUAL = {
  shape: "moons", rows: 200, noise: 0.15, wrong: 0, data_seed: 0, features: PLANE, layers: [6, 6], activation: "tanh", beginning: "xavier", seed: 0,
  optimizer: "adam", schedule: "constant", rate: 0.01, batch: 32, penalty: 0, epochs: 200,
  validation: 20, test: 20, split_seed: 0,
};
const EXAMPLES = [
  ["Two spirals", "A straight line is useless here. The first layer detects edges, and the following ones combine them into spiral arms. With a learning rate of 0.01 this initialization gets stuck at 63 %, another seed does not.", { shape: "spirals", rows: 400, noise: 0.03, layers: [16, 16, 16], rate: 0.005, epochs: 400 }],
  ["Overfitting", "Fifty points, some with a wrong label, and far too many neurons. The training loss keeps falling while the validation loss rises: the network fits the label noise.", { rows: 50, noise: 0.2, wrong: 0.15, layers: [32, 32], rate: 0.02, epochs: 600 }],
  ["Vanishing gradients", "Six layers with sigmoid activation. Open “Gradient per layer”: the gradient in the first layer is thousands of times smaller than in the last one, so it hardly trains. Compare ReLU with He initialization.", { activation: "sigmoid", layers: [8, 8, 8, 8, 8, 8], optimizer: "sgd", rate: 0.5, epochs: 200 }],
  ["XOR needs hidden neurons", "One neuron draws one straight line, and XOR needs at least two. Add neurons to the layer and watch the decision boundary change.", { shape: "squares", noise: 0.05, layers: [1], rate: 0.05, epochs: 200 }],
  ["Feature engineering", "A ring around a disc and a single neuron. With x₁ and x₂ it can only draw a straight line. With their squares as inputs the classes become linearly separable. Click x₁² to remove it.", { shape: "circles", features: ["x1_squared", "x2_squared"], layers: [1], rate: 0.05 }],
  ["16 random initializations", "XOR with only three hidden neurons. The same training runs with 16 different initializations, and only a few of them solve the task. In the others two neurons often learn the same thing, or one is a dead ReLU. Click a network to open it.", { shape: "squares", noise: 0.05, layers: [3], activation: "relu", rate: 0.05, epochs: 200 }, "many"],
  ["Variance of a small test set", "Sixty points, twelve of them in the test set. All sixteen networks have a true accuracy between 82 and 89 %, but their test scores range from 58 to 100 %. With 1,000 points the scores are reliable.", { rows: 60, noise: 0.3, rate: 0.02 }, "split"],
  ["Selection bias", "Sixteen networks are trained and the best one on the validation set is chosen. Its validation accuracy of 95 % is too optimistic, because it was selected for it. The test accuracy, which was not used for the choice, is close to the accuracy on new data.", { shape: "spirals", noise: 0.1, layers: [12, 12], rate: 0.02, seed: 14, validation: 10, split_seed: 1 }, "split", "start"],
  ["Optimizers on two moons", "Every optimizer with a suitable learning rate, the same initial weights and the same batches. Press play and compare how quickly the decision boundary bends. Click a picture to open that network.", { epochs: 60 }, "algorithms"],
  ["Custom activation function", "z * sigmoid(z) was typed in and is differentiated exactly for backpropagation. Enter another one below “Network”, for example sin(z) + z / 2 or exp(-z^2).", { shape: "circles", activation: "z * sigmoid(z)", rate: 0.02 }],
  ["Learning rate too high", "Plain gradient descent with a high learning rate. The iterates jump between the walls of the valley instead of descending.", { optimizer: "sgd", rate: 8, batch: 200, layers: [6, 6], epochs: 150 }],
];

const state = { plan: structuredClone(USUAL), view: "net", vary: "split", many: undefined, algorithms: undefined, split: undefined, choices: null, run: null, frame: 0, playing: false };
const scene = new Scene($("surface"), $("labels"), { names: ["main direction", "second direction", "loss"] });
const netNow = () => {
  const { run, frame } = state;
  if (!run || state.view !== "net" || $("net").clientWidth < 200 || $("net").clientHeight < 220) return null;
  return { run, frame: run.frames[Math.floor(frame)], layout: layoutOf($("net"), run.sizes) };
};
const signals = new Signals($("signals"), netNow);
linkNeurons({ canvas: $("net"), now: netNow, names: (k) => FEATURES[state.run.features[k]]?.[0] ?? state.run.features[k] });

/** The neurons and the sheet have no labels, but a video wants to know where they would be. */
const bare = $("stage").appendChild(element("div"));
const fold = new Fold($("folds"), showStage, bare);

const parts = new Split($("parts"), choose);

/** The buttons of the layers, and what the sheet shows at one of them. */
function showStage(stage, wider) {
  const { sizes, folds } = state.run, last = folds.length;
  const button = (text, more) => element("button", { type: "button", ...more }, text);
  $("stages").replaceChildren(
    button("Fold", { title: "Data and activations of all layers", onclick: () => fold.replay() }),
    ...sizes.slice(0, -1).map((_, l) => button(l ? (last > 3 ? `${l}` : `Layer ${l}`) : "Data", { "aria-pressed": String(l === stage), "aria-label": l ? `Layer ${l}` : "Data", onclick: () => fold.to(l) })),
  );
  const { shown } = folds[stage - 1] ?? {}, count = sizes[stage];
  const seen = count > 3 ? `${count} neurons span ${count} dimensions. The three shown explain ${(100 * shown).toFixed(0)} % of the variance.` : `${count === 1 ? "Its one neuron is" : `Its ${count} neurons are`} shown completely.`;
  $("fold-note").replaceChildren(
    element("strong", {}, stage ? `The data as represented in layer ${stage}` : "The input plane"),
    stage ? seen + (stage === last ? ` Now linearly separable: orange above, blue below.${wider ? " The picture is stretched." : ""}` : "") : "Every layer transforms the plane until the classes are linearly separable.",
  );
}

// ---- Training

let working = false, again = false, past;
async function train(then) {
  again = true;
  if (then) train.then = then;
  if (working) return;
  await busy(async () => {
    while (again) {
      again = false;
      // The split says nothing about the network of the other views.
      const [plan] = SIXTEEN.many.ask(state.plan), key = `${stamp()} ${JSON.stringify(plan)}`;
      const run = state.run?.key === key ? state.run : await post("train_network", plan);
      if (again && `${stamp()} ${JSON.stringify(SIXTEEN.many.ask(state.plan)[0])}` !== key) continue;
      if (run !== state.run) show(run, key);
      else past.note(state.plan, { end: endOf(run), run, beside: state.table });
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
  const [plan, seed] = kind.ask(state.plan), key = `${stamp()} ${JSON.stringify(seed ? { ...plan, [seed]: Math.floor(plan[seed] / 16) } : plan)}`;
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
  past.note(state.plan, { end: endOf(run), run, beside: state.table });
  const lowest = Math.min(...[...surface.path_cost, ...surface.cost.flat()].filter((cost) => cost !== null));
  scene.setSurface(surface, { places: [], cost: lowest }, null, true);
  const none = surface.path0.map(() => 0);
  scene.setRuns([{ color: "--way-1", w0: surface.path0, w1: surface.path1, cost: surface.path_cost, slope0: none, slope1: none }]);
  $("slope-keys").replaceChildren(...run.history.slopes.map((_, k) => element("span", { style: `--run:${layerColor(k)}` }, element("i"), layerName(k))));
  const { loss_seen: seen, loss_unseen: unseen } = run.history;
  showCourse($("time"), [seen, unseen].map((list) => frames.map(({ epoch }) => list[epoch])), { what: "the training loss above, and the validation loss below it", names: ["training loss", "validation loss"], held: 1, steps: frames.map(({ epoch }) => epoch), unit: "epoch" });
  setFrame(frames.length - 1);
}

const endOf = ({ stopped, history }) => (stopped === "diverged" ? "diverged" : `validation accuracy ${percent(history.right_unseen.at(-1))}`);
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
  tell(run.frames[k].math, `epoch ${epoch}`);
  if (state.view === "split") return showSplit(epoch);
  drawOutput(run, k);
  if (state.view === "many") drawWall($("wall"), state.many, state.many && frameAt(state.many, epoch), state.plan.seed % 16);
  else if (state.view === "algorithms") drawWall($("wall"), state.algorithms, state.algorithms && frameAt(state.algorithms, epoch), state.algorithms?.algorithms.indexOf(state.plan.optimizer), "Training the same network with every optimizer …");
  else if (state.view === "fold") fold.set(run, run.frames[k]);
  else scene.setTime(k);
  showShares([["seen", "training"], ["unseen", "validation"]].map(([name, text]) => [past[`right_${name}`][epoch], `${text} accuracy`]));
  const slopes = past.slopes.map((list) => list[epoch]);
  const rows = [
    ["Training loss", short(past.loss_seen[epoch], 6)], ["Validation loss", short(past.loss_unseen[epoch], 6)],
    ["Lowest validation loss", `epoch ${past.best_epoch}`], ["Gradient norm, first layer", short(slopes[0], 3)], ["Gradient norm, output", short(slopes.at(-1), 3)],
    ["Parameters", String(run.numbers)], ["Variance shown by the slice", percent(run.surface.explained)],
  ];
  showAbout(rows);
  $("say").textContent = verdict(past, epoch, run.stopped === "diverged" && epoch === last);
  drawCharts(epoch);
}

/** What stands for the world: new points of the same rule, or own ones that no network learns from. */
const keptBack = (count, others) => (context() ? `${count} held-out rows` : state.plan.points ? `${count} held-out points` : others);
const newOnes = () => keptBack(state.split.sizes.world, "2,000 new points");
const showShares = (scores) => showScores(scores.map(([share, text]) => [percent(share), text]));

/** The view of the three parts. All numbers next to it are those of the network it shows. */
function showSplit(epoch) {
  const { split } = state, seed = state.plan[SEED[state.vary]], k = split ? frameAt(split, epoch) : 0;
  parts.set(split, seed, k);
  if (!split) return;
  const { i } = parts, { right, loss, sizes, best } = split, cells = split.side ** 2, at = best[i];
  drawAnswer($("answer"), split.pictures[k].subarray(i * cells, (i + 1) * cells), split.points, state.run.reach);
  showShares(PARTS.map(({ name, label }) => [right[name][k][i], name === "world" ? `accuracy on ${newOnes()}` : `${label}, ${sizes[name]} points`]));
  showAbout([
    ...PARTS.map(({ name, label }) => [`Loss, ${label.toLowerCase()}`, short(loss[name][k][i], 6)]),
    ["Early stopping at", `epoch ${split.epochs[at]}`], ["Test accuracy there", percent(right.test[at][i])], ["Accuracy on new points there", percent(right.world[at][i])],
  ]);
  $("say").textContent = split.ended[i] ? "The weights diverged here. Try a lower learning rate." : meaning(split, i, k);
  const x = { title: "Epoch", range: [0, split.epochs.at(-1)] };
  const lines = (of) => PARTS.map(({ name, label, color }) => ({ name: label.toLowerCase(), color: `var(${color})`, points: of[name].map((row, n) => [split.epochs[n], row[i]]), faded: name === "world" ? 0.45 : undefined }));
  const more = { cursor: epoch, tooltip: true, time: epochs() };
  keys(PARTS.map(({ name, label, color }) => [color, name === "world" ? newOnes() : label]));
  if (!$("panel-loss").hidden) plot($("loss"), { x, y: { title: "Loss", log: true }, lines: lines(loss), references: [{ axis: "x", at: split.epochs[at], name: "early stopping: epoch" }], ...more });
  if (!$("panel-right").hidden) plot($("right"), { x, y: { title: "Accuracy" }, lines: lines(right), references: [{ axis: "x", at: split.epochs[at], name: "early stopping: epoch" }], ...more });
  drawSlopes(epoch);
}

/** The names of the lines in the charts of loss and right answers. */
function keys(names) {
  for (const list of document.querySelectorAll("[data-of=scores]")) list.replaceChildren(...names.map(([color, text]) => element("span", { style: `--run:var(${color})` }, element("i"), text)));
}

function verdict(past, epoch, diverged) {
  if (diverged) return "The weights diverged here. Try a lower learning rate.";
  const { best_epoch: best, loss_unseen: fresh, loss_seen: own } = past;
  if (past.right_unseen[epoch] > 0.95) return "Converged: training and validation accuracy are high.";
  if (epoch > best && fresh[epoch] > 1.2 * fresh[best] && own[epoch] < own[best]) return `Overfitting since epoch ${best}: the training loss falls, the validation loss rises.`;
  if (past.right_seen[epoch] < 0.6) return "Hardly better than chance.";
  return "";
}

const line = (name, color, list) => ({ name, color, points: list.map((value, k) => [k, value]) });

function drawSlopes(epoch) {
  const { history: past, frames } = state.run;
  if (!$("panel-slopes").hidden) plot($("slopes"), { x: { title: "Epoch", range: [0, frames.at(-1).epoch] }, y: { title: "Gradient norm", log: true }, lines: past.slopes.map((list, k) => line(layerName(k), layerColor(k), list)), cursor: epoch, tooltip: true, time: epochs() });
}

function drawCharts(epoch) {
  const { history: run, frames } = state.run, x = { title: "Epoch", range: [0, frames.at(-1).epoch] };
  const pairOf = (name, of) => [line("training", "var(--run-1)", of[`${name}_seen`]), line("validation", "var(--run-2)", of[`${name}_unseen`])];
  const old = past.before()?.history, pair = (name) => { const now = pairOf(name, run); return [...(old ? pale(pairOf(name, old), now, { last: x.range[1], log: name === "loss" }) : []), ...now]; };
  keys([["--run-1", "training points"], ["--run-2", keptBack(state.run.new, "1,000 validation points")]]);
  if (!$("panel-loss").hidden) plot($("loss"), { x, y: { title: "Loss", log: true }, lines: pair("loss"), references: [{ axis: "x", at: run.best_epoch, name: "lowest validation loss: epoch" }], cursor: epoch, tooltip: true, time: epochs() });
  if (!$("panel-right").hidden) plot($("right"), { x, y: { title: "Accuracy" }, lines: pair("right"), cursor: epoch, tooltip: true, time: epochs() });
  drawSlopes(epoch);
}

/** What the network says over the plane, with the border of the model in the lab. */
function drawOutput(run, k) {
  const mine = myBorder({ edge: 1.5, reach: run.reach });
  drawAnswer($("answer"), run.frames[k].output, run.points, run.reach, mine);
  $("mine").hidden = !mine;
  if (mine) $("mine").lastChild.textContent = wordsOfMine();
  if (state.view === "net") drawNet($("net"), run, k, mine);
}

function redraw() {
  state.shown = null;
  setFrame(state.frame);
}

const play = player({ state, setFrame, last: () => state.run.frames.length - 1, pace: () => 80 / Number($("speed").value) });
const time = chartTime({ state, play, setFrame }), epochs = () => time(state.run.frames.map((f) => f.epoch));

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
    const { epoch } = run.frames[Math.floor(state.frame)], share = (list) => `${(100 * list[epoch]).toFixed(0)} % accuracy`;
    return [{ color: "--run-1", text: `Epoch ${epoch}, training points: ${share(run.history.right_seen)}` }, { color: "--run-2", text: `Validation points: ${share(run.history.right_unseen)}` }];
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
  showChecked({ subject: `optimizer ${plan.optimizer}` });
  for (const [id, controls] of Object.entries(CONTROLS)) {
    // An algorithm that needs all points at every step leaves nothing to choose there.
    const used = controls.filter(({ name }) => (name === "batch" ? !optimizerOf(plan.optimizer).whole : !plan.points || !["rows", "noise", "wrong"].includes(name)));
    $(id).replaceChildren(...used.map((given) => {
      const control = plan.points && given.name === "data_seed" ? { ...given, label: "Seed of the held-out points" } : given;
      const { name } = control, set = (value) => { if (name === "optimizer") return setOptimizer(value); if (name === "shape") return setShape(value); plan[name] = value; changed(); };
      return row(control, plan[name], choices[name], set);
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
    $("points-note").textContent = `${name}: ${points.y.length === rows ? rows : `${points.y.length} of ${rows}`} rows. Blue is ${table.names[0]}, orange is ${table.names[1]}. Both columns are scaled to the plot range.`;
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
      if (fits(control, value, state.choices[control.name])) state.plan[control.name] = value;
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
    train();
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
  $("best").addEventListener("click", () => {
    const { split, view, run } = state, best = view === "split" && split ? split.epochs[split.best[parts.i]] : run.history.best_epoch;
    play(false);
    setFrame(run.frames.findLastIndex((f) => f.epoch <= best));
  });
  connectPlayer({ state, play, setFrame, fly: (key, down) => (!down || state.view === "space") && scene.cameras.press(key, down) });
  past = connectPast({ back: (plan, table) => { Object.assign(state, { plan, table, mine: plan.points ?? state.mine }); showControls(); changed(); } });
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
      $("scale").textContent = view === "space" ? "Logarithmic height. The marker is drawn at its true loss, which can lie off this slice." : "";
      redraw();
      // While a training runs, it brings the other fifteen along.
      if (SIXTEEN[view] && !working && state.run) train();
    });
  }
  for (const radio of document.getElementsByName("vary")) {
    radio.addEventListener("change", () => {
      state.vary = radio.value;
      $("next").textContent = state.vary === "split" ? "Next split" : "Next seed";
      if (state.view === "split") train();
    });
  }
  $("next").addEventListener("click", () => {
    const { split } = state, seed = state.plan[SEED[state.vary]];
    // After the last one comes the first one again.
    if (split) choose(split.seeds[(split.seeds.indexOf(seed) + 1) % split.seeds.length]);
  });
  $("lights").addEventListener("change", () => signals.set($("lights").checked));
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
  onTheme(() => {
    const { run } = state;
    showFeatures();
    if (!run) return;
    scene.recolour();
    fold.recolour(run, run.frames[Math.floor(state.frame)]);
    redraw();
  });
  connectTabs(redraw);
  const watcher = new ResizeObserver(redraw);
  for (const id of ["stage", "record", "answer-figure"]) watcher.observe($(id));
}

const TOUR = [
  ["#stage", "The network", "Each small picture shows the output of one neuron over the input plane, blue for one class and orange for the other. Line width is the weight. “Signals” sends data points through the network, and a click in the output picture sends that point."],
  ["#player", "Training", "The network starts with random weights. One epoch is one pass over the training data.", () => { play(false); setFrame(0); play(true); }],
  ["#view .switch", "Folding", "Shows the data after every layer. The network transforms the plane until one linear cut separates the classes."],
  ["#answer-figure", "Output", "Dots: data points. Background: the prediction of the network."],
  ["#example", "Examples", "Two spirals, overfitting, vanishing gradients and others, each with a short explanation."],
];

showPages();
const shared = location.hash.length > 1;
state.choices = await get("network_choices").catch((error) => { say(error.message); throw error; });
state.choices.shape.push({ name: "own", label: "Own points" });
if (location.hash.length > 1) await recall();
showControls();
connect();
onContext(() => train());
onMine(() => { if (state.shown && state.view !== "split") drawOutput(state.shown.run, state.shown.k); });
train(() => {
  offerTour("whole-network", TOUR, !shared);
});
