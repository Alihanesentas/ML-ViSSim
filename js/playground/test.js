// The test of a model of one's own: the same splits of the rows for it and for ready models, one split after the other.
import { ApiError, post } from "../core/api.js";
import { drawing, element, short } from "../core/format.js";
import { $, grouped, say } from "../core/page.js";
import { plot } from "../core/plot.js";
import { slider } from "../core/slider.js";
import { choice } from "../surface/settings.js";
import { connectWatch, pause, showWatch } from "./watch.js";

const OWN = "var(--run-1)", OTHER = "var(--run-2)", MANY_ROWS = 2000, PLACES = 12, SHOWN = 30;
/** Where a difference comes from is said if this part of it lies in a third of the rows. */
const MOSTLY = 0.5, THIRD = PLACES / 3;
const HOLDS = [{ name: "random", label: "Random rows" }, { name: "last", label: "The last rows" }];
const RIVALS = [{ name: "tuned", label: "Best of a few" }, { name: "usual", label: "As they come" }];
const number = (name, label, low, high) => ({ name, label, low, high, whole: true });
const FOLDS = number("folds", "Parts of the rows", 2, 10), ROUNDS = number("rounds", "Rounds", 1, 10), STARTS = number("starts", "Starts per split", 1, 10);

/** The settings of a test, as far as what was kept of them makes sense. `rounds` is null until somebody chooses. */
export function testOf(kept) {
  const whole = ({ name, low, high }, usual) => (Number.isInteger(kept?.[name]) && kept[name] >= low && kept[name] <= high ? kept[name] : usual);
  return {
    folds: whole(FOLDS, 5), rounds: whole(ROUNDS, null), starts: whole(STARTS, 1),
    hold: kept?.hold === "last" ? "last" : "random", tuned: kept?.tuned !== false,
    without: Array.isArray(kept?.without) ? kept.without.filter((name) => typeof name === "string") : [],
  };
}

let page;
// about: what there is to test. run: the splits so far, with the numbers of all models.
const state = { about: null, sign: "", run: null, chosen: null, column: null, picked: false, view: "errors", tried: new Map() };

export function connectTest(given) {
  page = given;
  $("run-test").addEventListener("click", () => (state.run?.going ? stop() : run()));
  const choose = (column) => { Object.assign(state, { column, picked: true }); show(); };
  $("place-column").addEventListener("change", (event) => choose(event.target.value));
  $("views").addEventListener("change", (event) => { state.view = event.target.value; show(); });
  connectWatch({ choose, now: () => {
    const { about, run: now } = state;
    return watching() ? { run: now, about, own: now.models[0], rival: chosenOf(other()), column: state.column, body: request(), figure } : null;
  } });
  new ResizeObserver(() => { if (page.plan().mode === "test" && state.run) drawRecord(); }).observe($("test-record"));
}

/** A model that is changed does not have the result of the one before. */
export function leaveTest() { stop(); pause(); }

const watching = () => state.view === "watch" && !!state.run?.judged;
/** A model with the settings it has taken most often. */
const chosenOf = (model) => model && { ...model, values: JSON.parse(usualOf(model)) };

const rounds = () => page.plan().test.rounds ?? (state.about?.rows > MANY_ROWS ? 1 : 4);
function request() {
  const { test } = page.plan(), { folds, hold, starts, tuned } = test;
  return { ...page.body(), test: { folds, rounds: rounds(), hold, starts, tuned } };
}
/** Everything that changes an error. What is only shown in another way is left out. */
const signOf = ({ axes, show, sides, steps, walkers, pieces, learns, ...body }) => JSON.stringify([body, steps, walkers[0]]);
const dataOf = ({ data: { scaled, share, seed, ...data }, ...body }) => JSON.stringify(data.kind === "table" ? data : { ...data, seed });
const words = (error) => { if (!(error instanceof ApiError)) throw error; say(error.message); };

/** Called whenever the test comes to sight or its model has changed. */
export async function showTest() {
  // A model that is still being read is tested as soon as it is known.
  if (page.busy()) { $("run-test").disabled = true; return; }
  const body = request(), sign = signOf(body);
  if (sign !== state.sign) {
    stop();
    Object.assign(state, { sign, run: null, about: null, picked: false });
    show();
    try {
      const about = await post("begin_test", body);
      if (state.sign !== sign) return;
      state.about = about;
      say("");
      // The number of rounds depends on the number of rows.
      if (signOf(request()) !== sign) return showTest();
    } catch (error) {
      if (state.sign === sign) { state.sign = ""; words(error); }
      return;
    }
  }
  show();
}

const rivals = () => (state.about?.ready ?? []).filter(({ name }) => name === "guess" || !page.plan().test.without.includes(name));

async function run() {
  const { about, sign } = state;
  if (!about) return;
  const body = request(), others = rivals(), models = [{ name: "own", label: "Your model" }, ...others].map((one) => ({ ...one, errors: [], square: new Float64Array(about.rows), said: new Float64Array(about.rows), seconds: 0, settings: new Map(), failed: 0, moving: 0, alike: 0 }));
  const now = { going: true, models, done: 0, times: new Uint16Array(about.rows), share: 0, began: performance.now(), judged: false, sign };
  state.run = now;
  state.chosen = null;
  show();
  try {
    for (let split = 0; split < about.splits && now.going; split++) {
      const { models: told, seen, unseen } = await post("test_split", { ...body, rivals: others.map(({ name }) => name), split });
      if (!now.going || state.run !== now) return;
      now.share += unseen.length / seen / about.splits;
      for (const row of unseen) now.times[row]++;
      if (!split) Object.assign(now, { held: unseen, begun: told[0].begun ?? 0 });
      told.forEach(({ error, off, seconds, settings, moving, alike }, k) => {
        const model = models[k];
        model.errors.push(error);
        model.seconds += seconds;
        if (moving) model.moving++;
        model.alike += alike ?? 0;
        if (settings) { const key = JSON.stringify(settings); model.settings.set(key, (model.settings.get(key) ?? 0) + 1); }
        if (!off) { model.failed++; return; }
        unseen.forEach((row, i) => { model.square[row] += off[i] ** 2; model.said[row] += off[i]; });
      });
      now.done = split + 1;
      show();
    }
    const { models: judged } = await post("judge_test", { errors: models.map(({ errors }) => errors), share: now.share });
    if (state.run !== now) return;
    judged.forEach((one, k) => Object.assign(models[k], one));
    now.judged = true;
    const data = dataOf(body), tried = state.tried.get(data) ?? new Set();
    state.tried.set(data, tried.add(body.formula + JSON.stringify([body.loss, body.l1, body.l2])));
    now.tried = tried.size;
    now.starts = body.test.starts;
    say("");
  } catch (error) {
    if (state.run === now) { state.run = null; words(error); }
  } finally {
    now.going = false;
    if (state.run === now) show();
  }
}

function stop() {
  if (!state.run?.going) return;
  state.run.going = false;
  show();
}

// ---- What is shown

const mean = (list) => { const good = list.filter((value) => value !== null); return good.length ? good.reduce((sum, value) => sum + value, 0) / good.length : null; };
/** All errors of a test have the same number of digits, so that they can be compared at a glance. */
function figure(value) {
  if (value === null || value === undefined) return "–";
  const { about, run: now } = state;
  if (about.classes) return `${(100 * value).toFixed(1).replace("-", "−")} %`;
  const size = Math.max(...now.models.slice(0, 2).map(({ errors }) => mean(errors) ?? 0)) || 1, digits = 2 - Math.floor(Math.log10(size));
  return size >= 1e6 || size < 1e-3 ? short(value, 3) : value.toFixed(Math.max(digits, 0)).replace("-", "−");
}
const lower = (label) => label[0].toLowerCase() + label.slice(1);
/** What the test says of another model: only what is more than luck counts. */
const verdictOf = ({ against }) => (!against ? null : against.low > 0 ? "worse" : against.high < 0 ? "better" : "unclear");
const VERDICTS = { worse: "worse than yours", better: "better than yours", unclear: "no clear difference" };

function show() {
  const { about, run: now } = state;
  showForm();
  $("run-test").disabled = !about || (!now?.going && page.busy());
  $("run-test").textContent = now?.going ? "Stop" : now?.judged ? "Run it again" : "Run the test";
  const left = now?.going && now.done ? ((performance.now() - now.began) / now.done) * (about.splits - now.done) / 1000 : null;
  $("test-plan").textContent = !about ? "" : now?.going ? `Split ${now.done + 1} of ${about.splits}${left === null ? "" : `, about ${Math.max(1, Math.round(left))} s left`}`
    : `${about.splits} splits: learned from ${grouped(about.seen)} rows, tested on ${grouped(about.rows - about.seen)}.${page.plan().test.hold === "last" ? " Later splits learn from more." : ""}`;
  $("test-says").textContent = !about ? "" : `${about.classes ? "Share of wrong answers" : "Root of the mean squared error, in the unit of y"}. A dot is one split, the line is the mean. Lower is better.`;
  document.body.toggleAttribute("data-tested", !!now?.done);
  const rival = other(), names = Object.keys(about?.columns ?? {});
  if (now?.judged && rival && !("from" in rival)) rival.from = sourceOf(now.models[0], rival);
  if (!state.picked) state.column = now?.judged ? rival?.from?.column ?? strongest() : names[0];
  $("views").querySelector("[value=watch]").disabled = !now?.judged;
  for (const input of $("views").querySelectorAll("input")) input.checked = input.value === (watching() ? "watch" : "errors");
  $("errors").hidden = watching();
  $("watch").hidden = !watching();
  if (watching()) showWatch(); else pause();
  showEntries();
  showFacts();
  if (now?.done) drawRecord();
}

function showForm() {
  const { test } = page.plan(), { about } = state;
  if (!about) return;
  const set = (name) => (value) => { test[name] = value; page.changed(); clearTimeout(set.later); set.later = setTimeout(showTest, 200); };
  const open = document.activeElement?.closest("#test-setup") && document.activeElement;
  const sign = JSON.stringify([about.ready, test, rounds()]);
  // While somebody drags a slider it stays the same one.
  if (showForm.sign === sign) return;
  showForm.sign = sign;
  $("rivals").replaceChildren(...about.ready.map(({ name, label }) => element("label", { class: "check" }, element("input", { type: "checkbox", value: name, checked: name === "guess" || !test.without.includes(name), disabled: name === "guess", onchange: (event) => {
    test.without = event.target.checked ? test.without.filter((one) => one !== name) : [...test.without, name];
    page.changed();
    stop();
    state.run = null;
    show();
  } }), label)), choice({ name: "tuned", label: "Their settings", options: RIVALS }, test.tuned ? "tuned" : "usual", (value) => set("tuned")(value === "tuned")));
  if (open?.type === "range") return;
  $("test-controls").replaceChildren(slider(FOLDS, test.folds, set("folds")), ...(test.hold === "last" ? [] : [slider(ROUNDS, rounds(), set("rounds"))]), slider(STARTS, test.starts, set("starts")), choice({ name: "hold", label: "Hold back", options: HOLDS }, test.hold, set("hold")));
}

/** One line for every model: its name, a dot for every split, its mean, and what that means. */
function showEntries() {
  const { about, run: now } = state;
  if (!about) { $("entries").replaceChildren(); $("entry-axis").replaceChildren(); return; }
  const models = now?.done ? now.models.map((one) => ({ ...one, middle: mean(one.errors) })).sort((a, b) => (a.middle ?? Infinity) - (b.middle ?? Infinity)) : [{ name: "own", label: "Your model", errors: [] }, ...rivals().map((one) => ({ ...one, errors: [] }))];
  const errors = models.flatMap((one) => one.errors.filter((e) => e !== null)), guess = models.find(({ name }) => name === "guess"), top = guess?.middle ? Math.min(Math.max(...errors), 1.6 * Math.max(guess.middle, ...models.filter(({ name }) => name === "own").map(({ middle }) => Math.min(middle ?? 0, 3 * guess.middle)))) : Math.max(...errors, 1e-9);
  const least = Math.min(...errors), low = least > 0.55 * top ? least - 0.12 * (top - least) : 0, at = (value) => `${(2 + (96 * (Math.min(value, top) - low)) / (top - low || 1)).toFixed(2)}%`;
  const chosen = other()?.name;
  $("entries").replaceChildren(...models.map((one) => {
    const own = one.name === "own", said = verdictOf(one), picture = drawing("svg", { "aria-hidden": "true" }, ...one.errors.map((e, k) => (e === null ? "" : drawing("circle", { cx: at(e), cy: `${50 + (((k * 7) % 5) - 2) * 9}%`, r: 3 }))), ...(one.middle === null || one.middle === undefined ? [] : [drawing("line", { x1: at(one.middle), x2: at(one.middle), y1: "18%", y2: "82%" })]));
    const text = [now?.done ? `${figure(one.middle)}${one.spread ? ` ± ${figure(one.spread)}` : ""}` : "", own ? "" : one.failed ? `no answer in ${one.failed} of ${now.done}` : VERDICTS[said] ?? ""];
    return element("button", { type: "button", class: `entry${own ? " mine" : ""}`, "aria-pressed": String(one.name === chosen), disabled: !now?.done || own, style: `--run:${own ? OWN : one.name === chosen ? OTHER : "var(--soft)"}`, "data-model": one.name, title: own ? null : "Compare yours with this one", onclick: () => { state.chosen = one.name; show(); $("entries").querySelector(`[data-model=${one.name}]`).focus(); } },
      element("span", {}, one.label), picture, element("span", { class: "sum" }, text[0]), element("span", { class: `said ${said ?? ""}` }, text[1]));
  }));
  const step = now?.done ? 10 ** Math.floor(Math.log10((top - low) / 2)) : 0, nice = [1, 2, 5, 10].map((m) => m * step).find((s) => (top - low) / s <= 5), ticks = [];
  for (let v = Math.ceil(low / nice) * nice; nice && v <= top; v += nice) ticks.push(v);
  $("entry-axis").replaceChildren(...ticks.map((v) => drawing("text", { x: at(v), y: 14, "text-anchor": "middle" }, about.classes ? `${Math.round(100 * v)} %` : short(v, 3))));
  $("entries").style.setProperty("--marks", ticks.length ? ticks.map((v) => `linear-gradient(var(--grid), var(--grid)) ${at(v)} 0 / 1px 100% no-repeat`).join(", ") : "none");
}

/** The model yours is compared with: the one that was clicked, or the best of the others. */
function other() {
  const { run: now, chosen } = state;
  if (!now?.done) return null;
  const others = now.models.slice(1);
  return others.find(({ name }) => name === chosen) ?? others.filter(({ name }) => name !== "guess" || others.length === 1).reduce((best, one) => ((mean(one.errors) ?? Infinity) < (mean(best?.errors ?? []) ?? Infinity) ? one : best), null) ?? others[0] ?? null;
}

function showFacts() {
  const { about, run: now } = state, rival = other();
  if (!now?.done) {
    $("verdict").textContent = about ? "Not tested yet." : "";
    $("two-runs").replaceChildren();
    $("why").textContent = "";
    $("notes-title").hidden = true;
    $("test-notes").replaceChildren();
    return;
  }
  const [own, ...others] = now.models, known = others.map(verdictOf), count = (what) => known.filter((one) => one === what).length, best = others.reduce((low, one) => ((one.mean ?? Infinity) < (low.mean ?? Infinity) ? one : low));
  $("verdict").textContent = now.going ? "The test is running. What is more than luck is only said at its end."
    : !now.judged ? `Stopped after ${now.done} of ${about.splits} splits, so there is no result.`
      : own.failed ? `Your model had no answer in ${own.failed} of ${about.splits} splits. A smaller learning rate or another start can help.`
        : count("worse") === others.length ? "Your model is better than all others here."
          : count("better") ? `${count("better") === 1 ? `${others[known.indexOf("better")].label} is` : `${count("better")} others are`} better than your model here.`
            : own.mean <= best.mean ? `Yours has the lowest error, and is clearly better than ${count("worse")} of ${others.length}.`
              : `${best.label} has the lowest error, but no other model is clearly better than yours.`;
  const block = (one, color, facts) => element("div", { class: "run", style: `--run:${color}` }, element("div", { class: "top" }, element("i", { class: "dot" }), one.label), element("div", { class: "value" }, figure(mean(one.errors)), " ", element("small", {}, about.classes ? "wrong" : "error")), element("dl", {}, ...facts.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)])));
  const sign = (value) => `${value > 0 ? "+" : ""}${figure(value)}`, { against } = rival ?? {};
  $("two-runs").replaceChildren(
    block(own, OWN, [...(own.spread ? [["Spread over the splits", `± ${figure(own.spread)}`]] : []), ["Weights that learn", about.weights], ["Learned by", page.learner()], ...(now.judged && now.starts > 1 ? [["Starts that end as low", `${own.alike} of ${about.splits * now.starts}`]] : [])]),
    ...(rival ? [block(rival, OTHER, against ? [["Difference to yours", sign(against.mean)], ["95 % interval", `${sign(against.low)} to ${sign(against.high)}`], ["Yours is better in", `${against.wins} of ${about.splits} splits`]] : [])] : []));
  $("why").textContent = now.judged ? whyOf(own, rival) : "";
  const notes = now.judged ? notesOf(own, rival, now) : [];
  $("notes-title").hidden = !notes.length;
  $("test-notes").replaceChildren(...notes.map(([text, bad, act]) => element("li", { class: bad ? "bad" : null }, text, ...(act ? [element("button", { type: "button", onclick: act[1] }, act[0])] : []))));
}

/**
 * Where most of the difference between two models comes from: a third of the rows, in the order of one column.
 * It is looked for in one half of the rows and measured in the other, because among many places one looks good by chance.
 */
function sourceOf(own, rival) {
  if (!["worse", "better"].includes(verdictOf(rival)) || own.failed || rival.failed) return null;
  const { run: { times }, about } = state, rows = about.y.map((_, i) => i).filter((i) => times[i]), halves = [0, 1].map((k) => rows.filter((_, i) => i % 2 === k));
  const far = (some) => some.reduce((sum, i) => sum + (rival.square[i] - own.square[i]) / times[i], 0), sign = Math.sign(rival.against.mean), whole = halves.map(far);
  if (rows.length < 4 * PLACES || whole.some((sum) => Math.sign(sum) !== sign)) return null;
  let best = null;
  for (const [column, xs] of Object.entries(about.columns)) {
    const order = halves[0].map((i) => xs[i]).sort((a, b) => a - b), at = (part) => order[Math.min(Math.round((part * order.length) / PLACES), order.length - 1)];
    for (let k = 0; k + THIRD <= PLACES; k++) {
      const low = k ? at(k) : -Infinity, high = k + THIRD < PLACES ? at(k + THIRD) : Infinity, inside = halves.map((half) => half.filter((i) => xs[i] >= low && xs[i] < high));
      if (inside[0].length > halves[0].length / 2) continue;
      const share = far(inside[0]) / whole[0];
      if (share > (best?.share ?? 0)) best = { column, low, high, share, told: far(inside[1]) / whole[1], rows: inside[1].length / halves[1].length };
    }
  }
  return best && best.told >= MOSTLY && best.told > 1.5 * best.rows ? best : null;
}

/** The column that goes together with y the most. */
function strongest() {
  const { columns, y } = state.about, off = (list) => { const middle = mean(list); return list.map((v) => v - middle); }, dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0), ys = off(y);
  const tie = (xs) => { const x = off(xs); return Math.abs(dot(x, ys)) / Math.sqrt(dot(x, x) || 1); };
  return Object.entries(columns).map(([name, xs]) => [name, tie(xs)]).reduce((best, one) => (one[1] > best[1] ? one : best))[0];
}

/** The same in words. */
function whyOf(own, rival) {
  if (!rival?.from) return "";
  const { column, low, high, told, rows } = rival.from, [first, second] = verdictOf(rival) === "worse" ? ["Yours", lower(rival.label)] : [rival.label, "yours"];
  const where = low === -Infinity ? `below ${short(high, 3)}` : high === Infinity ? `from ${short(low, 3)} on` : `from ${short(low, 3)} to ${short(high, 3)}`;
  return `${first} beats ${second} mostly where ${column} is ${where}: ${told >= 0.995 ? "all" : `${Math.round(100 * told)} %`} of the difference comes from these ${Math.round(100 * rows)} % of the rows.`;
}

/** What somebody has to know who wants to believe the numbers. */
function notesOf(own, rival, now) {
  const { about } = state, { test, data } = page.plan(), notes = [], fast = page.plan().walkers[0].algorithm === "LBFGS";
  if (own.moving) notes.push([`In ${own.moving} of ${about.splits} splits the cost of your model was still falling when the steps ran out. Take more steps${fast ? "" : ", or an algorithm that needs fewer"}.`, true, fast ? null : ["Learn with L-BFGS", () => page.learnWith("LBFGS")]]);
  if (now.starts > 1 && own.alike < 0.5 * about.splits * now.starts) notes.push(["Most starts of your model end at a higher cost than the best one. With a single start it can be much worse.", true]);
  if (rival?.against && verdictOf(rival) === "unclear") notes.push([`${rival.label}: the difference can be luck, because the interval contains 0. More rows make it narrower, more rounds hardly do.`, true]);
  if (about.seen < 10 * about.weights) notes.push([`${about.seen} rows for ${about.weights} weights are few. Such a model can learn the noise.`, true]);
  if (about.twice) notes.push([`${about.twice === 1 ? "One row is" : `${grouped(about.twice)} rows are`} in the table twice. The same row can be learned from and tested on, which makes errors too small.`, true]);
  if (now.tried > 1) notes.push([`This is model ${now.tried} on these rows. The more one tries, the better the best one looks by chance.`, now.tried > 5]);
  if (about.splits < 10) notes.push([`${about.splits} splits are few, so the intervals are wide.${data.kind === "table" && about.rows > MANY_ROWS ? " More rounds take longer with so many rows." : ""}`]);
  if (!test.tuned) notes.push(["The others were taken as they come. With a few values tried some of them can be much better.", true]);
  if (data.kind === "made" && !about.classes && data.noise && !data.growth && !data.outliers) notes.push([`The noise in the data is ${short(data.noise, 3)}. On average no model can get below that.`]);
  if (data.kind === "table" && test.hold === "random") notes.push(["If the rows follow each other in time, hold back the last ones. Otherwise the future helps to foretell the past."]);
  return notes;
}

// ---- The details below

function drawRecord() {
  if (!state.run?.done) return;
  if (!$("panel-splits").hidden) drawSplits();
  if (!$("panel-places").hidden) drawPlaces();
  if (!$("panel-missed").hidden) showMissed();
  if (!$("panel-all").hidden) showAll();
}

/** A bar for every split: how much higher the error of the other model is, on the same rows. */
function drawSplits() {
  const { run: { models: [own] }, about } = state, rival = other(), svg = $("split-bars"), W = svg.clientWidth, H = svg.clientHeight;
  if (!rival || !W) return svg.replaceChildren();
  const far = rival.errors.map((e, k) => (e === null || own.errors[k] === null ? null : e - own.errors[k])), { against } = rival, all = [0, ...far.filter((v) => v !== null), ...(against ? [against.low, against.high] : [])];
  $("splits-text").textContent = `Error of ${lower(rival.label)} minus yours, on the same rows. Above 0 yours is better.`;
  const high = Math.max(...all), low = Math.min(...all), left = 62, end = against ? 150 : 8, top = 8, y = (v) => top + ((high - v) / (high - low || 1)) * (H - 2 * top), wide = (W - left - end) / about.splits, gap = Math.min(4, wide / 6);
  const text = (x, at, words, anchor = "start", kind = null) => drawing("text", { x, y: at, "text-anchor": anchor, class: kind }, words), signs = [high, 0, low].filter((v, i, list) => list.every((o, j) => j >= i || Math.abs(y(o) - y(v)) > 13));
  svg.replaceChildren(
    ...signs.map((v) => text(left - 8, y(v) + 4, figure(v), "end")), drawing("line", { class: "rule", x1: left, x2: W, y1: y(0), y2: y(0) }),
    ...far.map((v, k) => (v === null ? "" : drawing("rect", { x: left + k * wide + gap, width: Math.max(wide - 2 * gap, 1), y: Math.min(y(0), y(v)), height: Math.max(Math.abs(y(v) - y(0)), 1), style: `fill:${v > 0 ? OWN : OTHER}` }))),
    ...(against ? [drawing("path", { class: "bar", d: `M${W - end + 16} ${y(against.high)}v${y(against.low) - y(against.high)}m-5 0h10M${W - end + 11} ${y(against.high)}h10` }), drawing("circle", { cx: W - end + 16, cy: y(against.mean), r: 4 }), text(W - end + 28, y(against.mean) - 3, "mean, and its"), text(W - end + 28, y(against.mean) + 12, "95 % interval")] : []));
}

/** The error of both over the values of one column, in parts with equally many rows. */
function drawPlaces() {
  const { run: { models: [own], times }, about } = state, rival = other(), names = Object.keys(about.columns);
  if ($("place-column").options.length !== names.length || $("place-column").value !== state.column) $("place-column").replaceChildren(...names.map((name) => element("option", { value: name, selected: name === state.column }, name)));
  const xs = about.columns[state.column], rows = xs.map((_, i) => i).filter((i) => times[i]).sort((a, b) => xs[a] - xs[b]), count = Math.max(1, Math.min(PLACES, Math.floor(rows.length / 8)));
  const line = (model, color) => ({ name: model.label, color, points: Array.from({ length: count }, (_, p) => {
    const some = rows.slice(Math.round((p * rows.length) / count), Math.round(((p + 1) * rows.length) / count)), middle = some.reduce((sum, i) => sum + model.square[i] / times[i], 0) / some.length;
    return [some.reduce((sum, i) => sum + xs[i], 0) / some.length, about.classes ? middle : Math.sqrt(middle)];
  }).filter(([x], i, list) => !i || x > list[i - 1][0]) });
  const lines = [...(rival && !rival.failed ? [line(rival, OTHER)] : []), ...(own.failed ? [] : [line(own, OWN)])];
  $("place-keys").replaceChildren(...[[OWN, own.label], ...(rival ? [[OTHER, rival.label]] : [])].map(([color, text]) => element("span", { style: `--run:${color}` }, element("i"), text)));
  if (lines.length) plot($("places-plot"), { x: { title: state.column }, y: { title: about.classes ? "Share wrong" : "Error", range: [0, 1.08 * Math.max(...lines.flatMap(({ points }) => points.map(([, v]) => v)), 1e-9)] }, lines, dots: lines.map(({ color, points }) => ({ color, radius: 2.5, points, above: true })) });
}

/** The rows your model is furthest off, with what both have said on average. */
function showMissed() {
  const { run: { models: [own], times }, about } = state, rival = other(), names = Object.keys(about.columns).slice(0, 6);
  const rows = about.y.map((_, i) => i).filter((i) => times[i]).sort((a, b) => own.square[b] / times[b] - own.square[a] / times[a]).slice(0, SHOWN);
  const says = (model, i) => (model.failed ? "–" : short(about.y[i] + model.said[i] / times[i], 4));
  $("missed").replaceChildren(
    element("thead", {}, element("tr", {}, ...["Row", ...names, "y", own.label, ...(rival ? [rival.label] : [])].map((name) => element("th", {}, name)))),
    element("tbody", {}, ...(own.failed ? [] : rows).map((i) => element("tr", {}, ...[i + 1, ...names.map((name) => short(about.columns[name][i], 4)), short(about.y[i], 4), says(own, i), ...(rival ? [says(rival, i)] : [])].map((text) => element("td", {}, String(text)))))));
}

/** The settings a model has taken in most of the splits, as text. */
const usualOf = ({ settings }) => [...settings].reduce((best, one) => (one[1] > best[1] ? one : best), ["{}", 0])[0];
const settingsOf = (model) => Object.entries(JSON.parse(usualOf(model))).map(([name, value]) => `${name} ${value ?? "none"}`).join(", ") || "–";

function showAll() {
  const { run: { models } } = state;
  const row = (one) => [one.label, figure(mean(one.errors)), figure(one.spread), ...(one.against ? [figure(one.against.mean), `${figure(one.against.low)} to ${figure(one.against.high)}`, one.against.wins] : ["–", "–", "–"]), settingsOf(one), `${one.seconds.toFixed(1)} s`];
  $("all-numbers").replaceChildren(
    element("thead", {}, element("tr", {}, ...["Model", "Error", "Spread", "Minus yours", "95 % interval", "Yours better in", "Setting chosen most", "Time"].map((name) => element("th", {}, name)))),
    element("tbody", {}, ...models.map((one) => element("tr", {}, ...row(one).map((text) => element("td", {}, String(text)))))));
}
