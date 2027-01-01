// What a network says at every place while it learns to tell two classes apart. First the recorded run of the backend plays, and the page calculates
// it again behind it. Another setting trains it from the same beginning, and another point lets it go on from the moment that is seen.
import { showCourse } from "../../core/course.js";
import { element, short } from "../../core/format.js";
import { bytes, calm } from "../../core/page.js";
import { begin, first, lossOf, Net, Run, sigmoid } from "../live/network.js";
import { axes, field, flat, hills, ink, over, rgb, unpacked } from "../picture.js";

const REACH = 1.45;
const TALL = { name: "p", marks: [[0, "0"], [0.5, "0.5"], [1, "1"]] };
const EARLY = 1.6; // most of it happens in the first epochs, so these have more of the time
const SLICE = 7, QUIET = 4; // ms of training between two pictures, and while the recorded run plays
const MORE = 120, PACE = 0.09; // epochs after a change of the points, and how many of them in a ms, so that one sees the boundary give way
const KEPT = 12; // runs that Undo finds again without training them
const CLASSES = ["blue", "orange"], WHAT = "the share of new points on the wrong side";

export const hold = { up: "z", height: "Height: probability of the orange class" };

const low = (n) => String(n).replace(/\d/g, (one) => "₀₁₂₃₄₅₆₇₈₉"[one]), high = (n) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[n];
const digits = (v) => short(v, 3), signed = (v) => (v < 0 ? `(${digits(v)})` : digits(v));
const added = (v) => (v < 0 ? `− ${digits(-v)}` : `+ ${digits(v)}`);

export default async function network({ frame, data, chosen, redraw, renew = redraw, view }) {
  const [all, draws] = await Promise.all([data("network"), data("draws")]), sheet = flat(frame, redraw, view), slide = frame.parentElement, bar = document.getElementById("time");
  const start = { ...draws, normals: new Float64Array(bytes(draws.normals).buffer) };
  const homes = {}, runs = new Map();
  let name = chosen(), values, run, before = null, picked, room = null, lit = null, part = 0, time = 0, kind = 1, now = null, changed = -Infinity, held = [], hand = false;

  // ---- The runs

  const planOf = ({ rate, neurons, penalty }) => { const { sizes, batch } = all[name]; return { sizes: [2, ...sizes.slice(1, -1).map(() => neurons), 1], rate, penalty, batch }; };
  const flatOf = (rows) => ({ x: Float64Array.from(rows.flatMap(([a, b]) => [a, b])), y: Uint8Array.from(rows, ([, , one]) => one) });
  function home() {
    const { x, y, sizes, rate, epochs, path, loss, valid, right, new: fresh, batch } = all[name], exact = (v) => Math.round(v * 1000) / 1000;
    return (homes[name] ??= named(new Run({
      plan: { sizes, rate, penalty: 0, batch }, points: flatOf(x.map(([a, b], n) => [a, b, y[n]])), fresh: { x: Float64Array.from(unpacked(fresh.x), exact), y: Uint8Array.from(fresh.y) },
      states: [first(begin(new Net(sizes), start))], goal: epochs.at(-1), scores: { epochs, loss, valid, right }, recorded: { epochs, path: unpacked(path) },
    })));
  }
  function named(one) {
    one.id = named.count = (named.count ?? 0) + 1;
    runs.set(one.id, one);
    for (const [id, old] of runs) if (runs.size > KEPT && old !== one && !Object.values(homes).includes(old)) runs.delete(id);
    return one;
  }
  /** The points from the first weights on. */
  function trained(points = run.points) {
    const plan = planOf(values), { fresh, goal } = home();
    return named(new Run({ plan, points, fresh, states: [first(begin(new Net(plan.sizes), start))], goal }));
  }
  function choose(one) {
    name = one;
    run = home();
    before = null;
    held = [];
    values = { rate: run.plan.rate, neurons: run.plan.sizes[1], penalty: 0 };
    // The hardest of its points at the end
    const { points: { x, y }, net } = run, w = run.weights(run.goal, new Float64Array(net.count)), losses = Array.from(y, (kind, k) => lossOf(net.logit(w, x[2 * k], x[2 * k + 1]), kind));
    picked = losses.indexOf(Math.max(...losses));
  }
  /** In the chart the run before stays: the one that stood there when somebody began to change something. */
  function follow(next) {
    const moment = performance.now();
    if (moment - changed > 400) before = run;
    changed = moment;
    run = next;
  }
  const epochAt = (one) => Math.min(run.goal * one ** EARLY, run.reach);

  // ---- The training goes on between two pictures, and only while the slide is seen.

  let waiting = 0, told = 0, pace = null;
  const go = () => { waiting ||= requestAnimationFrame(work); };
  function work(ms) {
    waiting = 0;
    if (slide.inert || run.done) return;
    const quiet = !!run.recorded;
    run.grow(performance.now() + (quiet ? QUIET : SLICE), pace && !calm() ? pace.epoch + Math.ceil(Math.max(ms - pace.since, 0) * PACE) : Infinity);
    if (run.done) slide.dataset.trained = ""; else go();
    if (quiet) return;
    if (run.done || ms - told > 110) { told = ms; renew(); } else if (!calm() || hand) redraw();
  }
  /** From here on it learns other points. What goes on is the moment that is seen, and what came after it is gone. */
  function branch(points) {
    follow(named(run.branch(time, points, MORE)));
    pace = { epoch: run.last, since: performance.now() };
    stand();
    go();
  }
  /** Stands at the newest epoch. The deck has no word for that without playing, so its bar is moved. */
  function stand() {
    if (slide.inert || part === 1) return;
    bar.value = bar.max;
    bar.dispatchEvent(new Event("input"));
  }
  const without = ({ x, y }, k) => ({ x: x.filter((_, n) => n >> 1 !== k), y: y.filter((_, n) => n !== k) });

  // ---- The picture

  const placeOf = (x, y) => (room?.flat ? [(x - room.middle[0]) / room.scale, (room.middle[1] - y) / room.scale] : null);
  const within = ([a, b]) => a >= room.range.x[0] && a <= room.range.x[1] && b >= room.range.y[0] && b <= room.range.y[1];
  function under(x, y, near) {
    if (!room?.flat) return -1;
    const { x: places, y: kinds } = run.points;
    let best = -1, least = near;
    for (let k = 0; k < kinds.length; k++) { const far = Math.hypot(room.px(places[2 * k]) - x, room.py(places[2 * k + 1]) - y); if (far < least) { least = far; best = k; } }
    return best;
  }
  function at(moment) {
    part = moment;
    const { net, points: { x, y } } = run;
    if (now?.length !== net.count) now = new Float64Array(net.count);
    time = epochAt(part);
    run.weights(time, now);
    const one = rgb("--run-1"), two = rgb("--run-2"), { pen, wide, high } = sheet;
    room = axes(sheet, { x: REACH, names: ["x₁", "x₂"], tall: TALL });
    const { px, py, middle, scale, bold, frame: close } = room;
    // Either the answer of the network, or that of the one neuron that somebody points at
    const answer = lit ? (a, b) => { net.logit(now, a, b, lit.layer); return net.held[lit.layer][lit.neuron]; } : (a, b) => Math.tanh(net.logit(now, a, b) / 2);
    const dot = (u, v, k) => {
      pen.lineWidth = 1.4; pen.strokeStyle = ink("--stage"); pen.fillStyle = ink(y[k] ? "--run-2" : "--run-1"); pen.beginPath(); pen.arc(u, v, 4 * bold, 0, 7); pen.fill(); pen.stroke();
      if (k === picked) { pen.lineWidth = 1.8; pen.strokeStyle = ink("--ink"); pen.beginPath(); pen.arc(u, v, 8.5 * bold, 0, 7); pen.stroke(); }
    };
    sheet.clear();
    if (!room.flat) {
      // Every place as high as the probability that the network gives the orange class there, and every point on top of it.
      const stage = rgb("--stage"), chance = (a, b) => sigmoid(net.logit(now, a, b));
      close();
      hills(sheet, room, wide > 620 ? [104, 80] : [56, 50], (a, b) => { const p = chance(a, b), sure = lit ? answer(a, b) : 2 * p - 1; return [p, over(sure > 0 ? two : one, stage, 0.12 + 0.62 * Math.abs(sure) ** 0.8)]; },
        Array.from(y, (_, k) => ({ x: x[2 * k], y: x[2 * k + 1], draw: () => { const [u, v] = room.at(x[2 * k], x[2 * k + 1], chance(x[2 * k], x[2 * k + 1])); dot(u, v - 2, k); } })));
    } else {
      field(sheet, { middle, scale, step: wide * high > 4e5 ? 10 : 8, soft: true }, (a, b, to, n) => {
        const sure = answer(a, b), [r, g, blue] = sure > 0 ? two : one;
        to[n] = r; to[n + 1] = g; to[n + 2] = blue; to[n + 3] = 150 * Math.abs(sure) ** 0.8;
      });
      for (let k = 0; k < y.length; k++) dot(px(x[2 * k]), py(x[2 * k + 1]), k);
      if (picked < y.length) dot(px(x[2 * picked]), py(x[2 * picked + 1]), picked);
      close();
    }
    pick.hidden = !room.flat;
    grown();
    if (!run.done) go();
  }
  /** While a run still grows, the rest of the bar stays empty. */
  function grown() {
    if (slide.inert || run.reach === run.goal) return;
    const seen = [];
    for (let k = 0; k <= 96; k++) { const epoch = run.goal * (k / 96) ** EARLY; if (epoch > run.reach) break; seen.push(1 - run.scores.right[run.scoreAt(epoch)]); }
    showCourse(bar, [seen], { what: WHAT, places: 97, ruler: false });
  }

  // ---- The calculation: the chosen point on its way through the network, along the neurons that count most for it

  /** The strongest ones. Those that are shown already stay until another one is clearly stronger, so the lines do not jump. */
  function strongest(layer, strengths, count) {
    const last = held[layer] ?? [], found = Array.from(strengths, (v, k) => [k, Math.abs(v) * (last.includes(k) ? 1.5 : 1)]).sort((a, b) => b[1] - a[1]).slice(0, count).map(([k]) => k);
    return (held[layer] = found.sort((a, b) => a - b));
  }
  function sum() {
    const { net, points: { x, y: kinds } } = run, { layers, held: given } = net, y = kinds[picked], a = x[2 * picked], b = x[2 * picked + 1];
    if (y === undefined || !now) return [];
    const z = net.logit(now, a, b), end = layers.length - 1, deep = end > 1, lines = [], { into, weights, shifts } = layers[end], parts = Array.from({ length: into }, (_, j) => now[weights + j] * given[end][j]);
    const of = (layer, j, i) => now[layers[layer].weights + i * layers[layer].out + j], shift = (layer, j) => now[layers[layer].shifts + j];
    const tops = strongest(end, parts, deep ? 1 : 2), firsts = deep ? strongest(1, Array.from({ length: layers[0].out }, (_, i) => given[1][i] * of(1, tops[0], i)), 1) : tops, others = (v, count) => (count > 0 ? ` ${added(v)} from ${count} more` : "");
    for (const j of firsts) lines.push({ key: `1:${j}`, text: `h${deep ? high(1) : ""}${low(j + 1)} = tanh(w₁ x₁ + w₂ x₂ + b)`, numbers: `tanh(${digits(of(0, j, 0))} · ${signed(a)} ${added(of(0, j, 1))} · ${signed(b)} ${added(shift(0, j))})`, value: given[1][j] });
    if (deep) for (const j of tops) {
      const [i] = firsts, mine = of(1, j, i) * given[1][i], sum = Array.from({ length: layers[1].into }, (_, n) => of(1, j, n) * given[1][n]).reduce((sum, v) => sum + v, 0);
      lines.push({ key: `2:${j}`, text: `h²${low(j + 1)} = tanh(Σ wᵢ h¹ᵢ + b)`, numbers: `tanh(${digits(of(1, j, i))} · ${signed(given[1][i])}${others(sum - mine, layers[1].into - 1)} ${added(shift(1, j))})`, value: given[2][j] });
    }
    const rest = parts.reduce((sum, v, j) => (tops.includes(j) ? sum : sum + v), 0);
    lines.push({ key: "z", text: `z = Σ vⱼ h${deep ? high(2) : ""}ⱼ + c`, numbers: `${tops.map((j, n) => `${n ? added(now[weights + j]) : digits(now[weights + j])} · ${signed(given[end][j])}`).join(" ")}${others(rest, into - tops.length)} ${added(now[shifts])}`, value: z });
    lines.push({ key: "p", text: "p = 1 / (1 + e⁻ᶻ)", numbers: `The probability of ${CLASSES[1]}, and this point is ${CLASSES[y]}`, value: sigmoid(z) });
    lines.push({ key: "L", text: y ? "L = −ln p" : "L = −ln(1 − p)", numbers: `The mean of all ${kinds.length} points is ${digits(run.scores.loss[run.scoreAt(time)])}`, value: lossOf(z, y) });
    return lines;
  }

  // ---- The chart, and what stands below

  /** A score for every epoch, and nothing where none was calculated. */
  const spread = (one, what, length) => { const list = new Array(length).fill(NaN); one.scores.epochs.forEach((epoch, k) => { if (epoch < length) list[epoch] = one.scores[what][k]; }); return list; };
  function chart() {
    const length = run.goal + 1;
    return { title: "Loss", across: "Epoch", log: true, lines: [
      ...(before && before !== run ? [{ name: "Before", color: "--soft", values: spread(before, "loss", length), before: true }] : []),
      { name: "Training", color: "--ink", values: spread(run, "loss", length) }, { name: "New points", color: "--run-3", values: spread(run, "valid", length) },
    ] };
  }
  /** What the numbers say about a run that does not go well. */
  function trouble() {
    const { scores: { epochs, loss, right }, gone, last } = run, n = run.scoreAt(time);
    if (gone && time >= last) return `, diverged at epoch ${last + 1}`;
    const seen = loss.slice(0, n + 1), least = seen.indexOf(Math.min(...seen));
    if (run.cut === null && loss[n] > 1.3 * loss[least] + 0.01 && epochs[n] - epochs[least] >= 5) return `, loss above that of epoch ${epochs[least]}`;
    const earlier = loss[run.scoreAt(epochs[n] * 0.75)];
    return right[n] < 0.9 && epochs[n] >= 0.9 * run.goal && earlier - loss[n] < 0.03 * earlier ? ", the loss no longer falls" : "";
  }

  // ---- The class of a new point

  const keys = CLASSES.map((word, k) => element("button", { type: "button", "aria-label": `New points are ${word}`, title: `New points are ${word}`, style: "display: grid; place-items: center; width: 38px; height: 32px; padding: 0; border: 0; border-radius: 0; pointer-events: auto", onclick: () => colour(k) },
    element("i", { "aria-hidden": "true", style: `width: 11px; height: 11px; border-radius: 50%; background: var(--run-${k + 1})` })));
  function colour(k) { kind = k; keys.forEach((one, n) => { one.setAttribute("aria-pressed", n === k); one.style.background = `var(${n === k ? "--part-of" : "--band"})`; }); }
  const pick = element("div", { role: "group", "aria-label": "Class of a new point", style: "grid-row: 1; grid-column: -2; z-index: 3; align-self: end; justify-self: start; margin: 0 0 44px 60px; pointer-events: none" }, element("div", { style: "display: flex; gap: 1px" }, ...keys));
  colour(kind);
  frame.after(pick);

  choose(name);
  return {
    seconds: 8, hint: "Drag a point, or click to add one.", choose, at, sum, chart,
    get steps() { return run.goal; }, stepOf: epochAt, partOf: (k) => (k / run.goal) ** (1 / EARLY),
    get knobs() {
      return [
        { name: "rate", label: "Learning rate η", low: 0.0003, high: 3, fine: true, value: values.rate },
        { name: "neurons", label: run.plan.sizes.length > 3 ? "Neurons per layer" : "Neurons", low: 1, high: 16, whole: true, value: values.neurons },
        { name: "penalty", label: "Penalty λ (L2)", low: 0, high: 0.1, fine: true, value: values.penalty },
      ];
    },
    set(knob, value) {
      values = { ...values, [knob]: value };
      held = [];
      lit = pace = null;
      follow(trained());
      go();
    },
    course: () => ({ what: WHAT, rows: [(one) => 1 - run.scores.right[run.scoreAt(run.goal * one ** EARLY)]] }),
    told: () => `Epoch ${Math.round(time)}, ${(100 * run.scores.right[run.scoreAt(time)]).toFixed(1)} % right${trouble()}`,
    lit(key) { const [layer, neuron] = (key ?? "").split(":").map(Number); lit = neuron >= 0 ? { layer, neuron } : null; redraw(); },

    // ---- The hand
    grab(x, y, near = 14) {
      const k = under(x, y, near);
      if (k < 0) return null;
      let mine = null;
      return {
        move(a, b) {
          const to = placeOf(a, b);
          if (!to) return;
          if (!mine) { mine = { x: run.points.x.slice(), y: run.points.y }; picked = k; held = []; hand = true; branch(mine); }
          mine.x.set(to, 2 * k);
          run.goal = Math.max(run.goal, run.last + MORE);
          go();
        },
        drop() {
          hand = false;
          // Whoever pulls a point out of the picture takes it away.
          if (mine && !within([mine.x[2 * k], mine.x[2 * k + 1]]) && mine.y.length > 1) { run.points = without(mine, k); picked = 0; }
          renew();
        },
      };
    },
    click(x, y) {
      const k = under(x, y, 16), to = placeOf(x, y), { points } = run;
      held = [];
      if (k >= 0) { picked = k; return renew(); }
      if (!to || !within(to)) return;
      picked = points.y.length;
      branch({ x: Float64Array.from([...points.x, ...to]), y: Uint8Array.from([...points.y, kind]) });
      renew();
    },

    state: () => ({ ...values, picked, run: run.id, points: run.points === homes[name]?.points ? null : Array.from(run.points.y, (y, k) => [...[run.points.x[2 * k], run.points.x[2 * k + 1]].map((v) => Number(v.toFixed(3))), y]) }),
    restore({ run: id, picked: row, points, ...rest }) {
      before = run;
      values = rest;
      held = [];
      pace = null;
      picked = row;
      run = runs.get(id) ?? trained(points ? flatOf(points) : home().points);
      go();
    },
  };
}
