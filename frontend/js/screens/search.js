import { ApiError } from "../core/api.js";
import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { planOfExperiment } from "../playground/journal.js";

const TEST = { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: false }, TRIALS = [12, 24, 48, 96], PRIMES = [2, 3, 5, 7, 11, 13, 17, 19];
const color = (name) => `rgb(${cssColor(name)})`, words = (name) => name.replaceAll("_", " ");
/** Settings of the training that are no part of the algorithm. */
const ALSO = [
  { name: "l2", label: "L2 penalty", low: 1e-6, high: 1, of: (plan) => plan.l2 }, { name: "l1", label: "L1 penalty", low: 1e-6, high: 1, of: (plan) => plan.l1 },
  { name: "clip", label: "Gradient clipping", low: 0.01, high: 100, of: (plan) => plan.clip }, { name: "batch", label: "Batch size", low: 8, high: 256, whole: true, of: (plan) => plan.batch }, { name: "steps", label: "Steps", low: 20, high: 1000, whole: true, of: (plan) => plan.steps },
];
/** The ranges that are worth a search by themselves. */
const USUAL = { learning_rate: [1e-4, 1], beta1: [0.5, 0.99], beta2: [0.9, 0.9999], momentum: [0.1, 0.99], weight_decay: [1e-6, 0.1] };

/** Values that fill the ranges evenly, whatever their number is. The seed moves all of them, so the same seed gives the same trials. */
export function candidates(ranges, count, seed) {
  let state = (seed + 1) * 0x9e3779b9;
  const random = () => { state |= 0; state = (state + 0x6d2b79f5) | 0; let t = Math.imul(state ^ (state >>> 15), 1 | state); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const shifts = ranges.map(random), halton = (k, base) => { let part = 1, sum = 0; for (let n = k; n > 0; n = Math.floor(n / base)) { part /= base; sum += part * (n % base); } return sum; };
  return Array.from({ length: count }, (_, k) => Object.fromEntries(ranges.map(({ name, low, high, whole, log }, i) => {
    const u = (halton(k + 1, PRIMES[i]) + shifts[i]) % 1, v = log ? low * (high / low) ** u : low + (high - low) * u;
    // Rounding must not lead out of the range.
    return [name, Math.min(high, Math.max(low, whole ? Math.round(v) : Number(v.toPrecision(3))))];
  })));
}

const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
/** The mean of the folds and how sure it is. A fold without a number makes the trial useless.
 * The folds learn from the same rows, so they are more alike than independent ones: the correction of Nadeau and Bengio (2003). */
export function judged(errors) {
  if (errors.some((v) => v === null)) return { mean: Infinity, off: Infinity };
  const middle = mean(errors), count = errors.length, rest = Math.max(1, count - 1);
  return { mean: middle, off: Math.sqrt((errors.reduce((sum, v) => sum + (v - middle) ** 2, 0) / rest) * (1 / count + 1 / rest)) };
}

/** Other hyperparameters for the same model, cost and data, judged on validation folds. */
export const search = {
  name: "search", title: "Hyperparameter search", uses: "data, model, cost", group: "Validation", about: "Trains your model with many sets of hyperparameters and measures each on five validation folds. The test rows take no part.", takes: ["table", "model", "target"],
  open(host, desk) {
    const form = element("div", { class: "asked" }), canvas = element("canvas", { role: "img", "aria-label": "Validation error of every trial" }), foot = element("div", { class: "found" }), box = element("div", { class: "search" }, form, element("div", { class: "drawn" }, canvas), foot);
    host.append(box);
    let board, ranges = [], run = null, sign = "", chosen = null, count = 24, seed = 0;

    /** Everything a trial depends on besides what is searched. */
    function ground(on) {
      const { l1, l2, clip, batch, steps, walkers: [{ algorithm, settings }], ...rest } = planOfExperiment(desk.does.plan()), all = { l1, l2, clip, batch, steps, ...settings };
      return JSON.stringify([rest, algorithm, Object.entries(all).filter(([name, v]) => v !== undefined && !on.some((one) => one.name === name)).sort(([a], [b]) => (a < b ? -1 : 1))]);
    }

    /** What can be searched for the algorithm that trains the model, with its range. */
    function rangesOf() {
      const plan = desk.does.plan(), [walker] = plan.walkers, { hyperparameters } = desk.does.algorithm(walker.algorithm);
      const own = hyperparameters.filter(({ low, high, only, name }) => typeof low === "number" && high > low && name !== "seed" && (!only || walker.settings[only[0]] === only[1])).map(({ name, label, low, high, whole }) => {
        const [from, to] = USUAL[name] ?? [low, high];
        return { name, label: label ?? words(name), low: Math.max(from, low), high: Math.min(to, high), whole, walker: true, now: walker.settings[name] };
      });
      return [...own, ...ALSO.filter(({ name }) => !["clip", "batch"].includes(name) || (hyperparameters.some(({ name: one }) => one === "learning_rate") && !(name === "batch" && hyperparameters.some(({ name: one }) => one === "batch_size")))).map(({ of, ...one }) => ({ ...one, now: of(plan) }))].map((one) => ({ ...one, log: one.low > 0 && one.high / one.low >= 50, on: false }));
    }

    const body = (values) => {
      const plan = desk.does.plan(), [walker] = plan.walkers, also = Object.fromEntries(ALSO.filter(({ name }) => name in values).map(({ name }) => [name, values[name]]));
      return { ...also, walkers: [{ ...walker, settings: { ...walker.settings, ...Object.fromEntries(Object.entries(values).filter(([name]) => !(name in also))) } }] };
    };

    async function begin() {
      const on = ranges.filter((one) => one.on), mine = run = { on, count, seed, trials: [], over: false, ground: ground(on) };
      if (!on.length) { run = null; return desk.say("choose at least one hyperparameter"); }
      chosen = null;
      draw();
      // The settings of now come first, so there is something to beat.
      for (const values of [Object.fromEntries(on.map(({ name, now }) => [name, now])), ...candidates(on, count, seed)]) {
        let told;
        try { told = await desk.ask("search_trial", { test: TEST, ...body(values) }); } catch (error) { if (!(error instanceof ApiError)) throw error; told = { errors: [null], classes: false }; mine.wrong = error.message; mine.gone = !error.status; }
        if (run !== mine || mine.over) return;
        // What the settings of now cannot do, or a backend that is gone, will not be better at the next trial.
        if (mine.wrong && (!mine.trials.length || mine.gone)) { mine.over = true; draw(); return desk.say(mine.wrong); }
        mine.trials.push({ values, ...judged(told.errors), errors: told.errors });
        mine.classes = told.classes;
        draw();
      }
      mine.over = true;
      draw();
    }

    const bestOf = ({ trials }) => trials.reduce((best, one) => (one.mean < best.mean ? one : best));
    const told = ({ values }) => Object.entries(values).map(([name, v]) => `${ranges.find((one) => one.name === name)?.label ?? name} ${short(v, 3)}`).join(", ");

    function use() {
      const one = chosen ?? bestOf(run), { trials, classes } = run;
      desk.does.search({ ...body(one.values), label: `search, ${trials.length - 1} trials`, searched: { trials: trials.length - 1, folds: TEST.folds, error: one.mean, off: one.off, unit: classes ? "share misclassified" : "RMSE" } });
    }

    function ask() {
      const working = run && !run.over, number = (one, which) => element("input", { type: "number", step: "any", value: one[which], "aria-label": `${which === "low" ? "Lowest" : "Highest"} ${one.label}`, disabled: !!working, onchange: ({ target }) => { const v = one.whole ? Math.round(Number(target.value)) : Number(target.value); if (Number.isFinite(v) && (which === "low" ? v < one.high : v > one.low)) { one[which] = v; one.log = one.low > 0 && one.high / one.low >= 50; } target.value = one[which]; } });
      form.replaceChildren(...ranges.map((one) => element("div", { class: `range${one.on ? " on" : ""}` }, element("label", {}, element("input", { type: "checkbox", checked: one.on, disabled: !!working || (!one.on && ranges.filter(({ on }) => on).length >= PRIMES.length), onchange: () => { one.on = !one.on; ask(); } }), one.label), ...(one.on ? [number(one, "low"), element("span", {}, "to"), number(one, "high"), element("small", {}, one.log ? "log" : "")] : [element("small", {}, `now ${short(one.now ?? 0, 3)}`)]))),
        element("div", { class: "go" }, element("label", {}, "Trials", element("select", { disabled: !!working, onchange: ({ target }) => { count = Number(target.value); ask(); } }, ...TRIALS.map((n) => element("option", { value: n, selected: n === count }, String(n))))),
          element("label", {}, "Seed", element("input", { type: "number", min: 0, step: 1, value: seed, disabled: !!working, onchange: ({ target }) => { seed = Math.max(0, Math.floor(Number(target.value) || 0)); } })),
          element("button", { type: "button", class: "start", onclick: () => { if (working) { run.over = true; draw(); } else begin(); } }, working ? "Stop" : `Run ${count} trials`)));
    }

    function draw() {
      ask();
      foot.replaceChildren();
      const { pen, width, height } = prepare(canvas);
      if (!run?.trials.length) return desk.say(run ? "training" : run === null ? "" : "");
      const good = run.trials.filter((one) => Number.isFinite(one.mean)), unit = run.classes ? "share misclassified" : "RMSE";
      if (!good.length) return desk.say(run.wrong ?? "no trial gave a finite error");
      const best = bestOf(run), marked = chosen ?? best, [before] = run.trials, sorted = good.map((one) => one.mean).sort((a, b) => a - b), low = sorted[0], most = Math.max(sorted[Math.floor(0.85 * (sorted.length - 1))], low * 1.2 + 1e-12), across = run.on.length, left = 48, gap = 16, wide = (width - left - gap * across) / across;
      pen.font = "12px Barlow, system-ui, sans-serif";
      const y = (v) => 24 + (height - 62) * (1 - (Math.min(v, most) - low) / (most - low || 1));
      pen.fillStyle = color("--soft"); pen.textAlign = "right";
      for (const v of [low, (low + most) / 2, most]) pen.fillText(short(v, 3), left - 8, y(v) + 4);
      canvas.at = [];
      run.on.forEach((one, k) => {
        const from = left + k * (wide + gap), x = (v) => from + 6 + (wide - 12) * (one.log ? Math.log(Math.max(v, one.low) / one.low) / Math.log(one.high / one.low) : (v - one.low) / (one.high - one.low || 1)), inside = (v) => Math.min(Math.max(x(v), from), from + wide);
        pen.strokeStyle = color("--grid"); pen.lineWidth = 1;
        for (const v of [low, (low + most) / 2, most]) { pen.beginPath(); pen.moveTo(from, y(v)); pen.lineTo(from + wide, y(v)); pen.stroke(); }
        pen.fillStyle = color("--ink"); pen.textAlign = "left"; pen.fillText(one.label, from, 13);
        pen.fillStyle = color("--soft"); pen.fillText(short(one.low, 2), from, height - 8); pen.textAlign = "right"; pen.fillText(short(one.high, 2), from + wide, height - 8);
        for (const trial of run.trials) {
          const spot = [inside(trial.values[one.name]), Number.isFinite(trial.mean) ? y(trial.mean) : 20], top = trial === marked, first = trial === before;
          canvas.at.push([...spot, trial]);
          pen.globalAlpha = top || first ? 1 : 0.55;
          pen.strokeStyle = pen.fillStyle = color(top ? "--run-2" : first ? "--ink" : "--soft");
          if (top && Number.isFinite(trial.off)) { pen.beginPath(); pen.moveTo(spot[0], y(trial.mean - trial.off)); pen.lineTo(spot[0], y(trial.mean + trial.off)); pen.stroke(); }
          pen.beginPath(); pen.arc(...spot, top ? 5 : 3.5, 0, 7);
          if (Number.isFinite(trial.mean) && trial.mean <= most) pen.fill(); else pen.stroke();
        }
        pen.globalAlpha = 1;
      });
      const done = run.trials.length - 1;
      desk.say(`${unit} on ${TEST.folds} validation folds, ${done} of ${run.count} trials`);
      const gain = before.mean - marked.mean;
      foot.replaceChildren(element("p", {}, element("b", {}, `${marked === best ? "Lowest" : "Selected"}: ${short(marked.mean, 4)} ± ${short(marked.off, 2)}`), ` with ${told(marked)}. Now: ${short(before.mean, 4)} ± ${short(before.off, 2)}.${marked !== before && gain < marked.off ? " The folds cannot tell this difference from chance." : ""}`),
        element("p", { class: "fine" }, `The lowest of ${done + 1} results is a little too good by chance. The test rows, used once in Cross-validation, say how good it is.`),
        ...(marked === before ? [] : [element("button", { type: "button", onclick: use }, "Use these values")]));
    }

    canvas.addEventListener("click", ({ offsetX, offsetY }) => {
      const [near] = (canvas.at ?? []).map(([x, y, trial]) => [Math.hypot(x - offsetX, y - offsetY), trial]).sort(([a], [b]) => a - b);
      if (near?.[0] < 14) { chosen = near[1]; draw(); }
    });
    return { show(now) {
      // Another model or other data make the trials of before useless. Other hyperparameters do not.
      const plan = desk.does.plan(), { walkers: [{ algorithm }], formula, loss, equations } = plan, next = JSON.stringify([algorithm, formula, loss, equations]);
      if (next !== sign || now.table !== board?.table) { if (run) run.over = true; run = null; chosen = null; sign = next; ranges = rangesOf(); for (const one of ranges) one.on = ["learning_rate", "l2"].includes(one.name) || (!ranges.some(({ name }) => name === "learning_rate") && one === ranges[0] && one.name !== "memory"); } else for (const one of ranges) one.now = rangesOf().find(({ name }) => name === one.name)?.now;
      // What is changed meanwhile ends a search. What it has found holds only as long as all that was not searched stays as it was.
      if (run && !run.over && now.model !== board?.model) run.over = true;
      if (run && run.ground !== ground(run.on)) { run = null; chosen = null; }
      board = now;
      draw();
    }, close() { if (run) run.over = true; } };
  },
};
