// What the screens of the introduction show. They are drawn as in the lab, from numbers the backend of the lab has calculated.
import { drawing, element, short } from "../core/format.js";
import { floats } from "../core/page.js";
import { plot } from "../core/plot.js";
import { onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";

const $ = (id) => document.getElementById(id), REACH = 3.1;
const ADAM = "--way-1", SWARM = "--way-2", TRAIN = "--way-1", VALIDATION = "--run-2", TEST = "--run-1";
const color = (name) => `var(${name})`;

export const MODELS = {
  sine: { names: ["a", "b"], predict: ([a, b], x) => a * Math.sin(b * x), text: ([a, b]) => `p = ${short(a, 3)} sin(${short(b, 3)} x)` },
  shifted: { names: ["a", "b", "c"], predict: ([a, b, c], x) => a * Math.sin(b * x) + c, text: ([a, b, c]) => `p = ${short(a, 3)} sin(${short(b, 3)} x) ${signed(c)}` },
  line: { names: ["a", "b"], predict: ([a, b], x) => a * x + b, text: ([a, b]) => `p = ${short(a, 3)} x ${signed(b)}` },
};
const signed = (v) => `${v < 0 ? "−" : "+"} ${short(Math.abs(v), 3)}`;
export const COSTS = { squared: (off) => (off * off) / 2, absolute: Math.abs };

/** The values at a time, which may lie between two steps. */
const between = (list, time) => {
  const step = Math.min(Math.floor(time), list.length - 1), next = list[step + 1] ?? list[step];
  return list[step].map((v, k) => v + (time - step) * (next[k] - v));
};
const curve = (predict, w) => Array.from({ length: 161 }, (_, k) => { const x = REACH * (k / 80 - 1); return [x, predict(w, x)]; });
const rowsOf = (data, kind, part) => data.x.flatMap((x, k) => (data.parts[k] === part ? [[x, data.y[kind][k]]] : []));
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const cells = (name, list) => list.map((one) => element(name, name === "th" ? { scope: "col" } : {}, one));

/** The cost of every pair of weights in a rectangle. */
export function gridOf(rows, predict, cost, [low0, high0], [low1, high1], side = 91) {
  const axis = (low, high) => Array.from({ length: side }, (_, k) => low + ((high - low) * k) / (side - 1));
  const w0 = axis(low0, high0), w1 = axis(low1, high1);
  return { w0, w1, cost: w1.map((b) => w0.map((a) => mean(rows.map(([x, y]) => cost(predict([a, b], x) - y))))) };
}

/** One entry for every page: null, or a run with its last step and what shows it at a time. `again(k)` plays page k from its start. */
export function screensOf(data, { again }) {
  const seen = rowsOf(data, "clean", "t"), { runs, particles } = data.surface;

  // ---- The cost surface
  function training() {
    const canvas = $("training").querySelector("canvas"), labels = $("training").querySelector(".labels");
    const scene = Object.assign(new Scene(canvas, labels, { names: ["a", "b", "cost"], bold: 1.3 }), { tidy: true });
    const places = floats(particles), last = runs[0].path.length - 1, count = places.length / 2 / (last + 1);
    const best = runs[1].path.at(-1);
    const shown = runs.map(({ path, cost, slope }, k) => ({
      color: [ADAM, SWARM][k], cost, w0: path.map(([a]) => a), w1: path.map(([, b]) => b), slope0: slope.map(([a]) => a), slope1: slope.map(([, b]) => b),
      ...(k ? { company: { shape: "points", count, places: particles } } : {}),
    }));
    scene.setSurface(gridOf(seen, MODELS.sine.predict, COSTS.squared, [-3.2, 3.2], [-2.6, 2.6]), { places: [best, best.map((v) => -v)], cost: runs[1].cost.at(-1) }, null, true);
    scene.setRuns(shown);
    const turn = () => {
      const { space, turning } = scene.cameras;
      // A narrow picture needs more distance, or the names at the axes lie outside.
      space.position.set(2.0, 3.3, 3.6).multiplyScalar(canvas.clientWidth < 1.35 * canvas.clientHeight ? 1.25 : 1.0);
      turning.target.set(0, 0.25, 0);
      space.lookAt(turning.target);
    };
    turn();
    scene.drawNow(1e4);
    new ResizeObserver(() => { turn(); scene.drawNow(0); }).observe(canvas);
    onTheme(() => { scene.recolour(); scene.drawNow(0); });
    return { last, pace: 90, show(time) { scene.setTime(time); scene.drawNow(0); } };
  }

  // ---- The table and its rows
  function table() {
    const part = { t: "train", v: "validation", h: "test" };
    $("table").querySelector("tbody").append(...data.x.slice(0, 40).map((x, k) => element("tr", {}, element("td", { class: part[data.parts[k]] }, String(k + 1)), element("td", {}, x.toFixed(2).replace("-", "−")), element("td", {}, data.y.clean[k].toFixed(2).replace("-", "−")))));
    plot($("rows").querySelector("svg"), {
      x: { title: "x", range: [-REACH, REACH] }, y: { title: "y", range: [-3, 3] },
      dots: [["t", TRAIN], ["v", VALIDATION], ["h", TEST]].map(([letter, name]) => ({ points: rowsOf(data, "clean", letter), color: color(name), radius: 3.2 })),
    });
  }

  // ---- The cost and its terms
  function terms() {
    const box = $("law"), says = (v) => short(v, 4);
    const draw = () => {
      const { start, end, gradient, differences } = data.terms[box.checked ? 1 : 0];
      for (const one of document.querySelectorAll("#formulas .law")) one.hidden = !box.checked;
      const line = (name, ...values) => element("tr", {}, element("th", { scope: "row" }, ...name), ...cells("td", values));
      const i = (text) => element("i", {}, text);
      $("math").querySelector("table").replaceChildren(
        element("tr", {}, element("td"), ...cells("th", ["Start", "Fitted"])),
        line([i("a")], says(start.w[0]), says(end.w[0])), line([i("b")], says(start.w[1]), says(end.w[1])),
        line(["Squared error"], says(start.data), says(end.data)),
        ...(box.checked ? [line(["Equation"], says(start.equation), says(end.equation))] : []),
        Object.assign(line(["Cost"], says(start.cost), says(end.cost)), { className: "sum" }),
        element("tr", { class: "apart" }, element("td"), ...cells("th", ["Derived", "Differences"])),
        line(["∂cost/∂", i("a"), " at the start"], says(gradient[0]), says(differences[0])),
        line(["∂cost/∂", i("b"), " at the start"], says(gradient[1]), says(differences[1])),
      );
    };
    box.addEventListener("change", draw);
    draw();
  }

  // ---- The same model on three screens
  function bench(k) {
    const form = $("choices"), chosen = () => Object.fromEntries(new FormData(form));
    const last = data.bench["clean sine squared"].path.length - 1;
    const run = { last, pace: 45, show(time) {
      const { data: kind, model, cost } = chosen(), { path, cost: train, valid } = data.bench[`${kind} ${model} ${cost}`];
      const { predict, names, text } = MODELS[model], w = between(path, time), step = Math.floor(time);
      plot($("features").querySelector("svg"), {
        x: { title: "x", range: [-REACH, REACH] }, y: { title: "y", range: kind === "clean" ? [-3, 3] : [-3, 6] },
        lines: [{ name: "p", color: color(SWARM), points: curve(predict, w) }],
        dots: [{ points: rowsOf(data, kind, "t"), color: color(TRAIN), radius: 2.4, opacity: 0.8 }],
      });
      const all = [...train, ...valid];
      plot($("loss").querySelector("svg"), {
        x: { title: "Step", range: [0, last] }, y: { title: "Cost", log: true, range: [Math.min(...all) * 0.8, Math.max(...all) * 1.2] }, cursor: step,
        lines: [{ name: "train", color: color(TRAIN), points: train.map((v, n) => [n, v]) }, { name: "validation", color: color(VALIDATION), points: valid.map((v, n) => [n, v]) }], legend: true,
      });
      $("features").querySelector("header p").textContent = `training rows, step ${step}`;
      $("loss").querySelector("header p").textContent = `train ${short(train[step], 3)}, validation ${short(valid[step], 3)}`;
      $("values").querySelector("header p").textContent = `step ${step}`;
      $("values").querySelector(".now").textContent = text(path[step]);
      $("values").querySelector("table").replaceChildren(...names.map((name, n) => element("tr", {}, element("th", { scope: "row" }, element("i", {}, name)), element("td", {}, short(path[step][n], 4)))),
        element("tr", { class: "sum" }, element("th", { scope: "row" }, "Cost"), element("td", {}, short(train[step], 4))));
    } };
    form.addEventListener("change", () => again(k));
    return run;
  }

  // ---- Two algorithms
  function algorithms() {
    const last = 60, lines = runs.map(({ cost }, k) => ({ name: ["Adam", "Particle swarm"][k], color: color([ADAM, SWARM][k]), points: cost.slice(0, last + 1).map((v, n) => [n, v]) }));
    return { last, pace: 90, show(time) {
      const step = Math.floor(time);
      plot($("both").querySelector("svg"), {
        x: { title: "x", range: [-REACH, REACH] }, y: { title: "y", range: [-3, 3] },
        lines: runs.map(({ path }, k) => ({ name: lines[k].name, color: lines[k].color, points: curve(MODELS.sine.predict, between(path, time)) })),
        dots: [{ points: seen, color: color("--soft"), radius: 2.4, opacity: 0.8 }],
      });
      plot($("costs").querySelector("svg"), { x: { title: "Step", range: [0, last] }, y: { title: "Cost", log: true, range: [0.02, 3] }, cursor: step, lines });
      $("costs").querySelector("header p").textContent = `Adam ${short(runs[0].cost[step], 3)}, particle swarm ${short(runs[1].cost[step], 3)}`;
    } };
  }

  // ---- Every model on the same folds
  function folds() {
    const svg = $("folds").querySelector("svg"), { folds: all, test } = data.compared;
    const list = all.map(({ name, label, errors }) => ({ own: name === "own", label: label || "a sin(b x), particle swarm", errors, mean: mean(errors) })).sort((a, b) => a.mean - b.mean);
    $("final").textContent = short(test, 2);
    const draw = () => {
      const wide = svg.clientWidth, high = svg.clientHeight;
      if (wide < 80 || high < 60) return;
      const narrow = wide < 560, left = narrow ? 8 : Math.min(230, wide * 0.3), right = wide - 52, foot = high - 34, most = Math.max(...list.flatMap(({ errors }) => errors)) * 1.04;
      const x = (v) => left + ((right - left) * v) / most, tall = foot / list.length;
      svg.setAttribute("viewBox", `0 0 ${wide} ${high}`);
      svg.replaceChildren(
        ...[0, 0.5, 1, 1.5].filter((v) => v < most).flatMap((v) => [drawing("line", { class: "rule", x1: x(v), x2: x(v), y1: 0, y2: foot }), drawing("text", { x: x(v), y: foot + 15, "text-anchor": v ? "middle" : "start" }, String(v))]),
        drawing("text", { class: "title", x: right, y: high - 3, "text-anchor": "end" }, "RMSE"),
        ...list.flatMap(({ own, label, errors, mean: middle }, k) => {
          const y = tall * (k + (narrow ? 0.72 : 0.5)), tone = color(own ? SWARM : "--soft");
          return [
            drawing("text", { class: own ? "own" : "", x: narrow ? left : 0, y: narrow ? tall * (k + 0.38) : y + 4 }, label),
            ...errors.map((v) => drawing("circle", { cx: x(v), cy: y, r: 3.4, style: `fill:${tone}`, opacity: 0.55 })),
            drawing("line", { class: "mean", x1: x(middle), x2: x(middle), y1: y - 7, y2: y + 7 }),
            drawing("text", { class: own ? "own" : "", x: wide, y: y + 4, "text-anchor": "end" }, middle.toFixed(2)),
          ];
        }),
      );
    };
    new ResizeObserver(draw).observe(svg);
    draw();
  }

  table();
  terms();
  folds();
  return [training(), null, null, bench(3), algorithms(), null];
}
