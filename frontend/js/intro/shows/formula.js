// A formula on its way to the data: the curve, and how far every row is from it. The rows can be dragged, and every change is fitted again at once.
import { short } from "../../core/format.js";
import { cssLight } from "../../core/spectrum.js";
import { fit, FORMULAS, LOSSES } from "../live/formula.js";
import { MODELS, rowsOf } from "../models.js";
import { axes, between, flat, ink, line } from "../picture.js";

const REACH = 3.1, STEPS = 60, EARLY = 2.2; // most of it happens in the first steps, so these have more of the time
// From here Adam finds the sine. With b at 0.5 it runs into another valley, which the colours of that slider show.
const START = { sine: [1, 1.2], shifted: [1, 1.2, 0], line: [1, 0.5] }, RATE = 0.05;
const MOVED = 0.35; // how far a weight is moved to show what it does

export const hold = { up: "y", height: "Behind it: every step before, in the colour of its cost" };

export default async function formula({ frame, data, chosen, menu, redraw, renew, view }) {
  const sine = await data("sine"), sheet = flat(frame, redraw, view);
  // The table and what an error costs are chosen in two menus. The rows that are learned from belong to the visitor: they can be dragged.
  const table = (sample) => ({ rows: rowsOf(sine, sample, "t"), held: rowsOf(sine, sample, "v"), high: Math.max(3, Math.ceil(Math.max(...rowsOf(sine, sample, "t").map(([, y]) => Math.abs(y))))) });
  let sample = menu("sample"), loss = menu("loss"), { rows, held, high } = table(sample);
  let model = chosen(), start = { ...START }, rate = RATE, picked = nearest([0.92, 2]), lit = null, room = null, before = null;
  const fitted = (other = {}) => fit({ kind: model, rows, held, start: start[model], rate, steps: STEPS, loss, ...other });
  let run = fitted(), step = 0;
  const last = () => run.path.length - 1, timeOf = (part) => last() * part ** EARLY;
  function nearest([x, y]) { return rows.reduce((best, [a, b], k) => { const far = Math.hypot(a - x, (b - y)); return far < best[1] ? [k, far] : best; }, [0, Infinity])[0]; }
  /** Calculates it again. The run before stays in the chart until the next change begins. */
  let changing = 0;
  function again() {
    const now = performance.now();
    if (now - changing > 400) before = run.cost;
    changing = now;
    run = fitted();
  }
  const under = (x, y, near) => {
    if (!room?.flat) return -1;
    const [k, far] = rows.reduce((best, [a, b], n) => { const off = Math.hypot(room.px(a) - x, room.py(b) - y); return off < best[1] ? [n, off] : best; }, [-1, near]);
    return far < near ? k : -1;
  };
  const inside = ([x, y]) => Math.abs(x) <= REACH && Math.abs(y) <= high;

  return {
    seconds: 6.5, hint: "Drag a point, or click to add one.",
    choose() {
      // Runs of one cost can be compared, those of two cannot.
      before = loss === menu("loss") && model === chosen() ? run.cost : null;
      if (sample !== menu("sample")) { sample = menu("sample"); ({ rows, held, high } = table(sample)); picked = nearest([0.92, 2]); }
      [model, loss] = [chosen(), menu("loss")];
      run = fitted();
    },
    get steps() { return last(); }, stepOf: timeOf, partOf: (k) => (k / Math.max(last(), 1)) ** (1 / EARLY),
    get knobs() {
      const names = model === "line" ? ["a", "b"] : ["b", "a"];
      return [
        ...names.map((name) => ({ name, label: `${name} at the start`, low: name === "b" && model !== "line" ? 0.05 : -3, high: name === "b" && model !== "line" ? 5 : 3, value: start[model][FORMULAS[model].names.indexOf(name)] })),
        { name: "rate", label: "Learning rate η", low: 0.001, high: 3, fine: true, value: rate },
      ];
    },
    set(name, value) {
      if (name === "rate") rate = value; else start = { ...start, [model]: start[model].map((v, k) => (FORMULAS[model].names[k] === name ? value : v)) };
      again();
    },
    effects: `the cost after ${STEPS} steps`,
    effect(name, value) {
      const { cost } = fitted(name === "rate" ? { rate: value, held: [] } : { held: [], start: start[model].map((v, k) => (FORMULAS[model].names[k] === name ? value : v)) });
      return cost.length > STEPS ? cost.at(-1) : Infinity;
    },
    at(part) {
      const { path } = run, time = timeOf(part), k = Math.max(Math.min(Math.floor(time), path.length - 2), 0), next = path[k + 1] ?? path[k], w = path[k].map((v, n) => between(v, next[n], time - k)), { answer, names } = FORMULAS[model];
      step = Math.round(time);
      sheet.clear();
      const { pen } = sheet, end = Math.max(last(), 1);
      room = axes(sheet, { x: [-REACH, REACH], y: [-high, high], names: ["x", "y"], tall: { name: "step", marks: [20, 40, 60].map((n) => [n / end, n]) } });
      const { at, bold, lift, flat: front, frame: close } = room, now = time / end;
      const curve = (weights, depth, count) => Array.from({ length: count + 1 }, (_, n) => { const x = REACH * ((2 * n) / count - 1), y = answer(weights, x); return front ? at(x, Math.min(Math.max(y, -40), 40), depth) : Math.abs(y) <= high ? at(x, y, depth) : null; });
      if (!front) {
        // From the side, every step before this one stands behind it, in the colour of its cost.
        const costs = run.cost.map((v) => Math.log(Math.max(v, 1e-9))), low = Math.min(...costs), wide = Math.max(...costs) - low || 1;
        close();
        pen.globalAlpha = Math.min(1.6 * lift, 0.62);
        for (let n = 0; n <= k; n++) line(pen, curve(path[n], n / end, 72), cssLight(1 - (costs[n] - low) / wide), 1.5);
        pen.globalAlpha = 1;
      }
      // What a weight does, while its line of the calculation is pointed at
      const moved = names.indexOf(lit);
      if (moved >= 0) for (const way of [-1, 1]) line(pen, curve(w.map((v, n) => (n === moved ? v + way * MOVED : v)), now, 160), ink("--way-2", 0.5), 1.5, [5, 5]);
      const strong = lit === "C" || moved >= 0;
      pen.strokeStyle = ink("--way-2", strong ? 0.95 : 0.45); pen.lineWidth = strong ? 2 : 1.2;
      pen.beginPath();
      for (const [x, y] of rows) { pen.moveTo(...at(x, y, now).slice(0, 2)); pen.lineTo(...at(x, answer(w, x), now).slice(0, 2)); }
      pen.stroke();
      line(pen, curve(w, now, 160), ink("--way-2"), (lit === "p" ? 5 : 3.5) * bold);
      const mine = rows[picked];
      if (mine) {
        const [x, y] = mine, on = at(x, answer(w, x), now), off = at(x, y, now);
        line(pen, [on, off], ink("--ink"), lit === "r" ? 4 : 2);
        pen.fillStyle = ink("--way-2"); sheet.dot(on[0], on[1], (lit === "p" ? 7 : 5) * bold);
        pen.strokeStyle = ink("--ink"); pen.lineWidth = 1.5; pen.beginPath(); pen.arc(off[0], off[1], 8 * bold, 0, 7); pen.stroke();
      }
      pen.fillStyle = ink("--ink");
      for (const [x, y] of rows) { const [a, b] = at(x, y, now); sheet.dot(a, b, 3.2 * bold); }
      if (front) close();
    },
    course: () => ({ what: "the cost", rows: [(part) => run.cost[Math.round(timeOf(part))]] }),
    told() {
      const { path, cost } = run, at = Math.min(step, last());
      return last() < STEPS && at === last() ? `Diverged at step ${at}` : `${MODELS[model].text(path[at])}, cost ${short(cost[at], 3)}`;
    },

    // ---- The calculation of this step, for the chosen row
    sum() {
      const k = Math.min(step, last()), w = run.path[k], { answer, names, said } = FORMULAS[model], [x, y] = rows[picked] ?? rows[0], p = answer(w, x), n = (v) => (v < 0 ? `(${short(v, 3)})` : short(v, 3));
      const put = { sine: `${short(w[0], 3)} · sin(${short(w[1], 3)} · ${n(x)})`, shifted: `${short(w[0], 3)} · sin(${short(w[1], 3)} · ${n(x)}) + ${n(w[2])}`, line: `${short(w[0], 3)} · ${n(x)} + ${n(w[1])}` }[model];
      const text = { sine: "p = a sin(b x)", shifted: "p = a sin(b x) + c", line: "p = a x + b" }[model];
      return [
        { key: "p", text, numbers: put, value: p },
        { key: "r", text: "r = p − y", numbers: `${short(p, 3)} − ${n(y)}`, value: p - y },
        { key: "C", text: loss === "squared" ? "C = mean(r² / 2)" : "C = mean(|r|)", numbers: `over ${rows.length} rows, this one has ${short(LOSSES[loss].of(p - y), 3)}`, value: run.cost[k] },
        ...names.slice(0, 2).map((name, i) => ({ key: name, text: `∂C/∂${name} = mean(${loss === "squared" ? "r" : "sign(r)"}${said[i] === "1" ? "" : ` · ${said[i]}`})`, numbers: `${name} ← ${short(w[i], 3)} − ${short(rate, 3)} · ${n(run.mean[k][i])} / √${short(run.size[k][i], 3)}`, value: run.slope[k][i] })),
      ];
    },
    lit(key) { lit = key; redraw(); },
    chart: () => ({ title: "Cost", log: true, lines: [
      ...(before ? [{ name: "Before", color: "--soft", values: before, before: true }] : []),
      { name: "Training", color: "--way-2", values: run.cost }, { name: "Validation", color: "--run-1", values: run.valid },
    ] }),

    // ---- The hand
    grab(x, y, near) {
      const k = under(x, y, near);
      return k < 0 ? null : {
        move(a, b) { const to = room.place(a, b); if (!to) return; picked = k; rows[k] = [Math.min(Math.max(to[0], -REACH), REACH), Math.min(Math.max(to[1], -high), high)].map((v) => Number(v.toFixed(3))); again(); renew(); },
        drop() {},
      };
    },
    click(x, y) {
      const k = under(x, y, 16), to = room?.place(x, y);
      if (k >= 0) { picked = k; return renew(); }
      if (!to || !inside(to)) return;
      rows.push(to.map((v) => Number(v.toFixed(3))));
      picked = rows.length - 1;
      again();
      renew();
    },
    state: () => ({ sample, loss, rows, start, rate, picked }),
    restore(kept) {
      before = loss === kept.loss ? run.cost : null;
      ({ sample, loss, rows, start, rate, picked } = structuredClone(kept));
      ({ held, high } = table(menu("sample", sample)));
      menu("loss", loss);
      run = fitted();
    },
  };
}
