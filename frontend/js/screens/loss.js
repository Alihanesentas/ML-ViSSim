import { terms, summands } from "../core/algebra.js";
import { drawing, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { colorOfEquation } from "../playground/inside.js";

const PLACES = 60, PULLS = 21;
const mean = (found) => (typeof found === "number" ? found : found.reduce((a, b) => a + b, 0) / found.length);

/** The cost as it was written, taken apart into what is added up in it. */
export const loss = {
  name: "loss", title: "Loss", group: "The model", about: "The cost, term by term, and how hard each one pulls.", takes: ["table", "model"], time: true,
  settings: [{ name: "look", label: "What is shown", usual: "value", options: () => ({ value: "value", pull: "pull" }) }],
  open(host, desk) {
    const chart = drawing("svg", { class: "whole", role: "img", "aria-label": "How much every term of the cost adds, step by step" });
    host.append(chart);
    let model, lines = [], all;

    /** Every term of one run at one step, as a mean over the rows. */
    const at = (board, step) => {
      const { program, kept } = board.model.cost(step), found = kept().map(mean);
      return { program, found };
    };

    /** Equations bring what they cost with them, anything else is calculated here. */
    function prepare(board) {
      const { equation } = board.model;
      if (equation) {
        const { run, names } = equation;
        all = equation.weights.map((weight, n) => ({ name: names[n], color: colorOfEquation(n), value: weight ? run.parts[n].map((v, step) => [step, v]) : [], pull: weight ? run.pulls.steps.map((step, i) => [step, run.pulls.each[n][i]]) : [] }));
        return;
      }
      const last = board.last, steps = [...new Set(Array.from({ length: PLACES + 1 }, (_, i) => Math.round((last * i) / PLACES)))];
      const { program } = at(board, 0), parts = summands(program, program.length - 1);
      all = board.model.lossNames().map(({ text, label = text }, n) => ({ name: label, color: colorOfEquation(n), value: [] }));
      for (const step of steps) { const { found } = at(board, step); parts.forEach(({ at: place, sign }, n) => { const v = sign * found[place]; if (v > 0) all[n].value.push([step, v]); }); }
    }

    /** A written cost brings no slopes with it, so they are asked for when somebody wants to see them. */
    async function pull(board) {
      const last = board.model.costs.length - 1, steps = [...new Set(Array.from({ length: PULLS }, (_, i) => Math.round((last * i) / (PULLS - 1))))], mine = all;
      const { terms } = await desk.ask("loss_pulls", { at: board.model.ended, places: steps.map((step) => Object.values(board.model.weightsAt(step))) });
      mine.forEach((one, n) => { one.pull = steps.map((step, k) => [step, terms[n]?.[k]]).filter(([, v]) => v > 0); });
    }

    return { async show(board) {
      if (board.model !== model) { model = board.model; prepare(board); }
      const { look } = desk.settings, mine = all;
      if (look === "pull" && !all[0].pull) { await pull(board); if (mine !== all) return; }
      lines = all.map((one) => ({ name: one.name, color: one.color, points: one[look] ?? one.value })).filter(({ points }) => points.length);
      plot(chart, { x: { title: "Step", range: [0, Math.max(board.last, 1)] }, y: { title: look === "pull" ? "How hard it pulls at the weights" : "Its part of the cost", log: true }, legend: true, cursor: board.step, lines });
      desk.say(`${lines.length === 1 ? "one term" : `${lines.length} terms`}, cost ${short(board.model.costs[Math.min(board.step, board.model.costs.length - 1)], 3)}`);
    },
    math(board) {
      const { equation, costs, lossSwitch } = board.model, k = Math.min(board.step, costs.length - 1), rows = board.table.y.length;
      if (equation) {
        return [{ lead: "What every equation costs: the square of left − right, as a mean over all places, times its weight", rows: equation.weights.map((weight, n) => ({
          key: `equation ${n}`, text: equation.texts[n], numbers: weight ? `${short(weight, 3)} × ${short(equation.run.parts[n][k] / weight, 3)}` : "off", value: weight ? equation.run.parts[n][k] : 0,
          switch: { on: !!weight, turn: () => desk.does.switchEquation(n) }, factor: weight ? { value: weight, set: (v) => desk.does.weighEquation(n, v) } : undefined,
        })), total: { text: "C", value: costs[k] } }];
      }
      const { program, found } = at(board, k), names = board.model.lossNames();
      const told = terms(program, found).map((one, n) => {
        const alone = !one.uses.has("p") && !one.uses.has("y") && !board.table.own.some((name) => one.uses.has(name)), able = lossSwitch(n), factor = board.model.lossFactor(n);
        return { ...one, text: names[n].text, numbers: alone ? one.numbers : `mean of ${rows} rows`, below: alone ? one.below : undefined, switch: able && { on: true, turn: () => desk.does.dropLoss(able) }, factor: factor && names.length > 1 ? { value: factor.value, set: (v) => desk.does.dropLoss(factor.change(v)) } : undefined };
      });
      return [{ lead: `The cost at step ${k}`, rows: told, total: { text: "C", value: found.at(-1) } }];
    } };
  },
};
