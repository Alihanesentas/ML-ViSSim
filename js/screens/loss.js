import { terms, summands } from "../core/algebra.js";
import { drawing, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { colorOfEquation } from "../playground/inside.js";

const PLACES = 60, PULLS = 21;
/** The step at which the validation cost is lowest. The first one, if there are several. */
export const lowest = (valid) => valid.reduce((best, v, step) => (v !== null && (best === null || v < valid[best]) ? step : best), null);
const mean = (found) => (typeof found === "number" ? found : found.reduce((a, b) => a + b, 0) / found.length);

/** What the cost has beside all its other terms. */
const penalty = ({ run }, step) => Math.max(run.cost[step] - run.parts.reduce((sum, part) => sum + (part?.[step] ?? 0), 0), 0);

const checked = (model) => !!model?.curves?.some(({ valid }) => valid);

/** The cost as it was written, taken apart into what is added up in it. */
export const loss = {
  name: "loss", title: "Loss", group: "Model", about: "The terms of the cost, their gradient norms, and the cost of the training and the validation rows.", takes: ["table", "model"], time: true,
  settings: [{ name: "look", label: "Shown", usual: "value", options: ({ model }) => ({ ...(checked(model) ? { split: "train and validation" } : {}), value: "value", pull: "gradient norm" }) }],
  open(host, desk) {
    const chart = drawing("svg", { class: "whole", role: "img", "aria-label": "Terms of the cost by step" });
    host.append(chart);
    let model, lines = [], all, had = false;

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
        if (equation.data?.on) { const n = all.length; all.push({ name: "data term", color: colorOfEquation(n), value: run.parts[n].map((v, step) => [step, v]), pull: run.pulls.steps.map((step, i) => [step, run.pulls.each[n][i]]) }); }
        if (equation.l1 || equation.l2) all.push({ name: "penalty", color: colorOfEquation(all.length), value: run.cost.map((v, step) => [step, penalty(equation, step)]), pull: [] });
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

    /**
     * What every run costs on the rows it learns from and on the validation rows. The step with the lowest validation cost is marked:
     * after it the model goes on to fit the training rows alone. The test rows have no part in this, and they are not drawn.
     */
    function split({ model: { curves }, step, last }) {
      const alone = curves.length === 1, ends = curves.map(({ valid }) => lowest(valid)), points = (list) => list.map((v, k) => [k, v]).filter(([, v]) => v !== null);
      const colorOf = ({ color }) => (alone ? "var(--run-2)" : `var(${color})`), drawn = curves.flatMap((one) => [{ name: alone ? "train" : one.name, color: `var(${one.color})`, points: points(one.cost) }, { name: alone ? "validation" : `${one.name}, validation`, color: colorOf(one), points: points(one.valid), dashed: !alone }]);
      const log = drawn.every(({ points: list }) => list.every(([, v]) => v > 0)), [end] = ends;
      plot(chart, { x: { title: "Step", range: [0, Math.max(last, 1)] }, y: { title: alone ? "Cost" : "Cost, dashed: validation", log }, legend: true, cursor: step, lines: drawn,
        references: alone && end !== null ? [{ axis: "x", at: end, name: "lowest validation cost, step", top: true }] : [],
        dots: curves.map((one, i) => ({ color: colorOf(one), radius: 5, onpick: desk.does.goTo, points: ends[i] === null ? [] : [[ends[i], one.valid[ends[i]], `Step ${ends[i]}, validation cost ${short(one.valid[ends[i]])}. Click to go there`, true]] })) });
      desk.say(end === null ? "" : alone ? `lowest validation: step ${end} of ${curves[0].valid.length - 1}` : `lowest validation: ${curves.map(({ name }, i) => `${name} step ${ends[i]}`).join(", ")}`);
    }

    /** The two costs at this step, and the lowest one of every run. */
    function splitTerms({ model: { curves }, table, step }) {
      const row = (key, text, numbers, value, more) => ({ key, words: true, bare: true, text, numbers, value, ...more });
      return [
        ...curves.map(({ name, cost, valid }, i) => { const k = Math.min(step, cost.length - 1); return { lead: `Cost${curves.length > 1 ? `, ${name}` : ""}, step ${k}`, rows: [row(`validation ${i}`, "validation", `mean of ${table.valid.count} rows`, valid[k]), row(`train ${i}`, "− train", `mean of ${table.rows} rows`, -cost[k])], total: { text: "validation − train", words: true, value: valid[k] === null ? null : valid[k] - cost[k] } }; }),
        { lead: "Lowest validation cost", rows: curves.map(({ name, valid }, i) => { const end = lowest(valid); return row(`lowest ${i}`, name, end === null ? "" : `step ${end}`, end === null ? null : valid[end]); }) },
      ];
    }

    return { async show(board) {
      const now = checked(board.model);
      // Whoever begins to validate wants to see it. Another choice stays from then on.
      if (now && !had && desk.settings.look === "value") { had = true; desk.settings.look = "split"; return desk.again(true); }
      had = now;
      if (now && desk.settings.look === "split") return split(board);
      if (board.model !== model) { model = board.model; prepare(board); }
      const { look } = desk.settings, mine = all;
      if (look === "pull" && !all[0].pull) { await pull(board); if (mine !== all) return; }
      lines = all.map((one) => ({ name: one.name, color: one.color, points: one[look] ?? one.value })).filter(({ points }) => points.length);
      plot(chart, { x: { title: "Step", range: [0, Math.max(board.last, 1)] }, y: { title: look === "pull" ? "Gradient norm" : "Contribution to the cost", log: true }, legend: true, cursor: board.step, lines });
      desk.say(`${lines.length === 1 ? "1 term" : `${lines.length} terms`}, cost ${short(board.model.costs[Math.min(board.step, board.model.costs.length - 1)], 3)}`);
    },
    math(board) {
      const { equation, costs, lossSwitch } = board.model, k = Math.min(board.step, costs.length - 1), rows = board.table.y.length;
      if (equation) {
        const { data, l1, l2 } = equation, row = { bare: false };
        const beside = [
          ...(data ? [{ ...row, key: "data", text: data.text, numbers: data.on ? `mean of ${rows} rows` : "off", value: data.on ? equation.run.parts.at(-1)[k] : 0, switch: { on: data.on, turn: () => desk.does.dropLoss({ with_data: !data.on }) } }] : []),
        ];
        const held = l1 || l2 ? [{ ...row, key: "penalty", text: [l1 && "lambda_1*abs(w)", l2 && "lambda_2*abs(w)^2"].filter(Boolean).join(" + "), numbers: "", value: penalty(equation, k), switch: { on: true, turn: () => desk.does.dropLoss({ l1: 0, l2: 0 }) } }] : [];
        return [{ lead: data ? `Cost, step ${k}: data term + mean squared residual × weight` : "Mean squared residual × weight", rows: [...beside, ...equation.weights.map((weight, n) => ({
          key: `equation ${n}`, text: equation.texts[n], numbers: weight ? `${short(weight, 3)} × ${short(equation.run.parts[n][k] / weight, 3)}` : "off", value: weight ? equation.run.parts[n][k] : 0,
          switch: { on: !!weight, turn: () => desk.does.switchEquation(n) }, factor: weight ? { value: weight, set: (v) => desk.does.weighEquation(n, v) } : undefined,
        })), ...held], total: { text: "C", value: costs[k] } }];
      }
      if (desk.settings.look === "split" && checked(board.model)) return splitTerms(board);
      const { program, found } = at(board, k), names = board.model.lossNames();
      const told = terms(program, found).map((one, n) => {
        const alone = !one.uses.has("p") && !one.uses.has("y") && !board.table.own.some((name) => one.uses.has(name)), able = lossSwitch(n), factor = board.model.lossFactor(n);
        return { ...one, text: names[n].text, numbers: alone ? one.numbers : `mean of ${rows} rows`, below: alone ? one.below : undefined, switch: able && { on: true, turn: () => desk.does.dropLoss(able) }, factor: factor && names.length > 1 ? { value: factor.value, set: (v) => desk.does.dropLoss(factor.change(v)) } : undefined };
      });
      return [{ lead: `Cost, step ${k}`, rows: told, total: { text: "C", value: found.at(-1) } }];
    } };
  },
};
