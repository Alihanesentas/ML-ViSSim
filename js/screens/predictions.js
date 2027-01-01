import { element, short } from "../core/format.js";
import { readPlaces } from "../core/paper.js";
import { cssColor } from "../core/theme.js";
import { againstTruth, axed, goodness, goodnessOf, heights, spots } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`;

/** What the model says against what is true. On the line it is right. */
export const predictions = {
  name: "predictions", title: "Predictions", group: "Model", about: "Predicted against true y on the validation rows, or on the test rows if there are none.", takes: ["table", "model", "target"], time: true, follows: ["row", "held"],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Predicted against true y" });
    host.append(canvas);
    readPlaces(canvas);
    return { show({ table: all, model, row, moved, step }) {
      const table = { ...all, fresh: all.valid ?? all.fresh };
      const [run] = model.at(step), told = (one) => goodness(table.fresh.y, chances(one, table.fresh, model), model.classes).share;
      desk.say(`${goodnessOf(told(run), model.classes)}${model.earlier ? `, before ${goodnessOf(told(model.earlier.at(step)[0]), model.classes).replace("R² ", "").replace(" right", "")}` : ` on ${all.valid ? "validation" : "test"} rows`}`);
      if (model.classes) return sides(canvas, chances(run, table.fresh, model), table.fresh.y);
      const some = table.fresh.y.length > 300 ? { y: table.fresh.y.slice(0, 300), columns: Object.fromEntries(Object.entries(table.fresh.columns).map(([name, xs]) => [name, xs.slice(0, 300)])) } : table.fresh;
      againstTruth(canvas, heights(table.y), ({ pen, x, y, within }) => {
        const said = run.predict(some.columns, some.y.length);
        spots(pen, some.y.map((v, i) => [x(v), within(said[i])]), color(run.color), 2.25);
        if (moved || row === undefined) return;
        const own = run.predict(Object.fromEntries(Object.entries(table.columns).map(([name, xs]) => [name, xs[row]])), 1)[0];
        pen.beginPath(); pen.arc(x(table.y[row]), y(own), 6, 0, 7);
        Object.assign(pen, { strokeStyle: color("--ink"), fillStyle: color("--stage"), lineWidth: 1.75 }); pen.fill(); pen.stroke();
      });
    },
    math({ table: { fresh: test, valid, columns, y }, model, row, moved, step }) {
      const fresh = valid ?? test, kind = valid ? "validation" : "test";
      const [run] = model.at(step), here = run.predict(Object.fromEntries(Object.entries(columns).map(([name, xs]) => [name, xs[row]])), 1)[0], line = (key, text, value, more) => ({ key, bare: true, text, numbers: "", value, ...more });
      if (model.classes) {
        const said = chances(run, fresh, model), count = (truth, side) => fresh.y.reduce((sum, v, i) => sum + (v === truth && (said[i] > 0.5) === (side === 1) ? 1 : 0), 0), [a, b, c, d] = [count(1, 1), count(0, 0), count(0, 1), count(1, 0)], score = model.chance(1) !== 1;
        return [...(moved ? [] : [{ lead: `Prediction, row ${row + 1}. True class ${y[row]}`, rows: [line("said", "p", here)], ...(score ? { total: { text: "1/(1 + exp(-p))", numbers: "probability of class 1", value: model.chance(here) } } : {}) }]),
          { lead: `Confusion matrix, ${fresh.y.length} ${kind} rows, threshold 0.5`, rows: [["true positives", a, true], ["true negatives", b, true], ["false positives", c], ["false negatives", d]].map(([text, value, good]) => ({ key: text, words: true, text, numbers: "", value, best: good })), total: { text: "accuracy", words: true, numbers: `(${a} + ${b}) / ${fresh.y.length}`, value: (a + b) / fresh.y.length } }];
      }
      const { left, all, share } = goodness(fresh.y, run.predict(fresh.columns, fresh.y.length));
      const own = moved ? [] : [{ lead: `Residual, row ${row + 1}`, rows: [line("true", "y", y[row]), line("said", "-p", -here)], total: { text: "y - p", value: y[row] - here } }];
      return [...own, { lead: `R², ${fresh.y.length} ${kind} rows. S₁: residual, S₂: total sum of squares`, rows: [line("one", "1", 1), line("off", "-S1/S2", -left / all, { numbers: `−${short(left, 4)} / ${short(all, 4)}` })], total: { text: "R^2", value: share } }];
    } };
  },
};

const chances = (run, { columns, y }, model) => Array.from(run.predict(columns, y.length), model.chance);

/** Two classes: every row by its chance, those that are a 1 above and those that are a 0 below. */
function sides(canvas, said, ys) {
  const sheet = axed(canvas, [-0.02, 1.02], [0, 2], ["P(class 1)"], { left: 62, ticks: [true, false] }), { pen, x, y, left, right, top, bottom } = sheet, spread = (i) => ((i * 0.618034) % 1) * 0.8 + 0.1;
  if (!sheet.ok) return;
  Object.assign(pen, { strokeStyle: color("--grid"), lineWidth: 1 });
  pen.beginPath(); pen.moveTo(x(0.5), top); pen.lineTo(x(0.5), bottom); pen.moveTo(left, y(1)); pen.lineTo(right, y(1)); pen.stroke();
  for (const right of [true, false]) spots(pen, [...said].flatMap((v, i) => (((v > 0.5) === (ys[i] === 1)) === right ? [[x(v), y((ys[i] === 1 ? 1 : 0) + spread(i))]] : [])), color(right ? "--run-1" : "--run-2"), 2.5);
  sheet.axes();
  Object.assign(pen, { fillStyle: color("--soft"), textAlign: "right" });
  for (const one of [0, 1]) pen.fillText(`class ${one}`, left - 8, y(one + 0.5) + 4);
}
