import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { goodness, goodnessOf, heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`;

/** What the model says against what is true. On the line it is right. */
export const predictions = {
  name: "predictions", title: "Predictions", group: "Model", about: "Predicted against true y on the validation rows, or on the test rows if there are none.", takes: ["table", "model", "target"], time: true, follows: ["row", "held"],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Predicted against true y" });
    host.append(canvas);
    return { show({ table: all, model, row, moved, step }) {
      const table = { ...all, fresh: all.valid ?? all.fresh };
      const { pen, width, height } = prepare(canvas), [low, high] = heights(table.y), [run] = model.at(step), told = (one) => goodness(table.fresh.y, chances(one, table.fresh, model), model.classes).share;
      if (width < 60 || height < 60) return;
      desk.say(`${goodnessOf(told(run), model.classes)}${model.earlier ? `, before ${goodnessOf(told(model.earlier.at(step)[0]), model.classes).replace("R² ", "").replace(" right", "")}` : ` on ${all.valid ? "validation" : "test"} rows`}`);
      if (model.classes) return sides(pen, width, height, chances(run, table.fresh, model), table.fresh.y);
      const left = 38, x = (v) => left + ((width - left - 8) * (v - low)) / (high - low), y = (v) => height - 24 - ((height - 32) * (v - low)) / (high - low);
      Object.assign(pen, { font: "12px Barlow, system-ui, sans-serif", strokeStyle: color("--line"), lineWidth: 1 });
      pen.beginPath(); pen.moveTo(x(low), y(low)); pen.lineTo(x(high), y(high)); pen.stroke();
      const dots = ({ columns, y: ys }, tone, radius, alpha) => {
        const said = run.predict(columns, ys.length);
        Object.assign(pen, { fillStyle: tone, globalAlpha: alpha });
        ys.forEach((v, i) => { pen.beginPath(); pen.arc(x(v), Math.min(Math.max(y(said[i]), 4), height - 22), radius, 0, 7); pen.fill(); });
        pen.globalAlpha = 1;
      };
      const many = 300 / table.fresh.y.length, fresh = many >= 1 ? table.fresh : { y: table.fresh.y.slice(0, 300), columns: Object.fromEntries(Object.entries(table.fresh.columns).map(([name, xs]) => [name, xs.slice(0, 300)])) };
      dots(fresh, color(run.color), 2.25, 0.8);
      if (!moved && row !== undefined) {
        const said = run.predict(Object.fromEntries(Object.entries(table.columns).map(([name, xs]) => [name, xs[row]])), 1)[0];
        pen.beginPath(); pen.arc(x(table.y[row]), y(said), 6, 0, 7);
        Object.assign(pen, { strokeStyle: color("--ink"), fillStyle: color("--stage"), lineWidth: 1.75 }); pen.fill(); pen.stroke();
      }
      pen.fillStyle = color("--soft");
      pen.textAlign = "right"; pen.fillText(short(high, 2), left - 6, y(high) + 8); pen.fillText(short(low, 2), left - 6, y(low)); pen.fillText("true y", width - 8, height - 5);
      pen.textAlign = "left"; pen.fillText("predicted", left + 4, 12);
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
function sides(pen, width, height, said, ys) {
  const x = (v) => 8 + (width - 16) * v, tall = (height - 26) / 2, spread = (i) => ((i * 0.618034) % 1) * 0.8 + 0.1;
  Object.assign(pen, { font: "12px Barlow, system-ui, sans-serif", strokeStyle: color("--line"), lineWidth: 1, globalAlpha: 1 });
  pen.beginPath(); pen.moveTo(x(0.5), 0); pen.lineTo(x(0.5), height - 22); pen.moveTo(x(0), tall); pen.lineTo(x(1), tall); pen.stroke();
  pen.globalAlpha = 0.8;
  said.forEach((v, i) => { pen.fillStyle = color((v > 0.5) === (ys[i] === 1) ? "--run-1" : "--run-2"); pen.beginPath(); pen.arc(x(v), tall * ((ys[i] === 1 ? 0 : 1) + spread(i)), 2.5, 0, 7); pen.fill(); });
  Object.assign(pen, { globalAlpha: 1, fillStyle: color("--soft"), textAlign: "left" });
  pen.fillText("class 1", 8, 12); pen.textAlign = "right"; pen.fillText("class 0", x(1), height - 28); pen.textAlign = "left"; pen.fillText("0", x(0), height - 5);
  pen.textAlign = "center"; pen.fillText("P(class 1)", x(0.5), height - 5); pen.textAlign = "right"; pen.fillText("1", x(1), height - 5);
}
