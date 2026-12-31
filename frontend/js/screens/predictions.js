import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`;

/** How much of the ups and downs of y a run explains: 1 - left / all. */
function right({ columns, y }, run) {
  const said = run.predict(columns, y.length), mean = y.reduce((a, b) => a + b, 0) / y.length;
  const left = y.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0), all = y.reduce((sum, v) => sum + (v - mean) ** 2, 0);
  return { left, all, share: 1 - left / all };
}

const told = (share) => (share < -9 ? "far below 0" : share.toFixed(2));

/** What the model says against what is true. On the line it is right. */
export const predictions = {
  name: "predictions", title: "Predictions", group: "The model", takes: ["table", "model", "target"], time: true, follows: ["row", "held"], size: [2, 1],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "What the model predicts against the true y" });
    host.append(canvas);
    return { show({ table, model, row, moved, step }) {
      const { pen, width, height } = prepare(canvas), [low, high] = heights(table.y), [run] = model.at(step), good = right(table.fresh, run);
      if (width < 60 || height < 60) return;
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
      desk.say(`R² ${told(good.share)}${model.earlier ? `, before ${told(right(table.fresh, model.earlier.at(step)[0]).share)}` : " on new rows"}`);
    },
    math({ table: { fresh, columns, y }, model, row, moved, step }) {
      const [run] = model.at(step), { left, all, share } = right(fresh, run);
      const own = moved ? [] : [{ lead: `Row ${row + 1}`, rows: [["true", "y", y[row]], ["said", "-p", -run.predict(Object.fromEntries(Object.entries(columns).map(([name, xs]) => [name, xs[row]])), 1)[0]]].map(([key, text, value]) => ({ key, bare: true, text, numbers: "", value })) }];
      for (const one of own) one.total = { text: "y - p", value: one.rows[0].value + one.rows[1].value };
      return [...own, { lead: `${fresh.y.length} new rows. S₁ adds up the squared errors, S₂ those of always saying the mean`, rows: [{ key: "one", text: "1", numbers: "", value: 1 }, { key: "off", text: "-S1/S2", numbers: `−${short(left, 4)} / ${short(all, 4)}`, value: -left / all }], total: { text: "R^2", value: share } }];
    } };
  },
};
