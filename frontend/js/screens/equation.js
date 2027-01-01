import { short } from "../core/format.js";
import { colorOfEquation } from "../playground/inside.js";
import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";

const color = (k) => `rgb(${cssColor(colorOfEquation(k).slice(4, -1))})`;

/** Where the equations are still broken: left minus right side along every variable. A solution has 0 everywhere. */
export const equation = {
  name: "equation", title: "Residual", group: "Model", about: "The residual of the equation over the domain.", takes: ["equation", "table", "model"], example: "Damped spring", time: true, follows: ["held", "marked"],
  open(host, desk) {
    const charts = new Profiles(host, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }), onpoint: (name) => desk.put({ marked: name && { name } }) });
    let now;
    const laws = ({ equation }) => equation.kinds.flatMap((kind, k) => (kind === "law" ? [k] : []));
    return { show(board) {
      now = board;
      const { table, model, equation: told, held, step, marked } = board, weights = model.at(step)[0].weights, first = model.at(0)[0].weights, shown = laws(board);
      const columns = model.used.map((name) => ({ name, low: table.spans[name][0], high: table.spans[name][1] }));
      const lines = shown.flatMap((k) => [{ color: color(k), predict: (given, count) => told.sides[k]({ ...weights, ...given }, count) }, { color: color(k), faint: true, predict: (given, count) => told.sides[k]({ ...first, ...given }, count) }]);
      if (!lines.length) return desk.say("no equation, only conditions");
      charts.show({ columns, at: held, lines, heights: told.heights, marked: marked?.name });
      desk.say("left side − right side. Pale: before training");
    },
    math({ equation: told, model, held, step }) {
      const { weights } = model.at(step)[0], given = { ...weights, ...held }, one = (run) => run(given, 1)[0], where = model.used.map((name) => `${name} = ${short(held[name], 3)}`).join(", ");
      return [{ lead: `Network and derivatives, ${where}`, rows: told.slopes.map(({ text, run }) => ({ key: text, bare: true, text, numbers: "", value: one(run) })) },
        { lead: "Residual", rows: laws({ equation: told }).map((k) => ({ key: `law ${k}`, bare: true, text: told.texts[k], numbers: "", value: one(told.sides[k]) })) }];
    } };
  },
};
