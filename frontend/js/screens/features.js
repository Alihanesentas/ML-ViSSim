import { factors, terms } from "../core/algebra.js";
import { short } from "../core/format.js";
import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";
import { heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`;

/** The heights of the solution, and those of the network where it ends elsewhere: a wrong answer has to be seen too, unless it is far off. */
function bothHeights(ys, said) {
  const low = Math.min(...ys), high = Math.max(...ys), room = high - low || 1;
  return heights([...ys, ...said.filter(Number.isFinite).map((v) => Math.min(Math.max(v, low - room), high + room))]);
}

/** What the model says along every column, while the others are held where one row has them. */
export const features = {
  name: "features", title: "Features", group: "Model", about: "The prediction along each feature, all others fixed.", takes: ["table", "model"], time: true, follows: ["row", "held", "marked"],
  open(host, desk) {
    const charts = new Profiles(host, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }), onpoint: (name) => desk.put({ marked: name && { name } }) });
    let now;
    return { show(board) {
      now = board;
      const { table, model, held, moved, row, step, marked } = board, [first] = model.at(step);
      const columns = model.used.map((name) => ({ name, low: table.spans[name][0], high: table.spans[name][1] }));
      // With two classes the curves are chances, as y is one.
      const says = (predict) => (model.classes ? (given, count) => Array.from(predict(given, count), model.chance) : predict);
      const lines = [...model.at(step).map((run) => ({ color: color(run.color), predict: says(run.predict) })), ...model.before(step).map((run) => ({ color: color(run.color), predict: says(run.predict), faint: true }))];
      if (model.truth) lines.push({ color: color("--soft"), dashed: true, predict: (given, count) => model.truth({ ...held, ...given }, count) });
      if (marked?.term) lines.push({ color: color("--run-2"), predict: says(first.without(marked.term)) });
      charts.show({ columns, at: held, lines, heights: board.rows ? heights(table.y) : bothHeights(table.y, Array.from(model.at(model.last)[0].predict(table.columns, table.y.length))), marked: marked?.name });
      desk.say(marked?.term ? "orange: without this term" : model.earlier ? `pale: previous model, now ${model.earlier.label}` : moved ? `row ${row + 1}, edited` : board.rows ? `others fixed at row ${row + 1}` : model.truth ? "network output. Dashed: solution" : "network output");
    },
    math({ model, held, row, moved, step, rows: rows_ }) {
      const [{ kept, program }] = model.at(step), found = kept(held, 1);
      // A term of the whole sum can be left out of the curves. What is deeper inside points at its column.
      const alone = ({ uses }) => { const [name, another] = model.used.filter((one) => uses.has(one)); return another ? undefined : name; };
      // A term can be switched off by the weight in front of it, if the formula needs that weight nowhere else.
      const used = program.map(() => 0);
      for (const [kind, ...parts] of program) if (!["name", "number"].includes(kind)) for (const part of kind === "call" || kind === "if" ? parts.slice(1) : parts) used[part]++;
      const switched = ({ at }) => {
        const name = factors(program, at).filter((one) => program[one][0] === "name" && used[one] <= 1).map((one) => program[one][1]).find((one) => model.weights.includes(one));
        return name && { on: !(name in model.off), turn: () => desk.does.switchTerm(name) };
      };
      const inner = (list) => list.map((one) => ({ ...one, switch: switched(one), mark: alone(one) && { name: alone(one) }, below: one.below && (() => one.below().map((part) => ({ ...part, rows: inner(part.rows) }))) }));
      const rows = inner(terms(program, found)).map((one) => ({ ...one, mark: { term: { at: one.at, sign: one.sign }, name: alone(one) } }));
      return [{ lead: !rows_ ? `Network output, ${model.used.map((name) => `${name} = ${short(held[name], 3)}`).join(", ")}` : moved ? `Prediction, row ${row + 1} (edited)` : `Prediction, row ${row + 1}`, rows, total: { text: "p", value: found.at(-1) } }];
    } };
  },
};
