import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";
import { heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`;

/** What the model says along every column, while the others are held where one row has them. */
export const features = {
  name: "features", title: "Features", group: "The model", takes: ["table", "model"], time: true, follows: ["row", "held"], size: [4, 1],
  open(host, desk) {
    const charts = new Profiles(host, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }) });
    let now;
    return { show(board) {
      now = board;
      const { table, model, held, moved, row, step } = board;
      const columns = model.used.map((name) => ({ name, low: table.spans[name][0], high: table.spans[name][1] }));
      const lines = [...model.at(step).map((run) => ({ color: color(run.color), predict: run.predict })), ...model.before(step).map((run) => ({ color: color(run.color), predict: run.predict, faint: true }))];
      if (model.truth) lines.push({ color: color("--soft"), dashed: true, predict: (given, count) => model.truth({ ...held, ...given }, count) });
      charts.show({ columns, at: held, lines, heights: heights(table.y) });
      desk.say(moved ? `row ${row + 1}, changed by hand. Click a row to go back` : `along each one, the others as in row ${row + 1}`);
    } };
  },
};
