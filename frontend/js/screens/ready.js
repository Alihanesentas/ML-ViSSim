import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";
import { firstOf, goodness, goodnessOf, heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`, REST = 140;
export const READY = { tree: "Decision tree", forest: "Random forest", boosting: "Gradient boosting", neighbours: "k-nearest neighbours", vectors: "Support vector machine", network: "Neural network", linear: "Linear regression", ridge: "Ridge regression", polynomial: "Polynomial", guess: "Mean (baseline)" };
const ONLY_NUMBERS = ["ridge", "polynomial"];

/** A well-known model on the same rows, beside the model somebody has written, and the sum behind its answer. */
export const ready = {
  name: "ready", uses: "data, a ready model", title: "Baseline models", group: "Methods", about: "Ten scikit-learn models trained on the same rows.", takes: ["table", "target"], time: true, counts: true, follows: ["model", "row", "held", "marked"],
  settings: [{ name: "kind", label: "Model", usual: "tree", options: ({ model }) => Object.fromEntries(Object.entries(READY).filter(([name]) => !model?.classes || !ONLY_NUMBERS.includes(name)).map(([name, label]) => [name, name === "linear" && model?.classes ? "Logistic regression" : name === "guess" && model?.classes ? "Majority class (baseline)" : label])) }],
  open(host, desk) {
    const charts = new Profiles(host, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }), onpoint: (name) => desk.put({ marked: name && { name } }) });
    let now, found, turn = 0, waiting, asked;

    function draw() {
      if (!found) return;
      const { table, model, held, step, marked } = now, frame = found.steps[Math.min(step, found.steps.length - 1)], own = model?.at(model.last)[0];
      const between = (given) => {
        const name = table.own.find((one) => typeof given[one] !== "number");
        if (!name) return [frame.here];
        const { [name]: places } = found.places, line = frame.lines[name], from = places[0], wide = places.at(-1) - from || 1;
        return Array.from(given[name], (v) => { const k = Math.min(Math.max(((v - from) / wide) * (places.length - 1), 0), places.length - 1), i = Math.min(Math.floor(k), places.length - 2); return line[i] + (line[i + 1] - line[i]) * (k - i); });
      };
      charts.show({ columns: table.own.map((name) => ({ name, low: table.spans[name][0], high: table.spans[name][1] })), at: held, marked: marked?.name, heights: found.classes ? [-0.05, 1.05] : heights(table.y),
        lines: [{ color: color("--run-2"), predict: between }, ...(own ? [{ color: color(own.color), faint: true, predict: (given, count) => Array.from(own.predict({ ...held, ...given }, count), model.chance) }] : [])] });
      const fresh = table.valid ?? table.fresh, share = goodness(firstOf(fresh.y, frame.new), frame.new, found.classes).share, yours = own && goodness(fresh.y, Array.from(own.predict(fresh.columns, fresh.y.length), model.chance), found.classes).share;
      desk.say(`${found.word ? `${found.word === "depth" ? `depth ${frame.step}` : `${frame.step} ${found.word}`}, ` : ""}${goodnessOf(share, found.classes)} on ${table.valid ? "validation" : "test"} rows${own ? `, yours ${goodnessOf(yours, found.classes).replace("R² ", "").replace(" right", "")}` : ""}${desk.settings.kind === "linear" && model?.same?.includes("linear") ? ". The same model as yours" : ""}`);
    }

    return { async show(board) {
      const { kind } = desk.settings, { held, table } = board, key = JSON.stringify([kind, held]);
      now = board;
      // What was learned from another table has other columns.
      if (table !== asked?.table) found = null;
      if (key === asked?.key && table === asked.table) return draw();
      const mine = ++turn, quick = !found || kind !== asked?.kind || table !== asked?.table;
      if (!quick) draw();
      asked = { key, kind, table };
      // While somebody drags, only the place where the hand rests is asked for.
      await new Promise((done) => { clearTimeout(waiting); waiting = setTimeout(done, quick ? 0 : REST); });
      const answer = await desk.ask("ready_rows", { kind, held: Object.fromEntries(table.own.map((name) => [name, held[name]])) }).catch((error) => { asked = null; throw error; });
      if (mine !== turn) return;
      found = answer;
      desk.steps(found.steps.length - 1);
      draw();
    },
    math({ row, moved, step }) {
      if (!found) return null;
      const { why, here } = found.steps[Math.min(step, found.steps.length - 1)];
      return why.map(({ lead, rows, total }, k) => ({ lead: k ? lead : `${lead}, row ${row + 1}${moved ? " (edited)" : ""}`, rows: rows.map((one, n) => ({ ...one, key: `${k} ${n} ${one.text}`, words: true, mark: now.table.own.includes(one.text) ? { name: one.text } : undefined, uses: new Set([one.text]) })), total: { text: k === why.length - 1 ? "p" : "S", value: k === why.length - 1 ? here : total } }));
    } };
  },
};
