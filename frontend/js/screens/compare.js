import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { axed, spots } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`, TEST = { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: true };

const same = ({ same: names }) => names?.includes("linear");

/** The model against ready ones, on rows none of them has learned from. */
export const compare = {
  name: "compare", uses: "data, model, cost, ten others", title: "Cross-validation", group: "Model", about: "Validation error of your model and ten baseline models on the same five folds. The test rows take no part until the end.", takes: ["table", "model", "target"],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Test error of every model" }), button = element("button", { type: "button", class: "begin" }, "Run 5-fold cross-validation"), final = element("button", { type: "button", class: "begin last", hidden: true });
    host.append(canvas, button, final);
    let run, model, given, asked = 0;
    button.addEventListener("click", async () => {
      const about = await desk.ask("begin_test", { test: TEST }), mine = run = { done: 0, splits: about.splits, models: [{ name: "own", label: "Your model" }, ...(model.earlier ? [{ name: "earlier", label: "Previous model" }] : []), ...about.ready].map((one) => ({ ...one, errors: [] })) };
      for (let split = 0; split < about.splits && run === mine; split++) {
        const { models } = await desk.ask("test_split", { test: TEST, split, rivals: about.ready.map(({ name }) => name) });
        if (model.earlier) models.splice(1, 0, (await desk.ask("test_split", { test: TEST, split, rivals: [] }, true)).models[0]);
        models.forEach(({ error }, k) => { const one = mine.models[k]; one.errors.push(error); one.mean = one.errors.reduce((a, b) => a + b, 0) / one.errors.length; });
        mine.done++;
        desk.again();
      }
    });
    /** The model of somebody and the best ready one, learned from all rows that chose them, on the rows that have not. */
    final.addEventListener("click", async () => {
      const mine = run, best = bestOf(mine), { models, unseen } = await desk.ask("final_test", { test: TEST, rivals: [best.name] });
      if (run !== mine) return;
      asked++;
      mine.final = { unseen, asked, all: [["Your model", models[0].error], [best.label, models[1].error]] };
      desk.again();
    });
    const bestOf = ({ models }) => models.filter(({ name }) => name !== "own" && name !== "earlier").reduce((best, one) => (one.mean < best.mean ? one : best));
    return { show(board) {
      if (board.table !== given) { given = board.table; asked = 0; }
      // Another model does not have the result of the one before.
      if (board.model !== model) { model = board.model; run = null; }
      button.hidden = !!run;
      const done = !!run && run.done === run.splits;
      final.hidden = !done || !!run.final;
      if (done) final.textContent = `Evaluate your model and ${bestOf(run).label} on the test rows${asked ? `, used ${asked} ${asked === 1 ? "time" : "times"} before` : ""}`;
      if (!run?.done) { prepare(canvas); return desk.say(run ? "training" : ""); }
      const unit = board.model.classes ? "share misclassified" : "RMSE", rows = [...run.models].sort((a, b) => a.mean - b.mean).slice(0, Math.max(3, Math.floor((canvas.clientHeight - 48) / 20))), most = Math.max(...rows.flatMap((one) => one.errors)) * 1.04;
      const sheet = axed(canvas, [0, most], [0, rows.length], [unit], { left: Math.min(canvas.clientWidth * 0.46, 168), after: 56, ticks: [true, false] }), { pen, x, left, right } = sheet, y = (k) => sheet.y(rows.length - k - 0.5), isOwn = ({ name }) => name === "own" || name === "earlier";
      rows.forEach((one, k) => {
        Object.assign(pen, { strokeStyle: color("--grid"), lineWidth: 1 });
        pen.beginPath(); pen.moveTo(left, Math.round(y(k)) + 0.5); pen.lineTo(right, Math.round(y(k)) + 0.5); pen.stroke();
        spots(pen, one.errors.map((v) => [x(v), y(k)]), isOwn(one) ? color(model.color) : color("--soft"), 3, 0.7);
        pen.fillStyle = color("--ink"); pen.fillRect(x(one.mean) - 1, y(k) - 7, 2, 14);
      });
      sheet.axes();
      pen.font = `13px ${getComputedStyle(canvas).fontFamily}`;
      rows.forEach((one, k) => {
        pen.fillStyle = color(isOwn(one) ? "--ink" : "--soft");
        pen.textAlign = "left"; pen.fillText(one.label, 2, y(k) + 4, left - 12);
        pen.textAlign = "right"; pen.fillText(short(one.mean, 3), sheet.width - 2, y(k) + 4);
      });
      desk.say(run.done < run.splits ? `fold ${run.done} of ${run.splits}` : run.final ? `${unit} on ${run.final.unseen} test rows: ${run.final.all.map(([name, error]) => `${name}: ${short(error, 3)}`).join(", ")}${run.final.asked > 1 ? `. Used ${run.final.asked} times, so no longer unseen` : ""}` : `${unit} on validation folds, ${run.splits} folds${same(board.model) ? ". Linear regression is the same model as yours" : ""}`);
    } };
  },
};
