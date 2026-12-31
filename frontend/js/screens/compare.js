import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";

const color = (name) => `rgb(${cssColor(name)})`, TEST = { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: true };

/** The model against ready ones, on rows none of them has learned from. */
export const compare = {
  name: "compare", title: "Compare", group: "The model", about: "Your model against ready ones, on rows none of them has seen.", takes: ["table", "model", "target"],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "The error of every model on rows it has not learned from" }), button = element("button", { type: "button", class: "begin" }, "Test it against ready models");
    host.append(canvas, button);
    let run, model;
    button.addEventListener("click", async () => {
      const about = await desk.ask("begin_test", { test: TEST }), mine = run = { done: 0, splits: about.splits, models: [{ name: "own", label: "Your model" }, ...(model.earlier ? [{ name: "earlier", label: "Your model before" }] : []), ...about.ready].map((one) => ({ ...one, errors: [] })) };
      for (let split = 0; split < about.splits && run === mine; split++) {
        const { models } = await desk.ask("test_split", { test: TEST, split, rivals: about.ready.map(({ name }) => name) });
        if (model.earlier) models.splice(1, 0, (await desk.ask("test_split", { test: TEST, split, rivals: [] }, true)).models[0]);
        models.forEach(({ error }, k) => { const one = mine.models[k]; one.errors.push(error); one.mean = one.errors.reduce((a, b) => a + b, 0) / one.errors.length; });
        mine.done++;
        desk.again();
      }
    });
    return { show(board) {
      // Another model does not have the result of the one before.
      if (board.model !== model) { model = board.model; run = null; }
      button.hidden = !!run;
      const { pen, width, height } = prepare(canvas);
      if (!run?.done) return desk.say(run ? "learning" : "");
      const rows = [...run.models].sort((a, b) => a.mean - b.mean).slice(0, Math.max(3, Math.floor(height / 22))), tall = Math.min(height / rows.length, 34), most = Math.max(...rows.flatMap((one) => one.errors)) * 1.04, left = Math.min(width * 0.46, 160);
      pen.font = "13px Barlow, system-ui, sans-serif";
      rows.forEach((one, k) => {
        const own = one.name === "own" || one.name === "earlier", y = tall * (k + 0.5), x = (v) => left + ((width - left - 48) * v) / most, tone = own ? color(model.color) : color("--soft");
        pen.fillStyle = own ? color("--ink") : color("--soft"); pen.textAlign = "left"; pen.fillText(one.label, 0, y + 4);
        pen.textAlign = "right"; pen.fillText(short(one.mean, 3), width - 2, y + 4);
        Object.assign(pen, { fillStyle: tone, globalAlpha: 0.55 });
        for (const v of one.errors) { pen.beginPath(); pen.arc(x(v), y, 3, 0, 7); pen.fill(); }
        pen.globalAlpha = 1; pen.fillStyle = color("--ink"); pen.fillRect(x(one.mean) - 1, y - 8, 2, 16);
      });
      desk.say(run.done < run.splits ? `split ${run.done} of ${run.splits}` : `error on new rows, ${run.splits} splits`);
    } };
  },
};
