import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { firstOf, goodness, goodnessOf, heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`, percent = (v) => `${(100 * v).toFixed(1)} %`;

/** A formula for y, put together term by term. */
export const finder = {
  name: "finder", title: "Find a formula", group: "Methods on your table", about: "Searches for a short formula that fits your table.", takes: ["table", "target"], time: true,
  acts: [{ label: "Use as my model", act: (does, _settings, screen) => screen.use(does) }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "What the formula says against the true y" });
    host.append(canvas);
    let found, last;
    const at = (step) => found.steps[Math.min(step, found.steps.length - 1)];
    /** The terms with a weight in front of each. */
    const typed = ({ terms }) => ["w0", ...terms.map((term, k) => `w${k + 1}*${term.includes("/") ? `(${term})` : term}`)].join(" + ");
    return {
      use: (does) => found && does.useFormula(typed(at(last)), Object.fromEntries(at(last).weights.map((w, k) => [`w${k}`, w])), "the found formula"),
      async show({ table, step }) {
        const answer = await desk.ask("find_formula");
        if (answer !== found) { found = answer; desk.steps(found.best); }
        last = step = Math.min(step, found.best);
        const { terms, new: said } = at(step), { pen, width, height } = prepare(canvas), ys = firstOf(table.fresh.y, said), [low, high] = heights(table.y);
        if (width < 60 || height < 60) return;
        const left = 38, x = (v) => left + ((width - left - 8) * (v - low)) / (high - low), y = (v) => height - 24 - ((height - 32) * (v - low)) / (high - low);
        Object.assign(pen, { font: "12px Barlow, system-ui, sans-serif", strokeStyle: color("--line"), lineWidth: 1 });
        pen.beginPath(); pen.moveTo(x(low), y(low)); pen.lineTo(x(high), y(high)); pen.stroke();
        Object.assign(pen, { fillStyle: color("--run-2"), globalAlpha: 0.8 });
        ys.forEach((v, i) => { pen.beginPath(); pen.arc(x(v), Math.min(Math.max(y(said[i]), 4), height - 22), 2.25, 0, 7); pen.fill(); });
        pen.globalAlpha = 1;
        pen.fillStyle = color("--soft"); pen.textAlign = "right"; pen.fillText(short(high, 2), left - 6, y(high) + 8); pen.fillText(short(low, 2), left - 6, y(low)); pen.fillText("true y", width - 8, height - 5);
        pen.textAlign = "left"; pen.fillText("the formula", left + 4, 12);
        desk.say(`${terms.length === 1 ? "1 term" : `${terms.length} terms`}, ${goodnessOf(goodness(ys, said).share)} on new rows${step === found.best && found.best < found.steps.length - 1 ? ". One more is not worth its weight" : ""}`);
      },
      math({ step }) {
        if (!found) return null;
        const { terms, weights, offers } = at(step), more = found.steps[step + 1];
        return [
          { lead: "The formula so far, as least squares have set its weights", rows: ["1", ...terms].map((text, k) => ({ key: `term ${k}`, bare: true, text, numbers: "", value: weights[k] })) },
          { lead: `Which of ${found.offered} terms comes next: how much of the ups and downs of y each could explain now`, rows: offers.map(({ text, gain }) => ({ key: `offer ${text}`, text, numbers: percent(gain), value: gain, best: more?.terms.at(-1) === text })) },
          { lead: "What a formula costs: how far off it is, and a price for every weight. The lowest one is the best", rows: found.steps.map((one, k) => ({ key: `price ${k}`, bare: true, words: true, text: `${k} terms`, numbers: percent(one.seen), value: one.price, best: k === found.best })) },
        ];
      },
    };
  },
};
