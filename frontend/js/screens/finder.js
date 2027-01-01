import { element, short } from "../core/format.js";
import { readPlaces } from "../core/paper.js";
import { cssColor } from "../core/theme.js";
import { againstTruth, firstOf, goodness, goodnessOf, heights, spots } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`, percent = (v) => `${(100 * v).toFixed(1)} %`;

/** A formula for y, put together term by term. */
export const finder = {
  name: "finder", title: "Formula search", group: "Methods", about: "Forward selection of terms, scored by BIC.", takes: ["table", "target"], time: true,
  acts: [{ label: "Use as my model", act: (does, _settings, screen) => screen.use(does) }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Predicted against true y" });
    host.append(canvas);
    readPlaces(canvas);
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
        const { terms, new: said } = at(step), ys = firstOf((table.valid ?? table.fresh).y, said);
        againstTruth(canvas, heights(table.y), ({ pen, x, within }) => spots(pen, ys.map((v, i) => [x(v), within(said[i])]), color("--run-1"), 2.25));
        desk.say(`${terms.length === 1 ? "1 term" : `${terms.length} terms`}, ${goodnessOf(goodness(ys, said).share)} on ${table.valid ? "validation" : "test"} rows${step === found.best && found.best < found.steps.length - 1 ? ", lowest BIC" : ""}`);
      },
      math({ step }) {
        if (!found) return null;
        const { terms, weights, offers } = at(step), more = found.steps[step + 1];
        return [
          { lead: "Coefficients, least squares", rows: ["1", ...terms].map((text, k) => ({ key: `term ${k}`, bare: true, text, numbers: "", value: weights[k] })) },
          { lead: `Next term, by explained residual variance. ${found.offered} candidates`, rows: offers.map(({ text, gain }) => ({ key: `offer ${text}`, text, numbers: percent(gain), value: gain, best: more?.terms.at(-1) === text })) },
          { lead: "BIC by number of terms, lowest is best", rows: found.steps.map((one, k) => ({ key: `price ${k}`, bare: true, words: true, text: `${k} terms`, numbers: percent(one.seen), value: one.price, best: k === found.best })) },
        ];
      },
    };
  },
};
