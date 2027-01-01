import { element, short } from "../core/format.js";
import { ApiError } from "../core/api.js";
import { goodness, goodnessOf } from "./shared.js";

const TEST = { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: false };
const part = (v) => `${short(100 * v, 2)} %`;
// A check that has to calculate waits until nobody changes the model any more.
const QUIET = 300;
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;


// Every check says what it asks, when it can be asked, and gives its answer in words: { says, odd }. odd marks what somebody should look at.
// Those that are done at once run by themselves, the others wait for a press.
const CHECKS = [
  { name: "slope", asks: "Gradient check", waits: true, when: () => true, async run({ model }, ask) {
    const { weights, size, off, worst, exact, measured, without } = await ask("check_slope", { at: model.ended });
    if (off === null) return { odd: true, says: "The cost is not finite next to the final weights, so finite differences are not possible." };
    if (off > 1e-4 * Math.max(1, size)) return { odd: true, says: `Largest difference at ${worst}: ${short(exact)} analytic, ${short(measured)} finite differences. At a kink, as in abs or max, both can be correct.` };
    return { says: `Analytic and finite-difference gradients agree to ${short(off, 2)} for all ${weights} weights.${without ? ` ${without} could not be measured.` : ""}` };
  } },
  { name: "rest", asks: "Convergence", when: () => true, run({ model }) {
    const { cost, stop } = model.run, last = cost.length - 1, before = cost[Math.floor(0.9 * last)], fell = (before - cost[last]) / Math.abs(before || 1);
    if (stop === "diverged") return { odd: true, says: `Diverged after step ${last}.` };
    if (stop === "flat") return { says: `Converged after ${last} steps.` };
    if (fell > 0.05 && cost[last] <= 1e-6 * cost[0]) return { says: `The cost is still falling, but is down to ${part(cost[last] / cost[0])} of its initial value.` };
    return fell > 0.05 ? { odd: true, says: `Not converged: the cost fell by ${part(fell)} in the last tenth of the steps. More steps can help.` } : { says: `The cost changed by ${part(Math.abs(fell))} in the last tenth of the steps.` };
  } },
  { name: "exact", asks: "Exact minimum", when: ({ model }) => model.exact, run({ model }) {
    const { cost, unique, weights } = model.exact, mine = model.costs.at(-1), over = (mine - cost) / Math.max(Math.abs(cost), 1e-12), some = Object.entries(weights).slice(0, 4).map(([name, w]) => `${name} = ${short(w, 4)}`).join(", ");
    const says = `The cost is quadratic in the weights. Its minimum from the normal equations is ${short(cost, 5)}${unique ? ` at ${some}${Object.keys(weights).length > 4 ? ", …" : ""}` : ", reached by more than one set of weights"}.`;
    return { odd: over > 0.01 && mine - cost > 1e-9, says: `${says} ${model.run.name} is at ${short(mine, 5)}${over < 1e-6 ? ", the same" : `, ${part(over)} above it`}.` };
  } },
  { name: "rows", asks: "Generalization", when: ({ target }) => target, run({ model, table }) {
    const { classes, chance } = model, [run] = model.at(model.last), other = table.valid ?? table.fresh, [own, fresh] = [table, other].map(({ columns, y }) => goodness(y, Array.from(run.predict(columns, y.length), chance), classes).share);
    const says = `${goodnessOf(own, classes)} on ${table.y.length} training rows, ${goodnessOf(fresh, classes)} on ${other.y.length} ${table.valid ? "validation" : "test"} rows.`;
    return own - fresh > 0.1 ? { odd: true, says: `${says} The model overfits.` } : { says };
  } },
  { name: "truth", asks: "Error against the solution", when: ({ equation, model }) => equation && model.truth, run({ model, table, equation }) {
    const [run] = model.at(model.last), count = table.y.length, said = run.predict(table.columns, count), real = model.truth(table.columns, count);
    const size = Math.sqrt(real.reduce((sum, v) => sum + v * v, 0)) || 1, off = Math.sqrt(real.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0)) / size;
    return { odd: off > 0.05, says: `Relative L2 error ${part(off)} against the ${equation.solution === "Known solution" ? "given" : "numerical"} solution.` };
  } },
  { name: "law", asks: "Residual at new points", when: ({ model, equation }) => equation && model.run.trust, run({ model }) {
    const { broken, missed, place } = model.run.trust, where = Object.entries(place ?? {}).map(([name, v]) => `${name} = ${short(v, 3)}`).join(", ");
    return { odd: broken > 0.05 || missed > 0.05, says: `Largest residual ${part(broken)} of the largest term${where ? `, at ${where}` : ""}. Conditions violated by ${part(missed)}.` };
  } },
  { name: "others", asks: "Sensitivity to the initialization", press: true, when: ({ equation }) => !equation, async run({ model }, ask) {
    const { own, others } = await ask("check_starts", { at: model.ended }), there = others.filter(Boolean), offs = there.map(({ off }) => off), best = Math.min(...there.map(({ cost }) => cost));
    if (!there.length) return { odd: true, says: "All runs from other initial weights diverged." };
    return { odd: Math.max(...offs) > 0.2 || best < 0.9 * own.cost, says: `${there.length} runs from other initial weights: predictions differ by ${part(Math.min(...offs))} to ${part(Math.max(...offs))}. Best cost ${short(best, 3)}, yours ${short(own.cost, 3)}.` };
  } },
  { name: "networks", asks: "Agreement with other networks", press: true, when: ({ equation }) => equation, async run({ model }, ask) {
    const { others } = await ask("check_equation", { found: model.ended }), offs = others.map(({ far }) => far), against = others.filter((one) => one.against).length;
    return offs.length ? { odd: against > 0, says: `${offs.length} other networks differ by ${part(Math.min(...offs))} to ${part(Math.max(...offs))}.${against ? ` ${against} of them reach a residual as low as yours, so at least one solution is wrong.` : ""}` } : { odd: true, says: "No other network converged." };
  } },
  { name: "splits", asks: "Cross-validation", press: true, when: ({ target }) => target, async run({ model: { classes } }, ask) {
    const { splits } = await ask("begin_test", { test: TEST }), own = [], usual = [];
    for (let split = 0; split < splits; split++) { const { models } = await ask("test_split", { test: TEST, split, rivals: ["guess"] }); own.push(models[0].error); usual.push(models[1].error); }
    return { odd: Math.max(...own) > mean(usual), says: classes ? `${splits} folds: ${part(Math.min(...own))} to ${part(Math.max(...own))} misclassified. Majority class: ${part(mean(usual))}.` : `${splits} folds: validation error ${short(Math.min(...own), 3)} to ${short(Math.max(...own), 3)}. Mean baseline: ${short(mean(usual), 3)}.` };
  } },
];

/** What speaks for the model somebody has built, what against it, and what nobody has looked at. */
export const checks = {
  name: "checks", title: "Checks", group: "Model", about: "Gradient check, convergence, generalization and more.", takes: ["table", "model"],
  open(host, desk) {
    const list = element("div", { class: "checks" });
    host.append(list);
    let model, rows = [];
    async function run(one, board) {
      one.button.hidden = true;
      one.out.textContent = "…";
      let told;
      if (one.waits) await new Promise((done) => { setTimeout(done, QUIET); });
      if (board.model !== model) return;
      const begun = performance.now();
      try { told = await one.run(board, desk.ask); } catch (error) { if (!(error instanceof ApiError)) throw error; told = { odd: true, says: error.message }; }
      if (board.model !== model) return;
      one.out.textContent = told.says;
      one.node.classList.toggle("odd", !!told.odd);
      one.time.textContent = `${short((performance.now() - begun) / 1000, 2)} s`;
      one.done = true;
      desk.trouble(one.name, told.odd ? `${one.asks} ${told.says}` : null);
      say();
    }
    const say = () => { const done = rows.filter((one) => one.done).length, odd = rows.filter(({ node }) => node.classList.contains("odd")).length; desk.say(`${done} of ${rows.length} done${odd ? `, ${odd} flagged` : ""}`); };
    return { show(board) {
      // Another model has other answers.
      if (board.model === model) return;
      model = board.model;
      for (const { name } of rows) desk.trouble(name, null);
      rows = CHECKS.filter(({ when }) => when(board)).map((check) => {
        const out = element("p", {}), time = element("small", {}), button = element("button", { type: "button", onclick: () => run(one, board) }, "Run"), node = element("section", {}, element("h3", {}, check.asks), time, button, out), one = { ...check, node, out, time, button };
        button.hidden = !check.press;
        return one;
      });
      list.replaceChildren(...rows.map(({ node }) => node), element("p", { class: "open" }, board.equation ? "Not checked: whether this is the intended equation, and the solution outside the domain." : "Not checked: whether the data is correct, and predictions outside the range of the data."));
      for (const one of rows) if (!one.press) run(one, board);
      say();
    } };
  },
};
