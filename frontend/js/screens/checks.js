import { element, short } from "../core/format.js";
import { ApiError } from "../core/api.js";
import { goodness, goodnessOf } from "./shared.js";

const TEST = { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: false };
const part = (v) => `${short(100 * v, 2)} %`;
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;


// Every check says what it asks, when it can be asked, and gives its answer in words: { says, odd }. odd marks what somebody should look at.
// Those that are done at once run by themselves, the others wait for a press.
const CHECKS = [
  { name: "slope", asks: "Is the slope right that it learns from?", when: () => true, async run({ model }, ask) {
    const { weights, size, off, worst, exact, measured, without } = await ask("check_slope", { at: model.ended });
    if (off === null) return { odd: true, says: "The cost has no value next to where the training ended, so there is nothing to compare with." };
    if (off > 1e-4 * Math.max(1, size)) return { odd: true, says: `Not everywhere. For ${worst} the formula gives ${short(exact)} and a measurement ${short(measured)}. At a kink, as abs and max have one, both can be right.` };
    return { says: `Yes. For all ${weights} weights it agrees with the change of the cost over tiny steps, to ${short(off, 2)}.${without ? ` ${without} could not be measured.` : ""}` };
  } },
  { name: "rest", asks: "Has the training come to rest?", when: () => true, run({ model }) {
    const { cost, stop } = model.run, last = cost.length - 1, before = cost[Math.floor(0.9 * last)], fell = (before - cost[last]) / Math.abs(before || 1);
    if (stop === "diverged") return { odd: true, says: `No. The numbers ran away after step ${last}.` };
    if (stop === "flat") return { says: `Yes. After ${last} steps the cost is flat.` };
    if (fell > 0.05 && cost[last] <= 1e-6 * cost[0]) return { says: `Nearly. It still falls, but the cost is already down to ${part(cost[last] / cost[0])} of what it was at the start.` };
    return fell > 0.05 ? { odd: true, says: `Not yet. In the last tenth of the steps the cost still fell by ${part(fell)}. More steps can help.` } : { says: `Nearly. In the last tenth of the steps the cost changed by ${part(Math.abs(fell))}.` };
  } },
  { name: "rows", asks: "Does it know more than its own rows?", when: ({ target }) => target, run({ model, table }) {
    const { classes, chance } = model, [run] = model.at(model.last), [own, fresh] = [table, table.fresh].map(({ columns, y }) => goodness(y, Array.from(run.predict(columns, y.length), chance), classes).share);
    const says = `${goodnessOf(own, classes)} on the ${table.y.length} rows it learned from, and ${goodnessOf(fresh, classes)} on ${table.fresh.y.length} it has never seen.`;
    return own - fresh > 0.1 ? { odd: true, says: `${says} So it has learned some of its rows by heart.` } : { says };
  } },
  { name: "truth", asks: "Is it the solution?", when: ({ equation, model }) => equation && model.truth, run({ model, table, equation }) {
    const [run] = model.at(model.last), count = table.y.length, said = run.predict(table.columns, count), real = model.truth(table.columns, count);
    const size = Math.sqrt(real.reduce((sum, v) => sum + v * v, 0)) || 1, off = Math.sqrt(real.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0)) / size;
    return { odd: off > 0.05, says: `Its curve is ${part(off)} away from a solution that was ${equation.solution === "Known solution" ? "given" : "calculated without a network"}.` };
  } },
  { name: "law", asks: "Does the law hold between the places it learned at?", when: ({ model, equation }) => equation && model.run.trust, run({ model }) {
    const { broken, missed, place } = model.run.trust, where = Object.entries(place ?? {}).map(([name, v]) => `${name} = ${short(v, 3)}`).join(", ");
    return { odd: broken > 0.05 || missed > 0.05, says: `At new places it is broken by ${part(broken)} of its largest term at most${where ? `, at ${where}` : ""}. The conditions are missed by ${part(missed)}.` };
  } },
  { name: "others", asks: "Would another start end at the same answer?", press: true, when: ({ equation }) => !equation, async run({ model }, ask) {
    const { own, others } = await ask("check_starts", { at: model.ended }), there = others.filter(Boolean), offs = there.map(({ off }) => off), best = Math.min(...there.map(({ cost }) => cost));
    if (!there.length) return { odd: true, says: "From all other starts the numbers ran away." };
    return { odd: Math.max(...offs) > 0.2 || best < 0.9 * own.cost, says: `${there.length} trainings from other first weights: their answers are ${part(Math.min(...offs))} to ${part(Math.max(...offs))} away from yours. The best of them costs ${short(best, 3)}, yours ${short(own.cost, 3)}.` };
  } },
  { name: "networks", asks: "Do other networks find the same solution?", press: true, when: ({ equation }) => equation, async run({ model }, ask) {
    const { others } = await ask("check_equation", { found: model.ended }), offs = others.map(({ far }) => far), against = others.filter((one) => one.against).length;
    return offs.length ? { odd: against > 0, says: `${offs.length} others are ${part(Math.min(...offs))} to ${part(Math.max(...offs))} away from it.${against ? ` ${against} of them fulfil the equations as well as yours, so one of you is wrong.` : ""}` } : { odd: true, says: "No other network came to an end." };
  } },
  { name: "splits", asks: "Was it luck with the rows?", press: true, when: ({ target }) => target, async run({ model: { classes } }, ask) {
    const { splits } = await ask("begin_test", { test: TEST }), own = [], usual = [];
    for (let split = 0; split < splits; split++) { const { models } = await ask("test_split", { test: TEST, split, rivals: ["guess"] }); own.push(models[0].error); usual.push(models[1].error); }
    return { odd: Math.max(...own) > mean(usual), says: classes ? `Trained ${splits} times, each time without other rows: ${part(Math.min(...own))} to ${part(Math.max(...own))} of those are wrong. Always saying the larger class gives ${part(mean(usual))}.` : `Trained ${splits} times, each time without other rows: the error on those is ${short(Math.min(...own), 3)} to ${short(Math.max(...own), 3)}. Always saying the mean gives ${short(mean(usual), 3)}.` };
  } },
];

/** What speaks for the model somebody has built, what against it, and what nobody has looked at. */
export const checks = {
  name: "checks", title: "Checks", group: "The model", about: "What speaks for the model, and what against it.", takes: ["table", "model"],
  open(host, desk) {
    const list = element("div", { class: "checks" });
    host.append(list);
    let model, rows = [];
    async function run(one, board) {
      one.button.hidden = true;
      one.out.textContent = "…";
      const begun = performance.now();
      let told;
      try { told = await one.run(board, desk.ask); } catch (error) { if (!(error instanceof ApiError)) throw error; told = { odd: true, says: error.message }; }
      if (board.model !== model) return;
      one.out.textContent = told.says;
      one.node.classList.toggle("odd", !!told.odd);
      one.time.textContent = `${short((performance.now() - begun) / 1000, 2)} s`;
      one.done = true;
      desk.trouble(one.name, told.odd ? `${one.asks} ${told.says}` : null);
      say();
    }
    const say = () => { const done = rows.filter((one) => one.done).length, odd = rows.filter(({ node }) => node.classList.contains("odd")).length; desk.say(`${done} of ${rows.length} done${odd ? `, ${odd} to look at` : ""}`); };
    return { show(board) {
      // Another model has other answers.
      if (board.model === model) return;
      model = board.model;
      for (const { name } of rows) desk.trouble(name, null);
      rows = CHECKS.filter(({ when }) => when(board)).map((check) => {
        const out = element("p", {}), time = element("small", {}), button = element("button", { type: "button", onclick: () => run(one, board) }, "Check"), node = element("section", {}, element("h3", {}, check.asks), time, button, out), one = { ...check, node, out, time, button };
        button.hidden = !check.press;
        return one;
      });
      list.replaceChildren(...rows.map(({ node }) => node), element("p", { class: "open" }, board.equation ? "Nobody has checked whether this is the law you meant, or what the network says outside its range." : "Nobody has checked whether the table is right, or what the model says outside the values it has seen."));
      for (const one of rows) if (!one.press) run(one, board);
      say();
    } };
  },
};
