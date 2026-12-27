// The tabs that try many things on the same points: all methods, and many values of one setting.
import { ApiError, post } from "../core/api.js";
import { drawEnd } from "./plane.js";
import { element, short } from "../core/format.js";
import { $, bytes } from "../core/page.js";
import { plot } from "../core/plot.js";

/** The setting that decides most about each method, and the values to try. */
const SETTINGS = {
  street: { name: "cost", label: "Price of a mistake (C)", values: [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000], log: true },
  nearest: { name: "neighbours", label: "Neighbours to ask", values: [1, 2, 3, 5, 7, 10, 15, 25, 40, 60, 100], log: true },
  tree: { name: "depth", label: "Cuts in a row at most", values: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12] },
  forest: { name: "depth", label: "Cuts in a row at most", values: [1, 2, 3, 4, 5, 6, 8, 10, 12] },
  ada: { name: "trees", label: "Cuts that vote", values: [1, 2, 4, 8, 15, 30, 60, 120, 200], log: true },
  gradient: { name: "depth", label: "Cuts in a row at most", values: [1, 2, 3, 4, 5, 6, 8, 10, 12] },
};
const POINTS = ["kind", "rows", "noise", "wrong", "data_seed", "apart", "added"];
const kept = { all: {}, setting: {} };
const percent = (part) => (part === null ? "–" : `${(100 * part).toFixed(1)} %`);

/** The pictures have to be drawn again, for the page has another size. */
export const forget = () => { kept.all.drawn = null; };

/** Fill the tab that is open. on: { onmethod, onvalue, onproblem, labels } */
export function showTrials(run, on) {
  const { plan, method } = run, setting = SETTINGS[plan.method];
  $("tab-setting").hidden = !setting;
  if (!setting && !$("panel-setting").hidden) return $("tab-progress").click();
  if (method === "none") {
    for (const what of ["all", "setting"]) $(`${what}-text`).textContent = "Both classes need points first.";
    return;
  }
  const points = Object.fromEntries(POINTS.map((name) => [name, plan[name]]));
  if (!$("panel-all").hidden) {
    // Every method with the settings that are on the page.
    const { method: _, ...rest } = plan;
    load("all", rest, on.labels.map(({ name }) => ({ ...plan, method: name })), run, on, showAll);
  }
  if (!$("panel-setting").hidden) {
    const { [setting.name]: _, ...rest } = plan;
    load("setting", { ...rest, points }, setting.values.map((value) => ({ ...plan, [setting.name]: value })), run, on, showSetting);
  }
}

/** Asks for one after the other, so that each answer is there at once, also without a server. */
async function load(what, depends, plans, run, on, show) {
  const mine = kept[what], key = JSON.stringify(depends);
  mine.now = { run, on };
  if (mine.key === key) return show(mine, run, on);
  Object.assign(mine, { key, plans, answers: [], drawn: null });
  show(mine, run, on);
  if (mine.working) return;
  mine.working = true;
  try {
    while (mine.answers.length < mine.plans.length) {
      const asked = mine.key, plan = mine.plans[mine.answers.length];
      const answer = await post("judge_border", plan).catch((error) => {
        if (!(error instanceof ApiError) || error.status !== 400) throw error;
        return { problem: error.message };
      });
      if (asked !== mine.key) continue;
      mine.answers.push({ plan, ...answer, field: answer.field && new Int16Array(bytes(answer.field).buffer) });
      if (!$(`panel-${what}`).hidden) show(mine, mine.now.run, mine.now.on);
    }
  } catch (error) {
    mine.key = null;
    if (!(error instanceof ApiError)) throw error;
    on.onproblem(error.message);
  } finally {
    mine.working = false;
  }
}

function showAll(mine, run, on) {
  const { answers, plans } = mine, list = $("ends"), tested = answers.filter((a) => a.test !== null && !a.problem);
  const best = tested.length ? Math.max(...tested.map((a) => a.test)) : null, name = (method) => on.labels.find((m) => m.name === method).label;
  const winners = tested.filter((a) => a.test === best).map((a) => name(a.plan.method));
  $("all-text").textContent = answers.length < plans.length ? `${answers.length} of ${plans.length} methods have learned these points …`
    : best === null ? "Without points for the test nobody knows which border is best." : `Best in this test: ${winners.join(", ")}, with ${percent(best)}. With other points it may be another one: try another seed.`;
  if (mine.drawn !== mine.key) list.replaceChildren();
  mine.drawn = mine.key;
  for (const answer of answers.slice(list.children.length)) {
    const { method } = answer.plan, canvas = element("canvas", { "aria-hidden": "true" });
    list.append(element("button", { type: "button", "data-method": method, onclick: () => mine.now.on.onmethod(method) }, canvas, name(method), element("small", {}, answer.problem ? "not on these points" : `${percent(answer.test)} in the test`)));
    if (answer.field) drawEnd(canvas, answer, run, method);
  }
  for (const button of list.children) button.setAttribute("aria-pressed", button.dataset.method === run.plan.method);
}

function showSetting(mine, run, on) {
  const { name, label, log } = SETTINGS[run.plan.method], { answers, plans } = mine, good = answers.filter((a) => !a.problem);
  const line = (key, title, color) => ({ name: title, color, points: good.filter((a) => a[key] !== null).map((a) => [a.plan[name], 100 * a[key]]) });
  const lines = [line("train", "learned points", "var(--run-5)"), line("test", "test", "var(--run-3)")].filter((l) => l.points.length);
  const tested = good.filter((a) => a.test !== null), best = tested.length ? Math.max(...tested.map((a) => a.test)) : null;
  const where = tested.filter((a) => a.test === best).map((a) => short(a.plan[name]));
  $("setting-text").textContent = answers.length < plans.length ? `${label}: ${answers.length} of ${plans.length} values tried …`
    : best === null ? `${label}. Without points for the test nobody knows which value is best.` : `${label}: best in this test at ${where.join(", ")}, with ${percent(best)}. Choose a dot to use its value.`;
  plot($("setting"), {
    x: { title: label, log }, y: { title: "Right answers in %" }, lines,
    dots: lines.map(({ points, color, name: title }) => ({ points: points.map(([x, y]) => [x, y, `${short(x)}: ${y.toFixed(1)} % (${title})`]), color, radius: 4, onpick: (value) => on.onvalue(name, value) })),
    references: [{ axis: "x", at: run.plan[name], name: "now" }], legend: true,
  });
}
