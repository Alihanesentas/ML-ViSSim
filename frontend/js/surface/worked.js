// The formula of a step with its numbers, and the walks as a notebook to take along.
import { ApiError, post } from "../core/api.js";
import { element } from "../core/format.js";
import { $, algorithm, nameOf, state } from "./state.js";

const MANY = 20; // steps that are asked for at once
const parts = new WeakMap(); // for every run: the parts of its steps that are here or on their way
let chosenRun = 0;

/** What the backend needs to walk the same way again. */
const asked = (run) => ({ ...run.made, start: [run.w0[0], run.w1[0]], algorithm: run.walker.algorithm, hyperparameters: run.walker.settings });

function partOf(run, step) {
  if (!parts.has(run)) parts.set(run, new Map());
  const known = parts.get(run), first = Math.floor((step - 1) / MANY) * MANY;
  if (!known.has(first)) known.set(first, post("worked_steps", { ...asked(run), first, count: MANY }).then((part) => ({ first, ...part })));
  return known.get(first);
}

/** The step that led to where the ball stands. At the start it is the one that comes next. */
export async function showWorked(step) {
  const { runs } = state;
  chosenRun = Math.min(chosenRun, runs.length - 1);
  $("worked-for").hidden = runs.length < 2;
  $("worked-for").replaceChildren(...runs.map((run, k) => element("label", {},
    element("input", { type: "radio", name: "worked-for", checked: k === chosenRun, onchange: () => { chosenRun = k; showWorked(state.shown.step); } }), element("span", {}, nameOf(run.walker)))));
  const run = runs[chosenRun], k = Math.max(1, Math.min(step, run.steps));
  $("worked").style.setProperty("--run", `var(${run.walker.color})`);
  if (!run.steps) return say("This walk begins where the ground is flat, so there is no step.");
  let part;
  try {
    part = await partOf(run, k);
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    parts.get(run).clear();
    return say(error.message);
  }
  // Meanwhile the ball may stand somewhere else, or another run is asked for.
  if (state.runs !== runs || state.shown.step !== step || runs[chosenRun] !== run) return;
  if (!part.can_show) return say(`${algorithm(run.walker).label} compares many places in every step, too many numbers to write out. The notebook holds all of its lines.`);
  const lines = part.steps[k - 1 - part.first] ?? [];
  $("worked-note").textContent = step ? `Step ${k}: how the ball came here.` : "Step 1, which comes next.";
  $("worked").replaceChildren(...lines.map(written));
}

function say(text) {
  $("worked-note").textContent = text;
  $("worked").replaceChildren();
}

/** One line: the formula, the same with its numbers, and what comes out. */
function written({ name, formula, numbers, value, note }) {
  const result = element("b", {}, value);
  return element("li", {},
    element("div", { class: "rule" }, element("var", {}, name), " = ", formula, ...(note ? [element("small", {}, note)] : [])),
    element("div", { class: "sum" }, ...(numbers.length === 2
      ? [element("span", {}, element("i", {}, "w0"), numbers[0]), element("span", {}, element("i", {}, "w1"), numbers[1])]
      : numbers.map((text) => element("span", {}, text))), element("span", {}, "= ", result)));
}

/** Save the walks as they are shown. The file needs nothing of this app. */
export async function saveNotebook() {
  const { runs } = state, [first] = runs;
  const content = await post("notebook", {
    ...first.made, start: [first.w0[0], first.w1[0]], max_steps: $("max-steps").valueAsNumber,
    walkers: runs.map((run) => ({ name: nameOf(run.walker), algorithm: run.walker.algorithm, hyperparameters: run.walker.settings })),
  });
  const url = URL.createObjectURL(new Blob([`${JSON.stringify(content, null, 1)}\n`], { type: "application/x-ipynb+json" }));
  element("a", { href: url, download: "ml-vissim.ipynb" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
