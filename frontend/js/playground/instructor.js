import { element as el } from "../core/format.js";
import { EXAMPLES } from "./examples.js";

const storage = "lab.assignment.latest.v1";
const choices = EXAMPLES.filter(([name]) => [
  "Linear regression with three columns", "Damped oscillation", "A neural network as a formula",
  "Logistic regression", "Robust regression",
].includes(name));
function validate({ version, example, seed, steps, task, question, maximum }) {
  if (version !== 1 || !choices.some(([name]) => name === example)
      || !Number.isInteger(seed) || seed < 0 || seed > 99
      || !Number.isInteger(steps) || steps < 10 || steps > 2000
      || ![task, question].every(s => typeof s === "string" && s.trim() && s.length <= 500)
      || !(maximum === null || Number.isFinite(maximum))) throw Error("Check assignment fields.");
  return { version, example, seed, steps, task, question, maximum };
}
function download(name, value) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }));
  el("a", { href: url, download: name + ".json" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function instructor(anchor, state, launch, request) {
  const status = el("p", { class: "hint", role: "status" });
  const button = (label, action) => el("button", { type: "button", onclick: async () => {
    try { await action(); } catch (error) { status.textContent = error.message; }
  } }, label);
  const fields = el("fieldset");
  fields.style.minWidth = "0";
  function field(label, input) {
    fields.append(el("label", {}, label, input));
    input.style.width = "100%";
    return input;
  }
  const example = field("Experiment", el("select", {}, ...choices.map(([name]) => el("option", {}, name))));
  const text = () => el("textarea", { maxlength: 500, rows: 2 });
  const task = field("Task", text()), question = field("Prediction question", text());
  const number = (value) => el("input", { type: "number", step: "any", value });
  const seed = field("Locked seed (0–99)", number(2)), steps = field("Locked steps (10–2000)", number(100));
  const maximum = field("Optional pass rule · first final training cost ≤", number(""));
  const config = () => validate({ version: 1, example: example.value, seed: seed.valueAsNumber,
    steps: steps.valueAsNumber, task: task.value, question: question.value,
    maximum: maximum.value || maximum.validity.badInput ? maximum.valueAsNumber : null });
  const file = el("input", { type: "file", accept: ".json" });
  file.style.maxWidth = "100%";
  fields.append(button("Export assignment", () => download("assignment", config())), file,
    button("Load assignment", async () => {
      const source = file.files[0];
      if (!source || source.size > 16384) throw Error("Choose an assignment JSON under 16 KB.");
      const c = validate(JSON.parse(await source.text()));
      for (const [key, input] of Object.entries({ example, task, question, seed, steps, maximum })) input.value = c[key] ?? "";
      prediction.value = "";
      status.textContent = "Read the task and predict before starting.";
    }));
  const prediction = text();
  prediction.style.width = "100%";
  let active;
  function lock(on) {
    fields.disabled = prediction.disabled = on;
    for (const id of ["steps-control", "data-controls", "more-controls", "weights", "shuffle", "take"]) {
      document.getElementById(id).inert = on;
    }
  }
  const locked = plan => JSON.stringify([plan.weights, plan.formula, plan.loss, plan.data]);
  function start() {
    const assignment = config(), answer = prediction.value.trim();
    if (!answer) throw Error("Enter your prediction first.");
    const preset = choices.find(([name]) => name === assignment.example)[2];
    launch(assignment, structuredClone(preset));
    active = { assignment, answer, plan: state.plan, initial: locked(state.plan) };
    lock(true);
    status.textContent = "Initial weights, seed and steps locked. Try changing optimizer settings.";
  }
  function save() {
    if (!active) throw Error("Start an assignment first.");
    const { assignment, answer, plan } = active, run = state.result?.runs[0];
    if (!run || document.body.hasAttribute("aria-busy") || state.plan !== plan || locked(plan) !== active.initial || plan.turn ||
        plan.data.kind !== "made" || plan.data.seed !== assignment.seed || plan.steps !== assignment.steps ||
        JSON.stringify(request(plan)) !== JSON.stringify(state.asked)) throw Error("Wait for training or restart the assignment.");
    const cost = run.cost.at(-1), pass = run.stop === "diverged" || assignment.maximum === null || !Number.isFinite(cost)
      ? null : cost <= assignment.maximum;
    const report = { assignment, prediction: answer, algorithm: plan.walkers[0].algorithm,
      settings: plan.walkers[0].settings,
      training: Object.fromEntries(["batch", "l1", "l2", "clip", "patience", "pieces"].map(key => [key, plan[key]])),
      step: run.cost.length - 1, cost, stop: run.stop, pass };
    localStorage.setItem(storage, JSON.stringify(report));
    status.textContent = `Saved locally · cost ${cost} · ${pass === null ? "Ungraded" : pass ? "Rule met" : "Rule not met"}`;
  }
  const panel = el("details", { id: "instructor-mode" }, el("summary", {}, "Instructor Mode"),
    el("p", { class: "hint" }, "Use public task text only. No names. Assignment files exclude predictions and results. Only the latest report is kept in this browser."),
    fields, el("label", {}, "Your prediction", prediction), button("Start assignment", start),
    button("Save result", save), button("Export latest report", () => {
      const report = localStorage.getItem(storage);
      if (!report) throw Error("No local result yet.");
      download("report", JSON.parse(report));
    }), button("End assignment", () => {
      lock(false);
      active = null;
      prediction.value = "";
      status.textContent = "Unlocked.";
    }), button("Forget report", () => {
      localStorage.removeItem(storage);
      status.textContent = "Local report removed.";
    }), status);
  anchor.after(panel);
}
