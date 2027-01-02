import { element as el, short } from "../core/format.js";

const gd = (learning_rate) => [{ algorithm: "GradientDescent", settings: { learning_rate } }];
const surface = (formula, a, b, rate = 0.05) => ({
  formula, loss: "", weights: { a, b }, steps: 100, walkers: gd(rate),
});
const curve = (formula, weights, extra = {}) => ({
  formula, loss: "(p - y)^2 / 2", data: { formula: "sin(1.5 x)", features: 1, rows: 60,
    noise: 0.35, validation: 0.25, seed: 2 }, weights, walkers: [{ algorithm: "Adam",
    settings: { learning_rate: 0.03 } }], steps: 300, show: "fit", ...extra,
});
const flexible = () => curve("sum(i, 1, 12, w[i]*sin(i*x)) + c", { c: 0 });
const unit = (b) => curve("relu(a*x + b)", { a: 1, b }, {
  data: { formula: "relu(2*x)", features: 1, noise: 0.03, seed: 2 },
});
const saddle = "a^2 - b^2 + b^4";
const bowl = "a^2 + b^2";
const cases = [
  ["Vanishing gradient", "Distinguish saturation from a good fit. At step 0 check the gradient and cost, then move a out of the flat tail.",
    surface("(tanh(a) - 1)^2 + b^2", -12, 0), surface("(tanh(a) - 1)^2 + b^2", 0, 0)],
  ["Exploding gradient", "Watch the norm grow across steps on a steep axis. Cap the gradient at 1 and compare the trajectory. Clipping can still leave oscillations.",
    surface("30*a^2 + b^2", 1, 1), { ...surface("30*a^2 + b^2", 1, 1), clip: 1 }],
  ["Overfitting", "Seek falling training cost while validation rises. Compare with early stopping after 10 steps without improvement. A gap alone is inconclusive.",
    flexible(), { ...flexible(), patience: 10 }],
  ["Underfitting", "Look for curvature left in the residuals on both splits. Give the line a sine term and compare validation cost.",
    curve("a*x + b", { a: 1, b: 0 }), curve("a*x + b + c*sin(1.5*x)", { a: 1, b: 0, c: 0 })],
  ["Saddle point", "A zero gradient need not mean a minimum. Inspect both axes at the origin. Nudge b off zero and follow the descent.",
    surface(saddle, 0, 0), surface(saddle, 0, 0.1)],
  ["Dead ReLU", "Inspect a unit that is off for every input. Check for unchanged weights. Raise its bias so some inputs activate it.",
    unit(-5), unit(0)],
  ["Unstable learning rate", "Watch the sign of a and the cost on successive steps. Reduce the rate from 1.05 to 0.05 on the same bowl.",
    surface(bowl, 1, 1, 1.05), surface(bowl, 1, 1)],
  ["GAN mode collapse", "In GAN, draw separated clusters. Increase the generator rate and track missing clusters in Modes over several steps. Retry at a lower rate and compare coverage as well as distance."],
];

export function failureLab(anchor, launch) {
  const select = el("select", { "aria-label": "Failure case" }, ...cases.map(([name]) => el("option", {}, name)));
  const guide = el("div"), reading = el("p", { class: "hint" });
  const panel = el("details", { id: "failure-lab" }, el("summary", {}, "Failure Lab"), select, guide, reading);
  anchor.after(panel);
  function describe() {
    const [name, goal, trial, recovery] = cases[select.selectedIndex];
    const run = (label, plan) => el("button", { type: "button", onclick: () =>
      launch(name + " · " + label, structuredClone(plan), goal) }, label);
    guide.replaceChildren(el("p", { class: "hint" }, goal), ...(trial
      ? [run("Try failure", trial), run("Try recovery", recovery)]
      : [el("a", { href: "gan.html", target: "_blank", rel: "noopener" }, "Open GAN ↗")]));
    reading.hidden = !trial;
  }
  select.onchange = describe;
  describe();
  return (result, step) => {
    const run = result.runs[0], k = Math.min(step, run.cost.length - 1);
    reading.textContent = `Current run · ${run.name} · step ${k} · cost ${short(run.cost[k])} · gradient norm ${short(run.slope[k])}`
      + (run.valid ? ` · validation ${short(run.valid[k])}` : "");
  };
}
