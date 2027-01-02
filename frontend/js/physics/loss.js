// The total loss as somebody reads it: a list of terms, each with its equation, its weight, its share and its pull.
import { element, short } from "../core/format.js";
import { $, grouped } from "../core/page.js";
import { plot } from "../core/plot.js";
import { slider } from "../core/slider.js";

const COLORS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6", "--violet", "--soft"].map((name) => `var(${name})`);
export const colorOfTerm = (k) => COLORS[k % COLORS.length];
export const SMALL = "Weight decay";
const LOUD = 100;
const LOWEST = 1e-6, HIGHEST = 1e9;

const index = (k) => [...String(k + 1)].map((c) => "₀₁₂₃₄₅₆₇₈₉"[c]).join("");
const L = (k) => `L${index(k)}`;

/** What a term means, in one plain sentence. */
function meaning({ kind, points, at }, counts) {
  if (kind === "measured") return `Mean squared error on the ${counts || ""} training measurements.`;
  if (kind === "law") return `The residual of the equation at ${grouped(points)} collocation points. No measurements are needed there.`;
  const place = Object.entries(at ?? {}).map(([name, value]) => `${name} = ${short(value, 4)}`).join(", ");
  return `A condition ${place ? `at ${place}` : "at one point"}${points > 1 ? `, evaluated at ${grouped(points)} points along it` : ""}.`;
}

/**
 * The rows are built once and then only filled, so that a slider can be dragged while the numbers change.
 * all: { terms, small, counts, onweight(k or null, value, live), onedit(k, change), onremove(k) }
 */
export function buildTerms({ terms, small, counts, onweight, onedit, onremove }) {
  const heads = element("div", { class: "term heads" }, ...["Term", "Its equation, left side = right side", "Points", "Weight", "Share of the loss", "Gradient norm", ""].map((text) => element("span", {}, text)));
  const meters = () => [element("div", { class: "meter cost" }, element("span"), element("i")), element("div", { class: "meter pull" }, element("span"), element("i"))];
  const weight = (k, value, label) => {
    // A weight of 0 turns a term off. The slider goes over powers of ten and leaves 0 to the number.
    const row = slider({ name: `weight${k ?? "-small"}`, label: `Weight of ${label}`, low: LOWEST, high: HIGHEST, fine: true }, Math.max(value, LOWEST), (next, live) => onweight(k, next, live));
    const [, exact, drag] = row.children;
    exact.min = 0;
    exact.value = value;
    exact.addEventListener("change", (event) => { if (exact.valueAsNumber === 0) { event.stopImmediatePropagation(); onweight(k, 0, false); } }, { capture: true });
    return element("div", { class: "weight" }, drag, exact);
  };
  const rows = terms.map((term, k) => element("div", { class: "term", "data-term": k, style: `--run:${colorOfTerm(k)}` },
    element("span", { class: "name" }, element("i", { class: "dot" }), element("input", { type: "text", value: term.name, maxlength: 60, "aria-label": `Name of term ${k + 1}`, onchange: ({ target }) => onedit(k, { name: target.value.trim() || `Term ${k + 1}` }) })),
    element("input", { type: "text", class: "equation", value: term.equation, maxlength: 600, spellcheck: "false", autocapitalize: "off", "aria-label": `Equation of ${term.name}`, onchange: ({ target }) => onedit(k, { equation: target.value }) }),
    term.kind === "measured" || (term.points <= 1 && term.kind === "condition") ? element("span", { class: "points" }, term.kind === "measured" ? String(counts || "–") : "1")
      : element("input", { type: "number", class: "points", min: 1, max: 1000, value: term.points, "aria-label": `Points of ${term.name}`, onchange: ({ target }) => { if (target.reportValidity()) onedit(k, { points: target.valueAsNumber }); } }),
    weight(k, term.weight, term.name), ...meters(),
    element("button", { type: "button", class: "remove", "aria-label": `Remove ${term.name}`, onclick: () => onremove(k) }, "×"),
    element("p", { class: "says" }, `${L(k)}: ${meaning(term, counts)}`)));
  const last = element("div", { class: "term", "data-term": "small", style: `--run:${colorOfTerm(terms.length)}` },
    element("span", { class: "name" }, element("i", { class: "dot" }), element("strong", {}, SMALL)), element("span", { class: "equation" }, "mean of all weights²"), element("span", { class: "points" }, "–"),
    weight(null, small, SMALL), ...meters(), element("span"),
    element("p", { class: "says" }, `${L(terms.length)}: L2 penalty on the network weights, which keeps the curve smooth. 0 switches it off.`));
  $("terms").replaceChildren(heads, ...rows, last);
}

/** The numbers of one step. `weights` are those on the page: while one is dragged the sum follows at once. */
export function fillTerms({ names, weights, used, parts, pulls, step, dragged }) {
  const costs = parts.map((part, k) => (used[k] ? weights[k] * part : 0)), total = costs.reduce((sum, v) => sum + v, 0), most = Math.max(...pulls.map((v) => v ?? 0), 0);
  const shown = weights.flatMap((w, k) => (w && used[k] ? [k] : []));
  const row = (inside) => shown.flatMap((k, i) => [i ? " + " : "", element("span", { style: `--run:${colorOfTerm(k)}`, title: names[k] }, ...inside(k))]);
  $("sum").replaceChildren("L = ", ...row((k) => [`${short(weights[k], 3)}·`, element("var", {}, L(k))]));
  $("numbers-now").replaceChildren(`${dragged ? "with the new weights" : `Step ${step}`}: `, ...row((k) => [`${short(weights[k], 3)}·${short(parts[k], 3)}`]), " = ", element("strong", {}, short(total, 4)));
  $("terms").querySelectorAll("[data-term]").forEach((node, k) => {
    const on = weights[k] > 0 && used[k], [cost, pull] = node.querySelectorAll(".meter");
    node.classList.toggle("off", !on);
    cost.firstChild.textContent = on ? `${short(costs[k], 3)}, ${short((100 * costs[k]) / (total || 1), 2)} %` : `not used, error ${short(parts[k], 3)}`;
    cost.lastChild.style.setProperty("--part", `${on ? (100 * costs[k]) / (total || 1) : 0}%`);
    pull.firstChild.textContent = on && !dragged ? short(pulls[k], 3) : "–";
    pull.lastChild.style.setProperty("--part", `${on && !dragged && most ? (100 * pulls[k]) / most : 0}%`);
  });
  const heard = shown.filter((k) => names[k] !== SMALL).sort((a, b) => pulls[b] - pulls[a]), [loud] = heard, quiet = heard.at(-1);
  // At the ground of a valley all pulls hold each other, so only the beginning tells who leads.
  $("drowned").textContent = !dragged && heard.length > 1 && pulls[loud] > LOUD * pulls[quiet] ? `At this step the gradient of “${names[loud]}” is ${pulls[quiet] ? `${short(pulls[loud] / pulls[quiet], 2)} times as large as that of` : "the only one, with nothing from"} “${names[quiet]}”.` : "";
}

/** Every term and its pull, over the steps. */
export function drawTerms({ names, method, frames, weighted, step, used, time }) {
  const some = names.flatMap((_, k) => (weighted && !(used[k] && method.weights[k]) ? [] : [k]));
  const much = (k) => (weighted ? method.weights[k] : 1), x = { title: "Step", range: [0, frames.at(-1)] };
  $("curve-keys").replaceChildren(...some.map((k) => element("span", { style: `--run:${colorOfTerm(k)}` }, element("i"), names[k])));
  const lines = (list, of) => list.map((k) => ({ name: names[k], color: colorOfTerm(k), points: frames.map((at, i) => [at, of(k, i)]).filter(([, v]) => v > 0) }));
  plot($("sizes"), { x, y: { title: weighted ? "Weighted loss terms" : "Unweighted loss terms", log: true }, cursor: step, tooltip: true, time, lines: lines(some, (k, i) => much(k) * method.parts[i][k]) });
  plot($("pulls"), { x, y: { title: "Gradient norm of each term", log: true }, cursor: step, tooltip: true, time, lines: lines(some.filter((k) => used[k] && method.weights[k]), (k, i) => method.pulls[i][k]) });
}
