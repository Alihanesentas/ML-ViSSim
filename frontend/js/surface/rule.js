// The form for an algorithm somebody types in.
import { post } from "../core/api.js";
import { element } from "../core/format.js";
import { watchReading, wordButtons } from "./reading.js";
import { state } from "./state.js";

let wordsOpen = false;
const rowsOf = (rule) => 1 + rule.split("\n").reduce((rows, line) => rows + Math.max(1, Math.ceil(line.length / 25)), 0);
/** The numbers chosen so far. They decide what the rule does. */
const numbersOf = (settings) => Object.fromEntries(Object.entries(settings).filter(([, value]) => typeof value === "number"));

/** `onchange(walker, rule, values)` is called when a rule is to be used. */
export function ruleOf(walker, onchange) {
  const { rules, words } = state.catalog, read = element("div", { class: "read", role: "status" });
  const field = element("textarea", {
    "aria-label": "Rule", rows: rowsOf(walker.settings.rule), maxlength: 2000, spellcheck: "false", autocapitalize: "off",
    oninput: () => { field.rows = rowsOf(field.value); }, onchange: () => onchange(walker, field.value),
  }, walker.settings.rule);
  watchReading([field], read, () => post("read_rule", { rule: field.value, settings: numbersOf(walker.settings) }))();
  return element("div", {},
    element("select", { "aria-label": "Begin with a rule", onchange: (event) => { const { rule, parameters } = rules[event.target.value]; onchange(walker, rule, parameters); } },
      element("option", { value: "", disabled: true, selected: true }, "Begin with"), ...rules.map(({ label }, i) => element("option", { value: i }, label))),
    element("label", { class: "wide" }, field), read,
    element("details", { class: "words", open: wordsOpen, ontoggle: (event) => { wordsOpen = event.target.open; } }, element("summary", {}, "Words to use"),
      element("div", {}, ...wordButtons(words.rule, field)),
      element("p", { class: "hint" }, "A name with a line of its own is remembered for the next step. Every other name becomes a number you choose. grad, ∇L, theta, η, -= and w_{t+1} are understood too.")));
}
