// Who takes part in a picture: at its upper right a plus that brings one more, and the names with their colours.
// Beside the plus, "Numbers" shows or hides the numbers of the steps, which stand in the picture itself.
import { drawing, element } from "./format.js";
import { $ } from "./page.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const KEPT = "numbers-in-the-picture";
const wanted = () => { try { return localStorage.getItem(KEPT) !== "off"; } catch { return true; } };

/** Whether the numbers of the steps are wanted. It is remembered for the next visit. */
export const numbers = { on: wanted() };

/** Shows or hides them. `change` gets what is wanted from now on. */
export function turnNumbers(change) {
  numbers.on = !numbers.on;
  try { localStorage.setItem(KEPT, numbers.on ? "on" : "off"); } catch { /* Then the next visit begins as usual. */ }
  document.querySelector("#company .turn")?.setAttribute("aria-pressed", numbers.on);
  change(numbers.on);
}

/**
 * members: [{ name, color, leave }], where `leave` takes one out and is null for the last one
 * what: what the plus does, in words
 * menu: the choices of the plus, as options, or null when there is no more room
 * join: gets what was chosen
 * turn: what to do when somebody turns the numbers on or off, if this picture has some
 */
export function showCompany({ members, what, menu, join, turn }) {
  const host = $("company"), kept = host.contains(document.activeElement) && document.activeElement.dataset.part;
  const plus = element("label", { class: "plus", title: what, hidden: !menu }, icon("M12 5v14M5 12h14"), element("select", {
    "aria-label": what, "data-part": "plus", onchange: ({ target }) => { const { value } = target; target.value = ""; join(value); },
  }, element("option", { value: "", disabled: true, selected: true }, what), ...(menu ?? [])));
  const button = turn ? [element("button", { type: "button", class: "turn", "data-part": "turn", "aria-pressed": String(numbers.on), title: "Writes w0 and w1 beside the steps, and more of them from nearer (N)", onclick: () => turnNumbers(turn) }, "Numbers")] : [];
  host.replaceChildren(element("div", { class: "keys-of" }, ...button, plus), ...(members.length ? [element("ul", {}, ...members.map(({ name, color, leave }) => element("li", { style: `--run:var(${color})` },
    element("span", {}, name), element("i", { class: "dot" }),
    leave ? element("button", { type: "button", class: "leave", "aria-label": `Take ${name} out`, title: "Take it out", onclick: leave }, icon("M7 7l10 10M17 7 7 17")) : element("i", { class: "none" }))))] : []));
  document.getElementById("stage").style.setProperty("--company", `${host.offsetHeight}px`);
  if (kept) host.querySelector(`[data-part=${kept}]`)?.focus();
}
