// Who takes part in a picture: at its upper right a plus that brings one more, and the names with their colours.
import { drawing, element } from "./format.js";
import { $ } from "./page.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));

/**
 * members: [{ name, color, leave }], where `leave` takes one out and is null for the last one
 * what: what the plus does, in words
 * menu: the choices of the plus, as options, or null when there is no more room
 * join: gets what was chosen
 */
export function showCompany({ members, what, menu, join }) {
  const host = $("company"), kept = host.contains(document.activeElement) && document.activeElement.dataset.part;
  const plus = element("label", { class: "plus", title: what, hidden: !menu }, icon("M12 5v14M5 12h14"), element("select", {
    "aria-label": what, "data-part": "plus", onchange: ({ target }) => { const { value } = target; target.value = ""; join(value); },
  }, element("option", { value: "", disabled: true, selected: true }, what), ...(menu ?? [])));
  host.replaceChildren(element("div", { class: "keys-of" }, plus), ...(members.length ? [element("ul", {}, ...members.map(({ name, color, leave }) => element("li", { style: `--run:var(${color})` },
    element("span", {}, name), element("i", { class: "dot" }),
    leave ? element("button", { type: "button", class: "leave", "aria-label": `Take ${name} out`, title: "Take it out", onclick: leave }, icon("M7 7l10 10M17 7 7 17")) : element("i", { class: "none" }))))] : []));
  document.getElementById("stage").style.setProperty("--company", `${host.offsetHeight}px`);
  if (kept) host.querySelector(`[data-part=${kept}]`)?.focus();
}
