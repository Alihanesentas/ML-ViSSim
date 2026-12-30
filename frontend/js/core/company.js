// Who takes part in a picture: at its upper right the names with their colours, a plus that brings one more,
// and, for who wants them, the numbers of the present step.
import { drawing, element } from "./format.js";
import { $ } from "./page.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const KEPT = "numbers-in-the-picture";
/** Numbers that are open at first would hide much of a small picture. */
const wanted = () => { try { const kept = localStorage.getItem(KEPT); return kept ? kept === "on" : innerWidth > 640; } catch { return innerWidth > 640; } };
let open = wanted(), cells = [], again = () => {}, rowsNow = () => [];

/** Opens or closes the numbers, and remembers that. */
export function turnNumbers() {
  open = !open;
  try { localStorage.setItem(KEPT, open ? "on" : "off"); } catch { /* Then the next visit begins as usual. */ }
  again();
}

/**
 * members: [{ name, color, leave }], where `leave` takes one out and is null for the last one
 * what: what the plus does, in words
 * menu: the choices of the plus, as options, or null when there is no more room
 * join: gets what was chosen
 * heads, numbers: what the numbers of a step are called, and a function that gives a row of texts for every member
 */
export function showCompany(all) {
  const { members, what, menu, join, heads = [], numbers = () => [] } = all;
  again = () => showCompany(all);
  rowsNow = numbers;
  const host = $("company"), kept = host.contains(document.activeElement) && document.activeElement.dataset.part;
  const plus = element("label", { class: "plus", title: what, hidden: !menu }, icon("M12 5v14M5 12h14"), element("select", {
    "aria-label": what, "data-part": "plus", onchange: ({ target }) => { const { value } = target; target.value = ""; join(value); },
  }, element("option", { value: "", disabled: true, selected: true }, what), ...(menu ?? [])));
  const turn = heads.length ? [element("button", { type: "button", class: "turn", "data-part": "turn", "aria-expanded": String(open), title: "The numbers of this step, in the picture (N)", onclick: turnNumbers }, "Numbers")] : [];
  const some = open && heads.length > 0;
  cells = some ? members.map(() => heads.map(() => element("td"))) : [];
  host.classList.toggle("open", some);
  host.replaceChildren(element("div", { class: "keys-of" }, ...turn, plus), ...(members.length ? [element("table", {},
    ...(some ? [element("thead", {}, element("tr", {}, ...heads.map((head) => element("th", { scope: "col" }, head)), element("th"), element("th")))] : []),
    element("tbody", {}, ...members.map(({ name, color, leave }, i) => element("tr", { style: `--run:var(${color})` },
      ...(cells[i] ?? []),
      element("th", { scope: "row" }, name, element("i", { class: "dot" })),
      element("td", { class: "end" }, ...(leave ? [element("button", { type: "button", class: "leave", "aria-label": `Take ${name} out`, title: "Take it out", onclick: leave }, icon("M7 7l10 10M17 7 7 17"))] : [])))))) ] : []));
  showNumbersIn();
  document.getElementById("stage").style.setProperty("--company", `${host.offsetHeight}px`);
  if (kept) host.querySelector(`[data-part=${kept}]`)?.focus();
}

/** Writes the numbers of the present step, if they are open. */
export function showNumbersIn() {
  if (cells.length) rowsNow().forEach((row, i) => row.forEach((text, k) => { if (cells[i]) cells[i][k].textContent = text; }));
}
