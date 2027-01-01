// The form for a function somebody types in: its text, its parameters and the range to look at.
import { get, post } from "../core/api.js";
import { element } from "../core/format.js";
import { watchReading, wordButtons } from "./reading.js";
import { fill } from "../core/slider.js";
import { $, state } from "./state.js";

/** Whether the surface belongs to an own function. */
export const isOwn = () => $("model").value === "own";

/** Read a function that comes from an address, or null if it is no function. */
export function readOwn(kept) {
  const numbers = (list) => Array.isArray(list) && list.length === 2 && list.every(Number.isFinite);
  if (typeof kept?.formula !== "string" || typeof kept.loss !== "string" || !numbers(kept.window?.w0) || !numbers(kept.window?.w1)) return null;
  const parameters = Object.fromEntries(Object.entries(kept.parameters ?? {}).filter(([, value]) => Number.isFinite(value)));
  return { formula: kept.formula, loss: kept.loss, parameters, window: { w0: kept.window.w0, w1: kept.window.w1 } };
}

/** Ask the backend for a model of the draft, or of the function that is shown. */
export async function defineOwn() {
  try {
    const draft = state.draft ?? state.own, model = await post("define_function", draft);
    // The loss is kept while the function does not use it, in case an x comes back.
    return { model, own: { formula: draft.formula, loss: draft.loss, parameters: model.parameters, window: model.window } };
  } catch (error) {
    $("own-problem").textContent = error.message;
    $("own-formula").setAttribute("aria-invalid", "true");
    throw error;
  }
}

/** Show the function that has just been drawn. */
export function showOwn() {
  $("own").hidden = !isOwn();
  if (!isOwn()) return;
  const { own, model } = state;
  $("own-problem").textContent = "";
  $("own-formula").removeAttribute("aria-invalid");
  $("own-formula").value = own.formula;
  $("own-loss").value = own.loss;
  $("own-loss-part").hidden = model.task === null;
  $("own-losses").value = state.catalog.losses.some((l) => l.formula === own.loss) ? own.loss : "";
  for (const axis of ["w0", "w1"]) own.window[axis].forEach((value, i) => { $(`own-${axis}-${i}`).value = value; });
  // While a slider moves, only the numbers change.
  const key = JSON.stringify(own);
  if (key !== explained) { clearTimeout(waiting); waiting = setTimeout(() => { explained = key; explain(); }, 100); }
  // A slider that is being dragged must not be replaced.
  const names = Object.keys(own.parameters);
  if ($("own-parameters").contains(document.activeElement) && names.join() === [...$("own-parameters").children].map((row) => row.dataset.name).join()) return;
  $("own-parameters").replaceChildren(...names.map((name) => slider(name, own.parameters[name])));
}

let changed, explain, explained, waiting;
function slider(name, value) {
  const most = nice(2 * Math.abs(value) || 1);
  const drag = element("input", { type: "range", min: -most, max: most, step: most / 200, value, "aria-label": `Parameter ${name}` });
  const exact = element("input", { type: "number", step: "any", required: true, value, "aria-label": `Value of ${name}` });
  const set = (number, live) => {
    draft().parameters[name] = number;
    changed({ live });
  };
  fill(drag);
  drag.addEventListener("input", () => { fill(drag); exact.value = drag.valueAsNumber; set(drag.valueAsNumber, true); });
  exact.addEventListener("change", () => {
    if (!exact.reportValidity()) return;
    drag.value = exact.valueAsNumber;
    fill(drag);
    set(exact.valueAsNumber, false);
  });
  return element("div", { class: "parameter", "data-name": name }, element("span", {}, name), drag, exact);
}

/** The next round number: 1, 2 or 5 times a power of ten. */
function nice(value) {
  const unit = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 5, 10].map((n) => n * unit).find((n) => n >= value * 0.999);
}

/** What the form says, which is not drawn yet and may be wrong. */
const draft = () => (state.draft ??= structuredClone(state.own));

/** `onchange` gets { live } while a slider moves and { moved } when another place is shown. */
export function connectOwn(onchange) {
  changed = onchange;
  const { functions, losses, words } = state.catalog;
  const fields = [$("own-formula"), $("own-loss")];
  explain = watchReading(fields, $("own-read"), () => post("read_function", { ...(state.draft ?? state.own), formula: fields[0].value, loss: fields[1].value }), $("own-problem"));
  $("own-words").append(...wordButtons(words.function, fields[0]));
  $("own-begin").append(...functions.map(({ label }, i) => element("option", { value: i }, label)));
  $("own-losses").append(...losses.map(({ label, formula }) => element("option", { value: formula }, label)));
  $("own-begin").addEventListener("change", (event) => {
    const { label, ...own } = functions[event.target.value];
    event.target.value = "";
    state.draft = structuredClone(own);
    changed({ moved: true });
  });
  $("own-random").addEventListener("click", async () => {
    // A made-up surface has no loss of its own. The present one stays, in case an x comes back.
    const { loss } = draft();
    await onchange({ moved: true, first: async () => { state.draft = { ...await get("made_up_function", { seed: Math.floor(Math.random() * 2 ** 31) }), loss }; } });
  });
  $("own-formula").addEventListener("change", (event) => { draft().formula = event.target.value; changed({}); });
  $("own-formula").addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    event.target.dispatchEvent(new Event("change"));
  });
  $("own-loss").addEventListener("change", (event) => { draft().loss = event.target.value; changed({}); });
  $("own-losses").addEventListener("change", (event) => { draft().loss = event.target.value; changed({}); });
  for (const axis of ["w0", "w1"]) {
    for (const i of [0, 1]) {
      $(`own-${axis}-${i}`).addEventListener("change", (event) => {
        if (!event.target.reportValidity()) return;
        draft().window[axis][i] = event.target.valueAsNumber;
        changed({ moved: true });
      });
    }
  }
}
