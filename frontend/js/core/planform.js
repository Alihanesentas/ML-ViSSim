// The settings of a page that trains on a shape: sliders, choices and a text, and all of them in the address.
import { element } from "./format.js";
import { strokesFromText, strokesToText } from "./sketch.js";
import { slider } from "./slider.js";

export const pick = (name, label, more = {}) => ({ name, label, pick: true, ...more });
export const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
export const whole = { whole: true }, fine = { fine: true };
export const TEXT = { name: "text", label: "Text", words: true, when: (plan) => plan.shape === "text" };

/** One setting: a list to choose from, or a slider with a number. `options` holds the names for the list. */
export function row(control, value, options, set) {
  const { label } = control;
  if (!control.pick) return slider(control, value, set);
  return element("label", { class: "row", "data-name": control.name }, label, element("select", { "aria-label": label, onchange: (event) => set(event.target.value) },
    ...options.map((c) => element("option", { value: c.name, selected: c.name === value }, c.label))));
}

/** Whether a value from elsewhere, such as the address, is allowed for a setting. */
export const fits = (control, value, options) => (control.pick ? options.some((c) => c.name === value)
  : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value)));

/** groups: for every id of an element the controls in it. A control may say `when` it is shown. */
export function showForm(groups, plan, choices, onset) {
  for (const [id, controls] of Object.entries(groups)) {
    document.getElementById(id).replaceChildren(...controls.filter(({ when }) => !when || when(plan)).map((control) => {
      const { name, label } = control, set = (value) => { plan[name] = value; onset(name); };
      if (control.words) return element("label", { class: "row", "data-name": name }, label, element("input", { type: "text", value: plan[name], maxlength: choices.most_letters, spellcheck: "false", pattern: "[A-Za-z0-9 +.!?\\-]*[A-Za-z0-9+.!?\\-][A-Za-z0-9 +.!?\\-]*", required: true, title: "Letters from A to Z, digits or + - . ! ?", oninput: (event) => { if (event.target.checkValidity()) set(event.target.value.toUpperCase()); }, onchange: (event) => event.target.reportValidity() }));
      return row(control, plan[name], choices[name], set);
    }));
  }
}

/** Keep the settings in the address, with the strokes of a drawing. */
export function remember(plan, drawing) {
  const kept = plan.shape === "drawing" ? { ...plan, drawing: strokesToText(drawing) } : plan;
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(kept))}`);
}

/** Take what fits from the address into `plan`, and give back the strokes of a drawing. */
export function recall(groups, plan, choices) {
  const usual = plan.shape;
  let drawing = [];
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    for (const control of Object.values(groups).flat()) {
      const value = kept[control.name];
      const good = control.words ? typeof value === "string" && /^[A-Z0-9 +.!?-]{1,8}$/.test(value) && value.trim() : fits(control, value, choices[control.name]);
      if (good) plan[control.name] = value;
    }
    drawing = strokesFromText(kept.drawing ?? "");
  } catch {
    // An address from elsewhere, or none.
  }
  if (plan.shape === "drawing" && !drawing.length) plan.shape = usual;
  return drawing;
}
