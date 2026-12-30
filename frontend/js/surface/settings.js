// The hyperparameters of the built-in models. Every change gives another surface.
import { post } from "../core/api.js";
import { element } from "../core/format.js";
import { slider } from "../core/slider.js";
import { $, state } from "./state.js";

/** The entry of the catalog for the chosen model, whatever its settings are. */
export const kind = () => state.catalog.models.find((m) => m.name === $("model").value);

const changedOnes = (model) => Object.fromEntries(Object.entries(state.settings[model.name] ?? {}).filter(([name, value]) => model.settings[name] !== value));

/** Ask the backend for the chosen model with the chosen settings. */
export async function configured() {
  const model = kind(), settings = changedOnes(model);
  return Object.keys(settings).length ? post("configure_model", { model: model.name, settings }) : model;
}

/** What an address keeps of the settings, and how they come back from there. */
export const keptSettings = () => changedOnes(kind());
export function readSettings(model, kept) {
  return Object.fromEntries(model.hyperparameters.filter((h) => fits(h, kept?.[h.name])).map((h) => [h.name, kept[h.name]]));
}

/** Some settings mean something only together with another one. */
export const wanted = (settings, now) => settings.filter(({ only, unless }) => (!only || now(only[0]) === only[1]) && (!unless || now(unless[0]) !== unless[1]));

/** Whether a value from elsewhere, such as an address, can be the value of a setting. */
export const fits = (h, value) => (h.options ? h.options.some((o) => o.name === value) : Number.isFinite(value) && value >= h.low && value <= h.high && (!h.whole || Number.isInteger(value)));

export const choice = (h, value, onset) => element("label", { class: "row", "data-name": h.name }, h.label, element("select", { "aria-label": h.label, onchange: (event) => onset(event.target.value) },
  ...h.options.map((o) => element("option", { value: o.name, selected: o.name === value }, o.label))));

/** The options of a menu with algorithms, parted by their families. */
export function menuOf(algorithms, chosen) {
  const families = [...new Set(algorithms.map((a) => a.family))];
  return families.map((label) => element("optgroup", { label }, ...algorithms.filter((a) => a.family === label).map((a) => element("option", { value: a.name, selected: a.name === chosen, "data-about": a.description }, a.label))));
}

/** The controls of a model: `now(name)` is a value, `set(name, value, live, choice)` takes a new one. */
export function controlsOf(model, now, set) {
  return wanted(model.hyperparameters, now).map((h) => (h.options
    ? choice(h, now(h.name), (value) => set(h.name, value, false, true))
    : slider(h, now(h.name), (value, live) => set(h.name, value, live, false))));
}

/** Show the controls of the chosen model. `onchange` gets whether a handle is being dragged. */
export function showSettings(onchange) {
  const model = kind();
  $("model-settings").hidden = !model?.hyperparameters.length;
  // A function of one's own has none, and those of the model before it must not stay behind.
  if (!model) return $("model-controls").replaceChildren();
  const now = (name) => state.settings[model.name]?.[name] ?? model.settings[name];
  const set = (name, value, live, choice) => {
    (state.settings[model.name] ??= {})[name] = value;
    $("model-defaults").disabled = !Object.keys(changedOnes(model)).length;
    onchange(live);
    if (choice) showSettings(onchange);
  };
  $("model-controls").replaceChildren(...controlsOf(model, now, set));
  $("model-defaults").disabled = !Object.keys(changedOnes(model)).length;
  $("model-defaults").onclick = () => {
    delete state.settings[model.name];
    showSettings(onchange);
    onchange(false);
  };
}
