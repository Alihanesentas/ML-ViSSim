// The hyperparameters of the built-in models. Every change gives another surface.
import { post } from "./api.js";
import { element } from "./format.js";
import { slider } from "./slider.js";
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
  const fits = (h) => {
    const value = kept?.[h.name];
    return h.options ? h.options.some((o) => o.name === value) : Number.isFinite(value) && value >= h.low && value <= h.high && (!h.whole || Number.isInteger(value));
  };
  return Object.fromEntries(model.hyperparameters.filter(fits).map((h) => [h.name, kept[h.name]]));
}

/** The controls of a model: `now(name)` is a value, `set(name, value, live, choice)` takes a new one. */
export function controlsOf(model, now, set) {
  // Some settings mean something only together with another one.
  return model.hyperparameters.filter((h) => !h.only || now(h.only[0]) === h.only[1]).map((h) => {
    if (!h.options) return slider(h, now(h.name), (value, live) => set(h.name, value, live, false));
    return element("label", { class: "row" }, h.label, element("select", {
      "aria-label": h.label, onchange: (event) => set(h.name, event.target.value, false, true),
    }, ...h.options.map((o) => element("option", { value: o.name, selected: o.name === now(h.name) }, o.label))));
  });
}

/** Show the controls of the chosen model. `onchange` gets whether a handle is being dragged. */
export function showSettings(onchange) {
  const model = kind();
  $("model-settings").hidden = !model?.hyperparameters.length;
  if (!model) return;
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
