// The quiet line under a drawing: what the methods in it were checked against, and how well they agree.

import { element } from "./format.js";
import { REFERENCES } from "./references.js";

const PAGE = "https://github.com/Alihanesentas/ML-ViSSim/blob/main/docs/validation.md";
const line = element("p", { id: "checked", class: "hint" });

/** For every method its key in `references.js` and, if a page can show several, its name. Those that
 * were checked in the same way share a sentence. */
export function showChecked(...methods) {
  const told = new Map();
  for (const { name, subject } of methods) {
    const [text, place] = REFERENCES[subject] ?? [];
    if (text) told.set(text, { place, names: new Set([...(told.get(text)?.names ?? []), name]) });
  }
  const parts = [...told].map(([text, { place, names }]) => [place, names.has(undefined) ? text : `${[...names].join(", ")}: ${text[0].toLowerCase()}${text.slice(1)}`]);
  // Pages say it again for every frame. The link must not change under a finger.
  const key = JSON.stringify(parts);
  if (line.dataset.key === key) return;
  line.dataset.key = key;
  line.replaceChildren(...parts.flatMap(([place, text]) => [element("a", {
    href: `${PAGE}#${place}`, target: "_blank", rel: "noopener", title: "Opens the list of all comparisons, with their errors and limits",
  }, text), " "]));
  if (!line.isConnected) document.getElementById("record").prepend(line);
}
