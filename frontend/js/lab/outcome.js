// How the whole run has ended, and where theory puts the limit of a setting: backend/core/outcome.py.
import { element } from "../core/format.js";

/** One quiet line: what the watched number has done, and the limit with its formula beside it. */
export function showOutcome(host, outcome) {
  const limit = outcome?.limit;
  host.hidden = !outcome;
  host.dataset.kind = outcome?.kind ?? "";
  host.replaceChildren(
    ...(outcome?.kind ? [element("b", {}, `${outcome.title}. `), `${outcome.says} `] : []),
    ...(limit ? [element("span", { class: limit.inside ? "" : "over" }, limit.says), ` ${limit.why}`] : []),
  );
}
