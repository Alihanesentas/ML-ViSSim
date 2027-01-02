// The data on the desk of the lab, for a page that is shown in it. Alone in its window a page has none and makes its own.
// The lab puts a function `given` on the frame, and calls the event "given" in the page whenever the data have changed.

/** The requests whose answer depends on the data of a page. */
const WANT = /^(run_lab\/|ask_lab\/|lab_numbers\/|find_groups|try_group_starts|score_groups|learn_border|judge_border|begin_diffusion|begin_gan|train_network|train_many|train_algorithms|train_splits)/;

/** What the lab gives this page: { names, rows, target, y }, or nothing. */
export function context() {
  try { return window.frameElement?.given?.() ?? null; } catch { return null; /* Another site has framed this page. */ }
}

export const withContext = (path, body) => { const given = WANT.test(path) ? context() : null; return given ? { ...body, given } : body; };

let count = 0;
/** Another number for every change of the data, for whoever keeps answers. */
export const stamp = () => count;
window.addEventListener("given", () => { count++; });

/** Calls whoever has to calculate again. */
export const onContext = (again) => window.addEventListener("given", () => again());
