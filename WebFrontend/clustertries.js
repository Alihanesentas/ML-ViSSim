// The tabs that try many things at once: many starts, and every number of groups.
import { post } from "./api.js";
import { drawSmall, palette } from "./clusterplane.js";
import { element, short } from "./format.js";
import { plot } from "./plot.js";

const $ = (id) => document.getElementById(id);
const STARTS = { random: ["random points", "var(--run-2)"], spread: ["k-means++", "var(--run-1)"] };
const tries = { starts: {}, counts: {} };

/** What the answer depends on. Everything else may change without a new calculation. */
const DEPENDS = {
  data: ["kind", "rows", "noise", "blobs", "spread", "uneven", "unlike", "stretch", "strays", "data_seed", "added"],
  starts: ["method", "groups", "shape", "narrowest"],
  counts: ["shape", "narrowest"],
};
const keyOf = (what, plan) => JSON.stringify([...DEPENDS.data, ...DEPENDS[what]].map((name) => plan[name]));

/** Fill the tab that is open. `run` is the search on the page, to mark where it stands. */
export function showTries(run, on) {
  if (!$("panel-starts").hidden) load("starts", "try_group_starts", run, on, showStarts);
  if (!$("panel-counts").hidden) load("counts", "score_groups", run, on, showCounts);
}

async function load(what, path, run, on, show) {
  const { plan } = run, key = keyOf(what, plan), kept = tries[what];
  kept.wanted = { run, key };
  if (run.method === "none") return;
  if (kept.key === key) return show(kept.answer, run, on);
  if (kept.working) return;
  kept.working = true;
  $(`${what}-text`).textContent = what === "starts" ? "Calculating the same search from many starts …" : "Calculating one to eight groups, each from ten starts …";
  $(`panel-${what}`).setAttribute("aria-busy", "true");
  try {
    // Start and centres do not matter here, and would be refused if they no longer fit.
    const answer = await post(path, { ...plan, start: "spread", centres: [] });
    Object.assign(kept, { key, answer });
  } catch (error) {
    if (kept.wanted.key === key) return on.onproblem(error.message);
  } finally {
    kept.working = false;
    $(`panel-${what}`).removeAttribute("aria-busy");
  }
  // The settings may have changed in the meantime.
  if (!$(`panel-${what}`).hidden) load(what, path, kept.wanted.run, on, show);
}

function showStarts({ starts, down, results, count, different, best }, run, { onstart }) {
  const stuck = (name) => `${Math.round(starts[name].stuck * count)} of ${count}`;
  const swatch = (name) => element("i", { style: `--run:${STARTS[name][1]}` });
  $("starts-text").replaceChildren("Stuck in a worse result: ", swatch("random"), `${stuck("random")} starts from random points, `, swatch("spread"), `${stuck("spread")} with k-means++. Stuck means ${down ? "an inertia more than 5 % above" : "a log-likelihood per point more than 0.02 below"} the best of all. Click a result to see how it came about.`);
  const lines = Object.entries(STARTS).map(([name, [text, color]]) => ({ name: text, color, points: starts[name].scores.toSorted((a, b) => (down ? a - b : b - a)).map((score, i) => [i + 1, score]) }));
  const mine = run.frames.at(-1).score;
  plot($("starts"), { x: { title: "Starts, from the best to the worst", range: [1, count] }, y: { title: down ? "Inertia at the end" : "Log-likelihood per point at the end" }, lines, references: [{ axis: "y", at: mine, name: "on the page:" }], tooltip: true });
  const list = $("results"), key = JSON.stringify([results, run.plan.start, run.plan.seed]);
  if (list.dataset.of === key && list.dataset.wide === String(list.clientHeight)) return;
  Object.assign(list.dataset, { of: key, wide: list.clientHeight });
  const colors = palette(list);
  list.replaceChildren(...results.map((result, i) => {
    const { start, seed, score, counts, stuck: bad } = result, here = Math.abs(score - mine) < 1e-9 * Math.max(1, Math.abs(best));
    return element("button", { type: "button", "aria-pressed": String(here), title: `Show the start with seed ${seed}`, onclick: () => onstart(start, seed) },
      element("canvas"), element("span", {}, i ? (bad ? "Stuck" : "Nearly as good") : "Best"), element("small", {}, short(score, 5)), element("small", {}, `${counts.random + counts.spread} of ${2 * count} starts`));
  }), ...(different > results.length ? [element("small", { class: "hint" }, `and ${different - results.length} other results`)] : []));
  results.forEach(({ labels, centres }, i) => drawSmall(list.children[i].firstChild, run.points, labels, centres, run.reach, colors));
}

function showCounts({ counts, inertia, silhouette, bic, tries: of }, run, { ongroups }) {
  const now = run.plan.groups, pick = (list, best) => counts[list.indexOf(best(...list.filter((v) => v !== null)))];
  const fewest = pick(bic, Math.min), clearest = pick(silhouette, Math.max);
  $("counts-text").textContent = `Every number of groups from the best of ${of} starts. BIC, for mixtures, is best with ${fewest}; the silhouette, for k-means, with ${clearest}. Click a point to try that number.`;
  const chart = (id, title, list, best) => {
    const points = counts.map((k, i) => [k, list[i]]).filter(([, v]) => v !== null);
    plot($(id), {
      x: { title: "Groups", range: [1, counts.at(-1)] }, y: { title }, lines: [{ name: title, color: "var(--run-1)", points }], cursor: now,
      dots: [{ color: "var(--run-1)", radius: 4, onpick: (k) => ongroups(k), points: points.map(([k, v]) => [k, v, `${k} groups: ${short(v, 5)}`, k !== best]) }],
    });
  };
  chart("by-bic", "BIC, low is good", bic, fewest);
  chart("by-silhouette", "Silhouette, high is good", silhouette, clearest);
  chart("by-inertia", "Inertia, look for the bend", inertia, null);
}
