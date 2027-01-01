// The tabs that try many things at once: many starts, and every number of groups.
import { stamp } from "../core/context.js";
import { post } from "../core/api.js";
import { drawSmall, palette } from "./plane.js";
import { element, short } from "../core/format.js";
import { plot } from "../core/plot.js";

const $ = (id) => document.getElementById(id);
const STARTS = { random: ["random points", "var(--run-2)"], spread: ["k-means++", "var(--run-1)"] };
const tries = { starts: {}, counts: {} };

/** What the answer depends on. Everything else may change without a new calculation. */
const DEPENDS = {
  data: ["kind", "rows", "noise", "blobs", "spread", "uneven", "unlike", "stretch", "strays", "data_seed", "added"],
  starts: ["method", "groups", "shape", "narrowest"],
  counts: ["shape", "narrowest"],
};
const MOST = 8;
const keyOf = (what, plan) => JSON.stringify([stamp(), ...[...DEPENDS.data, ...DEPENDS[what]].map((name) => plan[name])]);

/** Fill the tab that is open. `run` is the search on the page, to mark where it stands. */
export function showTries(run, on) {
  if (!$("panel-starts").hidden) load("starts", run, on, showStarts);
  if (!$("panel-counts").hidden) load("counts", run, on, showCounts);
}

/** The requests, and how their answers come together. Each takes a few seconds at most, also without a server. */
const ASK = {
  async starts(plan, wanted, onpart) {
    onpart(await post("try_group_starts", plan), true);
  },
  async counts(plan, wanted, onpart) {
    const parts = [], { added, rows, kind } = plan, most = Math.min(MOST, kind === "own" ? added.length : rows + added.length);
    for (let groups = 1; groups <= most && wanted(); groups++) {
      parts.push(await post("score_groups", { ...plan, groups }));
      onpart([...parts], groups === most);
    }
  },
};

async function load(what, run, on, show) {
  const { plan } = run, key = keyOf(what, plan), kept = tries[what], panel = $(`panel-${what}`);
  if (run.method === "none") return;
  kept.now = { run, on };
  if (kept.key === key) return void (kept.answer && show(kept.answer, run, on));
  Object.assign(kept, { key, answer: null });
  $(`${what}-text`).textContent = what === "starts" ? "Running the same algorithm from many starts …" : "Testing one to eight clusters, ten starts each …";
  panel.setAttribute("aria-busy", "true");
  // Only one of these runs at a time. When it ends, the newest settings have their turn.
  if (kept.working) return;
  kept.working = true;
  const wanted = () => kept.key === key;
  try {
    // Start and centres do not matter here, and would be refused if they no longer fit.
    await ASK[what]({ ...plan, start: "spread", centres: [] }, wanted, (answer, whole) => {
      if (!wanted()) return;
      kept.answer = answer;
      if (whole) panel.removeAttribute("aria-busy");
      if (!panel.hidden) show(answer, kept.now.run, kept.now.on);
    });
  } catch (error) {
    if (wanted()) {
      kept.key = null;
      panel.removeAttribute("aria-busy");
      on.onproblem(error.message);
    }
  }
  kept.working = false;
  if (wanted() || kept.key === null) return;
  kept.key = null;
  if (!panel.hidden) load(what, kept.now.run, kept.now.on, show);
}

function showStarts({ starts, down, results, count, different, best }, run, { onstart }) {
  const stuck = (name) => `${Math.round(starts[name].stuck * count)} of ${count}`;
  const swatch = (name) => element("i", { style: `--run:${STARTS[name][1]}` });
  $("starts-text").replaceChildren("Stuck in a local optimum: ", swatch("random"), `${stuck("random")} starts with random points, `, swatch("spread"), `${stuck("spread")} with k-means++. A run counts as stuck if its ${down ? "inertia is more than 5 % above" : "log-likelihood per point is more than 0.02 below"} the best one. Click a result to open it.`);
  const lines = Object.entries(STARTS).map(([name, [text, color]]) => ({ name: text, color, points: starts[name].scores.toSorted((a, b) => (down ? a - b : b - a)).map((score, i) => [i + 1, score]) }));
  const mine = run.frames.at(-1).score;
  plot($("starts"), { x: { title: "Starts, sorted by result", range: [1, count] }, y: { title: down ? "Final inertia" : "Final log-likelihood per point" }, lines, references: [{ axis: "y", at: mine, name: "current run:" }], tooltip: true });
  const list = $("results"), key = JSON.stringify([results, run.plan.start, run.plan.seed]);
  if (list.dataset.of === key && list.dataset.wide === String(list.clientHeight)) return;
  Object.assign(list.dataset, { of: key, wide: list.clientHeight });
  const colors = palette(list);
  list.replaceChildren(...results.map((result, i) => {
    const { start, seed, score, counts, stuck: bad } = result, here = Math.abs(score - mine) < 1e-9 * Math.max(1, Math.abs(best));
    return element("button", { type: "button", "aria-pressed": String(here), title: `Show the start with seed ${seed}`, onclick: () => onstart(start, seed) },
      element("canvas"), element("span", {}, i ? (bad ? "Stuck" : "Close to the best") : "Best"), element("small", {}, short(score, 5)), element("small", {}, `${counts.random + counts.spread} of ${2 * count} starts`));
  }), ...(different > results.length ? [element("small", { class: "hint" }, `and ${different - results.length} other results`)] : []));
  results.forEach(({ labels, centres }, i) => drawSmall(list.children[i].firstChild, run.points, labels, centres, run.reach, colors));
}

function showCounts(parts, run, { ongroups }) {
  const now = run.plan.groups, best = (name, sign) => parts.filter((p) => p[name] !== null).reduce((a, b) => (sign * b[name] > sign * a[name] ? b : a), parts.find((p) => p[name] !== null))?.groups;
  const fewest = best("bic", -1), clearest = best("silhouette", 1);
  if (!$("panel-counts").hasAttribute("aria-busy")) {
    $("counts-text").textContent = `Best of ${parts[0].tries} starts for every k. BIC (mixture) is best with ${fewest}${clearest ? `, the silhouette score (k-means) with ${clearest}` : ""}. Click a point to use that k.`;
  }
  const chart = (id, title, name, marked) => {
    const points = parts.filter((p) => p[name] !== null).map((p) => [p.groups, p[name]]);
    plot($(id), {
      x: { title: "Number of clusters k", range: [1, MOST] }, y: { title }, lines: [{ name: title, color: "var(--run-1)", points }], cursor: now,
      dots: [{ color: "var(--run-1)", radius: 4, onpick: (k) => ongroups(k), points: points.map(([k, v]) => [k, v, `k = ${k}: ${short(v, 5)}`, k !== marked]) }],
    });
  };
  chart("by-bic", "BIC (lower is better)", "bic", fewest);
  chart("by-silhouette", "Silhouette (higher is better)", "silhouette", clearest);
  chart("by-inertia", "Inertia (look for the elbow)", "inertia", null);
}
