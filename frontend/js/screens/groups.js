import { element, short } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";
import { evenRow, placesOf } from "./shared.js";

const KINDS = { means: "k-means", mixture: "Gaussian mixture", density: "DBSCAN", joining: "Agglomerative" };

/** The groups of the rows in all columns at once. It hands on to which group each row belongs. */
export const groups = {
  name: "groups", title: "Clusters", group: "Data", about: "k-means, Gaussian mixture, DBSCAN or agglomerative clustering.", takes: ["table", "rows"], gives: "group", time: true, follows: ["row", "marked"],
  settings: [
    { name: "kind", label: "Method", options: () => KINDS },
    { name: "count", label: "Number of clusters. DBSCAN finds its own", usual: "3", options: () => Object.fromEntries([2, 3, 4, 5, 6].map((n) => [n, `${n} clusters`])) },
  ],
  // Only the middles of k-means tell a new row where it belongs in the same way, so its groups can stand in a formula.
  acts: [{ label: "Add as features", when: ({ kind }) => kind === "means", act: (does, { count }) => does.addGroups({ count: Number(count) }) }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Rows coloured by cluster" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }), onpoint: (row) => desk.put({ marked: row === null ? null : { key: `centre ${now.labels[now.k][row]}` } }) });
    let turn = 0, handed, now;
    return { async show({ table, row, step, marked }) {
      const mine = ++turn, { kind } = desk.settings, count = Number(desk.settings.count);
      const [{ places, names, plain }, found] = await Promise.all([placesOf(desk, table, "pca"), desk.ask("table_groups", { kind, ...(kind === "density" ? {} : { count }) })]);
      if (mine !== turn) return;
      const { labels } = found, k = Math.min(step, labels.length - 1);
      now = { ...found, kind, k };
      desk.steps(labels.length - 1);
      map.show({ places, names, plain, groups: labels[k], chosen: row, lit: marked?.centre ?? null });
      const many = new Set(labels[k].filter((g) => g >= 0)).size, alone = labels[k].filter((g) => g < 0).length;
      desk.say(kind === "density" ? `${many === 1 ? "1 cluster" : `${many} clusters`}, ${alone} rows ${k < labels.length - 1 ? "not visited" : "noise"}` : kind === "joining" ? `${found.left + labels.length - 1 - k} clusters` : `iteration ${k} of ${labels.length - 1}`);
      if (handed !== labels) { handed = labels; desk.give(labels.at(-1), kind === "density" ? "DBSCAN clusters" : `${count} clusters`); }
    },
    math({ table, row }) { return now && row < now.labels[0].length ? SUMS[now.kind](now, table, row) : null; } };
  },
};

const best = (rows, better) => { rows.reduce((a, b) => (better(b.value, a.value) ? b : a)).best = true; return rows; };
const sized = (v) => (v < 0 ? `(${short(v, 3)})` : short(v, 3));

/** What each way of grouping has calculated for one row. */
const SUMS = {
  means(now, table, row) {
    const { k } = now, here = evenRow(table, row);
    const rows = now.centres[k].map((centre, g) => {
      const parts = here.map(([name, v], j) => ({ key: name, text: `(${name} - mu${g + 1}_${j + 1})^2`, numbers: `(${short(v, 3)} − ${sized(centre[j])})²`, value: (v - centre[j]) ** 2 })), all = parts.reduce((sum, one) => sum + one.value, 0);
      return { key: `centre ${g}`, text: `abs(x - mu${g + 1})^2`, numbers: `${now.sizes[k][g]} rows`, value: all, mark: { centre: g }, below: () => [{ rows: parts, total: { text: `abs(x - mu${g + 1})^2`, value: all } }] };
    });
    return [{ lead: `Squared distance to each centroid, row ${row + 1}`, rows: best(rows, (a, b) => a < b) },
      { lead: "Inertia", rows: [{ key: "now", bare: true, text: `J${k}`, numbers: "", value: now.squares[k] }, ...(k ? [{ key: "before", bare: true, text: `J${k - 1}`, numbers: "previous iteration", value: now.squares[k - 1] }] : [])] }];
  },
  mixture({ parts, logs, score, k }, _table, row) {
    const each = (list, text) => list.map((value, g) => ({ key: `centre ${g}`, text: text(g + 1), numbers: "", value, mark: { centre: g } }));
    return [{ lead: `Log joint density, row ${row + 1}`, rows: best(each(logs[k][row], (g) => `log(pi${g}*N${g})`).map((one) => ({ ...one, bare: true })), (a, b) => a > b) },
      { lead: "Responsibilities (E step)", rows: best(each(parts[k][row], (g) => `r${g}`), (a, b) => a > b), total: { text: "r", value: parts[k][row].reduce((a, b) => a + b, 0) } },
      { lead: "Mean log-likelihood", rows: [{ key: "score", bare: true, text: "log(L)", numbers: "", value: score[k] }] }];
  },
  density({ near, enough, around, labels }, _table, row) {
    const count = around[row], group = labels.at(-1)[row];
    return [{ lead: `Row ${row + 1}: ${count >= enough ? "core point" : group < 0 ? "noise point" : "border point"}`,
      rows: [{ key: "near", bare: true, text: "eps", numbers: "radius", value: near }, { key: "enough", bare: true, text: "n", numbers: "min. points", value: enough }, { key: "around", bare: true, text: "abs(N)", numbers: "neighbours", value: count }] }];
  },
  joining({ gaps, next, left, k }) {
    const done = gaps.slice(0, k + 1).slice(-5), begins = left + gaps.length - 1 - k;
    return [{ lead: "Merge distance (Ward). A large jump suggests stopping before it", rows: [
      ...done.map((value, i) => ({ key: `gap ${i}`, words: true, text: `to ${begins + done.length - 1 - i} clusters`, numbers: i === done.length - 1 ? "now" : "", value, best: i === done.length - 1 })),
      ...(k === gaps.length - 1 ? next.map((value, i) => ({ key: `next ${i}`, words: true, text: `to ${left - 1 - i} clusters`, numbers: "next", value })) : [])] }];
  },
};
