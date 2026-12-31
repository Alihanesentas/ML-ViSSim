import { element, short } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";
import { evenRow } from "./shared.js";

/** k-means on all columns at once. It hands on to which group each row belongs. */
export const groups = {
  name: "groups", title: "Groups", group: "The rows", takes: ["table", "rows"], gives: "group", time: true, follows: ["row", "marked"], size: [2, 1],
  settings: [{ name: "count", label: "How many groups", usual: "3", options: () => Object.fromEntries([2, 3, 4, 5, 6].map((n) => [n, `${n} groups`])) }],
  acts: [{ label: "Use in the formula", act: (does, { count }) => does.addGroups({ count: Number(count) }) }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "The groups that k-means finds" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }), onpoint: (row) => desk.put({ marked: row === null ? null : { key: `centre ${now.labels[Math.min(now.step, now.labels.length - 1)][row]}` } }) });
    let turn = 0, handed, now;
    return { async show({ row, step, marked }) {
      const mine = ++turn, count = Number(desk.settings.count);
      const [{ places }, found] = await Promise.all([desk.ask("map_rows", { kind: "pca" }), desk.ask("group_rows", { count })]);
      if (mine !== turn) return;
      const { labels } = found, k = Math.min(step, labels.length - 1);
      now = { ...found, step };
      desk.steps(labels.length - 1);
      map.show({ places, groups: labels[k], chosen: row, lit: marked?.centre ?? null });
      desk.say(`step ${k} of ${labels.length - 1}`);
      if (handed !== labels) { handed = labels; desk.give(labels.at(-1), `${count} groups`); }
    },
    math({ table, row, step }) {
      if (!now) return null;
      const k = Math.min(step, now.labels.length - 1), here = evenRow(table, row), sized = (v) => (v < 0 ? `(${short(v, 3)})` : short(v, 3));
      const rows = now.centres[k].map((centre, g) => {
        const parts = here.map(([name, v], j) => ({ key: name, text: `(${name} - mu${g + 1}_${j + 1})^2`, numbers: `(${short(v, 3)} − ${sized(centre[j])})²`, value: (v - centre[j]) ** 2 })), all = parts.reduce((sum, one) => sum + one.value, 0);
        return { key: `centre ${g}`, text: `abs(x - mu${g + 1})^2`, numbers: `${now.sizes[k][g]} rows`, value: all, mark: { centre: g }, below: () => [{ rows: parts, total: { text: `abs(x - mu${g + 1})^2`, value: all } }] };
      });
      const nearest = rows.reduce((best, one) => (one.value < best.value ? one : best));
      nearest.best = true;
      return [{ lead: `How far row ${row + 1} is from the middle of each group, squared. The nearest one takes it`, rows },
        { lead: "All rows to their own middle. Every step makes it smaller", rows: [{ key: "now", bare: true, text: `J${k}`, numbers: "", value: now.squares[k] }, ...(k ? [{ key: "before", bare: true, text: `J${k - 1}`, numbers: "the step before", value: now.squares[k - 1] }] : [])] }];
    } };
  },
};
