import { element } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";

/** k-means on all columns at once. It hands on to which group each row belongs. */
export const groups = {
  name: "groups", title: "Groups", group: "The rows", takes: ["table"], gives: "group", follows: ["row", "step"], size: [2, 1],
  settings: [{ name: "count", label: "How many groups", options: () => Object.fromEntries([2, 3, 4, 5, 6].map((n) => [n, `${n} groups`])) }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "The groups that k-means finds" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }) });
    let turn = 0, handed;
    return { async show({ row, part }) {
      const mine = ++turn, count = Number(desk.settings.count);
      const [{ places }, found] = await Promise.all([desk.ask("map_rows", { kind: "pca" }), desk.ask("group_rows", { count })]);
      if (mine !== turn) return;
      // It has a few steps of its own, and the training has hundreds: both go over the same bar.
      const { labels } = found, k = Math.round((part ?? 1) * (labels.length - 1));
      map.show({ places, groups: labels[k], chosen: row });
      desk.say(`step ${k} of ${labels.length - 1}`);
      if (handed !== labels) { handed = labels; desk.give(labels.at(-1), `${count} groups`); }
    } };
  },
};
