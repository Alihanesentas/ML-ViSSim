import { element } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";

const COLOURS = { y: "true y", off: "how far off" };

/** Every row as a dot, near each other where they are alike. */
export const data = {
  name: "data", title: "Data", group: "The rows", takes: ["table"], time: true, follows: ["row", "given"], size: [2, 1],
  settings: [
    { name: "map", label: "Map", options: () => ({ pca: "PCA", umap: "UMAP" }) },
    { name: "colour", label: "Colour", options: ({ given, model }) => ({ y: COLOURS.y, ...(model ? { off: COLOURS.off } : {}), ...Object.fromEntries(Object.entries(given).map(([id, { label }]) => [id, label])) }) },
  ],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Every row as a dot, near each other where they are alike" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }) });
    let turn = 0;
    return { async show({ table, model, row, given, step }, { large }) {
      const mine = ++turn, { places, ways } = await desk.ask("map_rows", { kind: desk.settings.map });
      if (mine !== turn) return;
      const { colour } = desk.settings, { y } = table;
      let parts, groups;
      if (given[colour]) groups = given[colour].values;
      else if (colour === "off") { const said = model.at(step)[0].predict(table.columns, y.length); parts = y.map((v, i) => 0.5 + (0.5 * (said[i] - v)) / model.off); }
      else { const low = Math.min(...y), high = Math.max(...y); parts = y.map((v) => (v - low) / (high - low || 1)); }
      map.show({ places, parts, groups, chosen: row, ways: large ? ways : null });
    } };
  },
};
