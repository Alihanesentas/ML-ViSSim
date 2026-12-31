import { element, short } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";
import { evenRow } from "./shared.js";

const COLOURS = { y: "true y", off: "how far off" };

/** Every row as a dot, near each other where they are alike. */
export const data = {
  name: "data", title: "Data", group: "The rows", about: "All rows on one map: PCA, UMAP or t-SNE.", takes: ["table", "rows"], time: true, follows: ["row", "given"],
  settings: [
    { name: "map", label: "Map", options: () => ({ pca: "PCA", umap: "UMAP", tsne: "t-SNE" }) },
    { name: "colour", label: "Colour", options: ({ given, model }) => ({ y: COLOURS.y, ...(model ? { off: COLOURS.off } : {}), ...Object.fromEntries(Object.entries(given).map(([id, { label }]) => [id, label])) }) },
  ],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Every row as a dot, near each other where they are alike" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }) });
    let turn = 0, lead;
    return { async show({ table, model, row, given, step }, { large }) {
      const mine = ++turn, { places, ways } = await desk.ask("map_rows", { kind: desk.settings.map });
      if (mine !== turn) return;
      lead = ways;
      const { colour } = desk.settings, { y } = table;
      let parts, groups;
      if (given[colour]?.scale) { const { values } = given[colour], sorted = [...values].sort((a, b) => a - b), low = sorted[0], high = sorted[Math.floor(0.995 * (sorted.length - 1))]; parts = values.map((v) => (v - low) / (high - low || 1)); }
      else if (given[colour]) groups = given[colour].values;
      else if (colour === "off") { const said = model.at(step)[0].predict(table.columns, y.length); parts = y.map((v, i) => 0.5 + (0.5 * (said[i] - v)) / model.much); }
      else { const low = Math.min(...y), high = Math.max(...y); parts = y.map((v) => (v - low) / (high - low || 1)); }
      map.show({ places, parts, groups, chosen: row, ways: large ? ways : null });
    },
    math({ table, row }) {
      if (!lead) return null;
      return ["across", "up"].map((word, k) => {
        const rows = evenRow(table, row).map(([name, v], j) => ({ key: name, uses: new Set([name]), text: `u${k + 1}_${j + 1}*${name}`, numbers: `${short(lead[name][k], 3)} × ${v < 0 ? `(${short(v, 3)})` : short(v, 3)}`, value: lead[name][k] * v }));
        return { lead: `Where row ${row + 1} lies on the map, ${word}. x counts in standard deviations from its mean`, rows, total: { text: `z${k + 1}`, value: rows.reduce((sum, one) => sum + one.value, 0) } };
      });
    } };
  },
};
