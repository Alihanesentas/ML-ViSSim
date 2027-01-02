import { element, short } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";
import { evenRow, placesOf } from "./shared.js";

const COLOURS = { y: "true y", off: "residual" };

/** What the model predicts along its only column. */
function alongOf(run, name, [low, high]) {
  const xs = Array.from({ length: 121 }, (_, k) => low + ((high - low) * k) / 120), ys = run.predict({ [name]: xs }, xs.length);
  return xs.map((x, i) => [x, typeof ys === "number" ? ys : ys[i]]);
}

/** Rows in two dimensions. */
export const data = {
  name: "data", title: "Projection", group: "Data", about: "All rows in two dimensions: PCA, UMAP or t-SNE.", takes: ["table", "rows"], time: true, follows: ["row", "given"],
  settings: [
    { name: "map", label: "Map", options: ({ table }) => (table.own.length < 2 ? { plain: "y over x" } : { pca: "PCA", umap: "UMAP", tsne: "t-SNE" }) },
    { name: "colour", label: "Colour", options: ({ given, model }) => ({ y: COLOURS.y, ...(model ? { off: COLOURS.off } : {}), ...Object.fromEntries(Object.entries(given).map(([id, { label }]) => [id, label])) }) },
  ],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Rows in two dimensions" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }) });
    let turn = 0, lead, of;
    return { async show({ table, model, row, given, step }, { large }) {
      const mine = ++turn, { places, ways, names, plain } = await placesOf(desk, table, desk.settings.map);
      if (mine !== turn) return;
      [lead, of] = [ways, table];
      const { colour } = desk.settings, { y } = table;
      let parts, groups, scale;
      const spread = (values, low, high) => { scale = { low, high }; parts = values.map((v) => (v - low) / (high - low || 1)); };
      if (given[colour]?.scale) { const { values } = given[colour], sorted = [...values].sort((a, b) => a - b); spread(values, sorted[0], sorted[Math.floor(0.995 * (sorted.length - 1))]); }
      else if (given[colour]) groups = given[colour].values;
      else if (colour === "off") { const said = model.at(step)[0].predict(table.columns, y.length); parts = y.map((v, i) => 0.5 + (0.5 * (said[i] - v)) / model.much); }
      // Two classes are two colours and no scale.
      else if (y.every((v) => v === 0 || v === 1)) groups = y;
      else spread(y, Math.min(...y), Math.max(...y));
      map.show({ places, names, plain, parts, groups, scale, chosen: row, ways: large ? ways : null, curve: plain && model && Object.keys(table.columns).length === 1 ? { color: model.color, points: alongOf(model.at(step)[0], names[0], table.spans[names[0]]) } : null });
      desk.say(plain ? `${names[1]} over ${names[0]}` : "");
    },
    math({ table, row }) {
      if (!lead || of !== table) return null;
      return ["across", "up"].map((word, k) => {
        const rows = evenRow(table, row).map(([name, v], j) => ({ key: name, uses: new Set([name]), text: `u${k + 1}_${j + 1}*${name}`, numbers: `${short(lead[name][k], 3)} × ${v < 0 ? `(${short(v, 3)})` : short(v, 3)}`, value: lead[name][k] * v }));
        return { lead: `${["First", "Second"][k]} component, row ${row + 1}, standardized`, rows, total: { text: `z${k + 1}`, value: rows.reduce((sum, one) => sum + one.value, 0) } };
      });
    } };
  },
};
