import { element, short } from "../core/format.js";
import { RowMap } from "../playground/rowmap.js";
import { evenRow } from "./shared.js";

const KINDS = { forest: "Isolation forest", local: "Local outlier factor", gaussian: "One robust Gaussian" };

/** How little a row belongs to the others. No y is looked at. */
export const odd = {
  name: "odd", title: "Odd rows", group: "Methods on your table", about: "Rows that are not like the others.", takes: ["table", "rows"], gives: "how odd", time: true, counts: true, follows: ["row"],
  settings: [{ name: "kind", label: "How they are found", options: () => KINDS }],
  acts: [{ label: "Show the oddest row", act: (_does, _settings, screen) => screen.oddest() }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Every row, orange where it does not belong to the others" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: (row) => desk.put({ row }) });
    let turn = 0, now, handed;
    return { oddest: () => now && desk.put({ row: now.order[0][1] }), async show({ row, step }) {
      const mine = ++turn, { kind } = desk.settings, [{ places }, found] = await Promise.all([desk.ask("map_rows", { kind: "pca" }), desk.ask("odd_rows", { kind })]);
      if (mine !== turn) return;
      desk.steps(found.steps.length - 1);
      const { step: count, strange } = found.steps[Math.min(step, found.steps.length - 1)], sorted = [...strange].sort((a, b) => a - b), low = sorted[0], high = sorted[Math.floor(0.995 * (sorted.length - 1))];
      now = { ...found, kind, count, strange, order: strange.map((v, i) => [v, i]).sort(([a], [b]) => b - a) };
      map.show({ places, parts: strange.map((v) => Math.min(1, Math.max(0, (v - low) / (high - low || 1)))), chosen: row });
      desk.say(`${count} ${found.word}. Oddest: ${now.order.slice(0, 3).map(([, i]) => `row ${i + 1}`).join(", ")}`);
      if (handed !== found) { handed = found; desk.give(found.steps.at(-1).strange, KINDS[kind], true); }
    },
    math({ table, row, step }) {
      if (!now) return null;
      const { kind, strange, order, count } = now, own = now.steps[Math.min(step, now.steps.length - 1)].own;
      if (row >= strange.length) return null;
      const list = { lead: "The oddest rows", rows: order.slice(0, 5).map(([value, i]) => ({ key: `row ${i}`, bare: true, words: true, text: `row ${i + 1}`, numbers: "", value })) };
      if (kind === "forest") return [{ lead: `Row ${row + 1}. h: how many cuts by chance it takes until it is alone, a mean over ${count} trees. c: as many as are usual`, rows: [{ key: "h", bare: true, text: "h", numbers: "", value: own[row] }, { key: "c", bare: true, text: "c", numbers: "", value: now.usual }], total: { text: "2^(-h/c)", numbers: `2^(−${short(own[row], 3)} / ${short(now.usual, 3)})`, value: strange[row] } }, list];
      if (kind === "local") return [{ lead: `Row ${row + 1} and its ${count} nearest rows. How much thinner the rows stand around it than around those. About 1 is usual`, rows: now.nearest[row].slice(0, count).map((i) => ({ key: `near ${i}`, bare: true, words: true, text: `row ${i + 1}`, numbers: "itself", value: strange[i] })), total: { text: "LOF", numbers: `${count}th neighbour ${short(own[row], 3)} away`, value: strange[row] } }, list];
      const whole = now.steps.at(-1);
      return [{ lead: `Row ${row + 1}. How far it is from the middle, squared, in the widths of the cloud that the ${now.trusted} most usual rows make`, rows: evenRow(table, row).map(([name, v], j) => ({ key: name, uses: new Set([name]), mark: { name }, words: true, text: name, numbers: `${short(v, 3)} σ`, value: now.parts[row][j] })), total: { text: "d^2", numbers: `d = ${short(whole.strange[row], 3)}`, value: whole.own[row] } }, list];
    } };
  },
};
