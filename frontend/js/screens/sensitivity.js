import { element, short } from "../core/format.js";
import { cssLight } from "../core/spectrum.js";
import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";
import { heights } from "./shared.js";

const REST = 160, PLACES = 61, BETWEEN = 8;
const color = (name) => `rgb(${cssColor(name)})`, percent = (part) => `${part < 0 ? "−" : "+"}${short(100 * Math.abs(part))} %`;
// The derivative and the curvature nearly say what a move of 1 % does, so a narrow window leaves those columns out.
const slight = (part) => (Math.abs(part) < 0.05 ? "slight" : null);
const MOVES = { 0.01: "1 %", 0.1: "10 %", 0.5: "50 %" };
const ORDERS = { change: "ΔC at ±10 %", slope: "Derivative", bend: "Curvature" };
const sizes = { change: ({ changes }) => Math.max(...changes.map((v) => (v === null ? Infinity : Math.abs(v)))), slope: ({ slope }) => (slope === null ? Infinity : Math.abs(slope)), bend: ({ bend }) => (bend === null ? -1 : Math.abs(bend)) };

/** What each weight does, all others held: to the cost, and to the predictions. */
export const sensitivity = {
  name: "sensitivity", title: "Sensitivity", uses: "data, model, cost", group: "Model", about: "For every weight the derivative and the curvature of the cost, its change when the weight moves by 1 % or 10 %, and how far the predictions move.", takes: ["table", "model"], time: true, follows: ["held", "marked"],
  settings: [{ name: "order", label: "Sorted by", usual: "change", options: () => ORDERS }, { name: "move", label: "The selected weight is moved by", usual: "0.1", options: () => MOVES }],
  open(host, desk) {
    const list = element("table", {}), plots = element("div", { class: "around" }), box = element("div", { class: "effects" }, element("div", { class: "listed" }, list), element("figure", {}, element("figcaption", {}), element("div", { class: "moved" }, plots)));
    host.append(box);
    const charts = new Profiles(plots, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }), onpoint: (name) => desk.put({ marked: name && { name } }) });
    let now, found, asked, chosen = null, waiting;

    /** The weight that is looked at: the one that was clicked, or else the first of the list. */
    const current = () => (found?.rows.some(({ name }) => name === chosen) ? chosen : found?.rows[0]?.name);

    function sorted() {
      const size = sizes[desk.settings.order];
      found.rows.sort((a, b) => size(b) - size(a));
    }

    function choose(name) {
      chosen = name;
      desk.put({ marked: { name } });
      draw();
      desk.again();
    }

    function draw() {
      if (!found) return;
      sorted();
      const { rows, moves, bends } = found, most = Math.max(...rows.flatMap(({ changes }) => changes).map((v) => (v === null ? 0 : Math.abs(v))), 1e-300), name = current(), marked = now.marked?.name;
      // Red is a higher cost and violet a lower one, as on the surface. What changes nothing is in the middle.
      const shade = (v) => (v === null ? "none" : `linear-gradient(0deg, ${cssLight(0.5 - v / most / 2)} 0 3px, transparent 3px)`);
      const held = list.contains(document.activeElement), cell = (v, k) => element("td", { class: slight(moves[k]), style: `background:${shade(v)}` }, v === null ? "no value" : v === 0 ? "0" : `${v > 0 ? "+" : ""}${short(v, 3)}`);
      list.replaceChildren(element("thead", {}, element("tr", {}, ...["Weight", "Value", "∂C/∂w", "∂²C/∂w²"].map((text) => element("th", { scope: "col" }, text)), ...moves.map((part) => element("th", { scope: "col", class: slight(part) }, "ΔC", element("span", {}, " at"), ` ${percent(part)}`)))),
        element("tbody", {}, ...rows.map((row) => element("tr", { class: row.name === name ? "now" : row.name === marked ? "lit" : null },
          element("th", { scope: "row" }, element("button", { type: "button", "aria-pressed": String(row.name === name), title: "Shows how the predictions move with this weight", onclick: () => choose(row.name) }, row.name)),
          element("td", {}, short(row.value)), element("td", {}, short(row.slope)), element("td", {}, bends ? short(row.bend) : "–"), ...row.changes.map(cell)))));
      if (held) list.querySelector("[aria-pressed=true]")?.focus({ preventScroll: true });
      band(name);
      desk.say(`step ${found.step}, C = ${short(found.cost)}. One weight at a time, all others held`);
    }

    /** Between which lines the model lies while one weight moves, all others held. */
    function band(name) {
      const { table, model, held } = now, own = model.at(found.step)[0], much = Number(desk.settings.move), value = own.weights[name], columns = table.own.map((one) => ({ name: one, low: table.spans[one][0], high: table.spans[one][1] }));
      const along = Object.fromEntries(columns.map(({ name: one, low, high }) => {
        const places = Float64Array.from({ length: PLACES }, (_, i) => low + ((high - low) * i) / (PLACES - 1)), ends = [new Array(PLACES).fill(Infinity), new Array(PLACES).fill(-Infinity)];
        for (let k = 0; k <= BETWEEN; k++) {
          const said = own.predict({ ...held, [one]: places, [name]: value * (1 + much * ((2 * k) / BETWEEN - 1)) }, PLACES);
          for (let i = 0; i < PLACES; i++) { const v = model.chance(said[i]); ends[0][i] = Math.min(ends[0][i], v); ends[1][i] = Math.max(ends[1][i], v); }
        }
        return [one, { places, low: ends[0], high: ends[1] }];
      }));
      found.along = along;
      const at = (part) => (given, count) => Array.from(own.predict({ ...held, ...given, [name]: value * (1 + part) }, count), model.chance), all = Object.values(along).flatMap(({ low, high }) => [...low, ...high]).filter(Number.isFinite), [low, high] = heights(now.rows ? Array.from(table.y) : all);
      box.querySelector("figcaption").textContent = value === 0 ? `${name} is 0, so a part of it is 0 as well, and nothing moves.` : `Predictions while ${name} goes from ${short(value * (1 - much), 3)} to ${short(value * (1 + much), 3)}. Dashed: the larger value.`;
      charts.show({ columns, at: held, marked: now.marked?.name, heights: [Math.min(low, ...all), Math.max(high, ...all)], lines: [{ color: color(own.color), band: along, predict: at(0) }, { color: color("--ink"), dashed: true, predict: at(much) }] });
    }

    return {
      async show(board, { changed = [] } = {}) {
        now = board;
        const { model, table, step, playing } = board;
        if (found && found.model === model && found.table === table && found.step === step) return draw();
        // While it plays, the numbers of the last step stay until it rests.
        if (playing || (asked?.model === model && asked.table === table && asked.step === step)) return;
        const mine = asked = { model, table, step };
        await new Promise((done) => { clearTimeout(waiting); waiting = setTimeout(done, found ? REST : 0); });
        const weights = model.weightsAt(step);
        let told;
        try { told = await desk.ask("weight_effects", { at: weights }); } catch (error) { if (asked === mine) asked = null; throw error; }
        if (asked !== mine) return;
        found = { ...mine, cost: told.cost, moves: told.moves, bends: !!told.bend, rows: told.weights.map((name, k) => ({ name, value: weights[name], slope: told.slope[k], bend: told.bend?.[k] ?? null, changes: told.changes[k] })) };
        desk.again();
      },
      math() {
        if (!found) return null;
        const row = found.rows.find(({ name }) => name === current()), { name, value, slope, bend, changes } = row, k = found.moves.length - 1, h = value * found.moves[k], first = (slope ?? NaN) * h, second = (bend ?? NaN) * h * h / 2;
        const line = (text, numbers, v) => ({ key: text, text, words: true, numbers, value: v });
        return [{ lead: `Change of C for ${name} ${percent(found.moves[k])}, step ${found.step}`, rows: [line("∂C/∂w · h", `${short(slope)} · ${short(h)}`, first), ...(found.bends ? [line("½ · ∂²C/∂w² · h²", `½ · ${short(bend)} · ${short(h)}²`, second), line("higher orders", "what is left", (changes[k] ?? NaN) - first - second)] : [line("higher orders", "what is left", (changes[k] ?? NaN) - first)])], total: { text: "C(w + h) - C(w)", value: changes[k] ?? NaN } }];
      },
      step: () => found?.step ?? 0,
      close() { clearTimeout(waiting); },
    };
  },
};
