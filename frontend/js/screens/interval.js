import { element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";
import { Profiles } from "../playground/profile.js";
import { heights } from "./shared.js";

const color = (name) => `rgb(${cssColor(name)})`, REST = 160, part = (v) => `${(100 * v).toFixed(1)} %`;
const LEVELS = { 0.5: "50 %", 0.8: "80 %", 0.9: "90 %", 0.95: "95 %", 0.99: "99 %" }, WAYS = { cross: "Cross-validated (CV+)", exact: "Least squares formula" };

/** How sure the model is: an interval that holds new rows as often as it says, or chances that come true as often as they say. */
export const interval = {
  name: "interval", title: "Prediction interval", group: "Validation", about: "The range in which new values of y lie with a chosen probability, and how many rows it really holds. For two classes, how often the predicted probabilities come true.", takes: ["table", "model", "target", "held"], follows: ["marked"],
  settings: [{ name: "level", label: "Probability of the interval", usual: "0.9", options: () => LEVELS }, { name: "way", label: "How the interval is calculated", usual: "cross", options: () => WAYS }],
  open(host, desk) {
    const plots = element("div", { class: "around" }), canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Predicted probability against the observed share", hidden: true });
    host.append(plots, canvas);
    const charts = new Profiles(plots, { onmove: (name, value) => desk.put({ held: { ...now.held, [name]: value }, moved: true }), onpoint: (name) => desk.put({ marked: name && { name } }) });
    let now, found, asked, turn = 0, waiting;

    function draw() {
      if (!found) return;
      const { table, model, held, marked } = now;
      plots.hidden = !!found.chances;
      canvas.hidden = !found.chances;
      if (found.chances) { desk.trouble("level", null); return reliability(found.chances); }
      const own = model.at(model.last)[0], { along, check, rows, holds_for: sure } = found, level = Number(desk.settings.level);
      const all = Object.values(along).flatMap(({ low, high }) => [...low, ...high]).sort((a, b) => a - b), [low, high] = heights(table.y), from = all[Math.floor(0.02 * all.length)], to = all[Math.ceil(0.98 * (all.length - 1))];
      charts.show({ columns: table.own.map((name) => ({ name, low: table.spans[name][0], high: table.spans[name][1] })), at: held, marked: marked?.name, heights: [Math.min(low, from), Math.max(high, to)],
        lines: [{ color: color(own.color), band: along, predict: (given, count) => own.predict({ ...held, ...given }, count) }] });
      const held_in = check && check.inside / check.rows;
      desk.say(check ? `holds ${part(held_in)} of ${check.rows} ${table.valid ? "validation" : "new"} rows${check.clean ? " without outliers" : ""}, mean width ${short(check.width, 3)}` : `from ${rows} rows. Set validation rows to measure it`);
      // With few rows the share jumps by chance: two standard errors are no reason to doubt.
      // The formula speaks of the least squares solution. Where the training has stopped before it, the line lies elsewhere.
      if (desk.settings.way === "exact") {
        const apart = Object.entries(along).some(([name, { places, low, high }]) => { const line = own.predict({ ...held, [name]: Float64Array.from(places) }, places.length); return places.some((_, k) => Math.abs(line[k] - (low[k] + high[k]) / 2) > 0.1 * (high[k] - low[k])); });
        desk.trouble("apart", apart ? "The training has not reached the least squares solution. The interval lies around that solution, not around the line." : null);
      } else desk.trouble("apart", null);
      desk.trouble("level", check && held_in < level - 2 * Math.sqrt((level * (1 - level)) / check.rows) ? `The ${LEVELS[desk.settings.level]} interval holds only ${part(held_in)} of ${check.rows} rows. It is right for ${sure}.` : null);
    }

    /** On the line a chance of 70 % comes true in 70 % of the rows. */
    function reliability({ bins, off, brier, rows }) {
      const { pen, width, height } = prepare(canvas), left = 44, x = (v) => left + (width - left - 14) * v, y = (v) => 10 + (height - 48) * (1 - v), most = Math.max(...bins.map((one) => one.rows));
      if (width < 80 || height < 80) return;
      Object.assign(pen, { font: "12px Barlow, system-ui, sans-serif", lineWidth: 1, strokeStyle: color("--grid"), fillStyle: color("--soft") });
      for (const v of [0, 0.25, 0.5, 0.75, 1]) { pen.beginPath(); pen.moveTo(x(0), y(v)); pen.lineTo(x(1), y(v)); pen.stroke(); pen.textAlign = "right"; pen.fillText(String(v), left - 8, y(v) + 4); pen.textAlign = "center"; pen.fillText(String(v), x(v), height - 22); }
      pen.fillText("predicted probability", x(0.5), height - 6);
      pen.strokeStyle = color("--line"); pen.beginPath(); pen.moveTo(x(0), y(0)); pen.lineTo(x(1), y(1)); pen.stroke();
      const tone = color(now.model.color);
      for (const one of bins) {
        Object.assign(pen, { strokeStyle: tone, fillStyle: tone, globalAlpha: 0.55 });
        pen.beginPath(); pen.moveTo(x(one.said), y(one.low)); pen.lineTo(x(one.said), y(one.high)); pen.stroke();
        pen.globalAlpha = 1; pen.beginPath(); pen.arc(x(one.said), y(one.true), 3 + 5 * Math.sqrt(one.rows / most), 0, 7); pen.fill();
      }
      desk.say(`Mean gap ${part(off)}, Brier score ${short(brier, 3)}, ${rows} rows, each judged by a model that has not seen it`);
    }

    return {
      async show(board) {
        const { held, table, model } = board, { level, way } = desk.settings, key = JSON.stringify([held, level, way]), same = table === asked?.table && model === asked?.model;
        now = board;
        if (key === asked?.key && same) return draw();
        if (table !== asked?.table) found = null;
        // Why the formula was not used is told until there is another model.
        if (!same) desk.trouble("way", null);
        const mine = ++turn, quick = !same || !found;
        asked = { key, table, model };
        await new Promise((done) => { clearTimeout(waiting); waiting = setTimeout(done, quick ? 0 : REST); });
        let answer;
        try { answer = await desk.ask("interval", { level: Number(level), way, held: Object.fromEntries(table.own.map((name) => [name, held[name]])) }); } catch (error) {
          if (mine !== turn) return;
          asked = null;
          // The formula is for some models only. The other way is for all of them.
          if (way === "exact" && /linear in its weights/.test(error.message)) { asked = { key: "", table, model }; desk.settings.way = "cross"; desk.trouble("way", `${error.message}. Cross-validation is used instead.`); desk.again(true); return; }
          throw error;
        }
        if (mine !== turn) return;
        found = answer;
        // Shown again, and the equations with it.
        desk.again();
      },
      math() {
        if (!found) return null;
        const line = (text, value, numbers = "") => ({ key: text, words: true, text, numbers, value });
        if (found.chances) return [{ lead: `Brier score, ${found.chances.rows} rows`, rows: [], total: { text: "(p - y)^2", value: found.chances.brier } }, { lead: "Predicted and observed", rows: found.chances.bins.map((one) => line(`p = ${short(one.said, 2)}`, one.true, `${one.rows} rows`)) }];
        const { held } = now, ends = Object.entries(found.along).slice(0, 1).map(([name, { places, low, high }]) => { const k = places.reduce((best, v, i) => (Math.abs(v - held[name]) < Math.abs(places[best] - held[name]) ? i : best), 0); return [low[k], high[k]]; })[0];
        return [{ lead: desk.settings.way === "exact" ? "p ± t · s · √(1 + xᵀ(XᵀX)⁻¹x)" : "Quantiles of p(x) ± |y − p(row)|, p trained without the fold of that row", rows: [line("upper end", ends[1]), line("lower end", ends[0])], total: { text: "width", value: ends[1] - ends[0] } },
          ...(found.check ? [{ lead: "Check on rows it has not seen", rows: [line("rows inside", found.check.inside), line("rows", found.check.rows)], total: { text: "share", value: found.check.inside / found.check.rows } }] : [])];
      },
    };
  },
};
