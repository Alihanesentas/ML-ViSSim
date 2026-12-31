import { element, short } from "../core/format.js";
import { ApiError } from "../core/api.js";
import { prepare } from "../core/neurons.js";
import { cssColor } from "../core/theme.js";

const COLORS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6"], SIDES = [9, 25];
// The way itself lies in one valley, so the map reaches further than the picture of the training.
const WIDER = 3;
/** Two answers are the same one if they lie nearer to each other than this part of what all of them span. */
const SAME = 0.02;

/** From every place of the plane one training: which end it comes to. */
export const basins = {
  name: "basins", title: "Basins", group: "The model", about: "Where trainings from other first weights end.", takes: ["training", "model"], time: true, follows: ["marked"],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Every place coloured by the end that a training from there comes to" }), button = element("button", { type: "button", class: "begin" }, "Begin from everywhere");
    host.append(canvas, button);
    let now, ends = null, side = SIDES[0], valleys = [], going = 0, mine = 0;

    button.addEventListener("click", async () => {
      const turn = ++mine, { training: { ground }, model } = now, from = ground.held ? model.ended : Object.fromEntries(Object.keys(model.ended).map((name) => [name, 0]));
      const across = ([low, high], k, count) => low + ((high - low) * (k + 0.5)) / count, [w0, w1] = reach(ground);
      button.hidden = true;
      // A rough picture first, and a finer one after it.
      for (const count of SIDES) {
        const found = Array.from({ length: count }, () => null), begun = performance.now();
        for (let i = 0; i < count; i++) {
          const places = Array.from({ length: count }, (_, j) => [across(w0, j, count), across(w1, i, count)]);
          try { found[i] = (await desk.ask("basins", { at: from, directions: ground.directions, places })).ends; } catch (error) { if (!(error instanceof ApiError)) throw error; button.hidden = false; return desk.say(error.message); }
          if (turn !== mine) return;
          const left = ((performance.now() - begun) / (i + 1)) * (count - i - 1) / 1000;
          if (!ends || count === SIDES[0] || i === count - 1) { ends = found; side = count; sort(); }
          desk.again();
          desk.say(i < count - 1 || count !== SIDES.at(-1) ? `${count} × ${count} trainings, about ${Math.ceil(left)} s left` : told());
        }
      }
    });

    /** With two weights the whole ground is there, and with more only a part around the way. */
    const reach = ({ w0, w1, held }) => [w0, w1].map((w) => { const middle = (w[0] + w.at(-1)) / 2, half = ((held ? WIDER : 1) * (w.at(-1) - w[0])) / 2; return [middle - half, middle + half]; });
    const told = () => `${valleys.length === 1 ? "all end at the same answer" : `${valleys.length} different ends`} from ${side * side} starts with ${now.training.runs[0].name}${going ? `, ${going} not at rest yet` : ""}`;

    /** Which ends are the same answer. The lowest valley comes first. */
    function sort() {
      const all = ends.flat().filter(Boolean), wide = Math.max(...all.map(({ mark }) => Math.hypot(...mark)), 1e-12);
      valleys = [];
      going = all.filter(({ moving }) => moving).length;
      for (const one of all.filter(({ moving }) => !moving).sort((a, b) => a.cost - b.cost)) {
        const known = valleys.find(({ mark }) => Math.hypot(...mark.map((v, k) => v - one.mark[k])) < SAME * wide);
        if (known) known.many++; else valleys.push({ mark: one.mark, cost: one.cost, many: 1 });
        one.valley = known ?? valleys.at(-1);
      }
    }

    return { show(board) {
      if (board.training !== now?.training) { mine++; ends = null; valleys = []; button.hidden = false; }
      now = board;
      const { training: { ground, runs }, step, marked } = board, { pen, width, height } = prepare(canvas), [w0, w1] = reach(ground);
      if (width < 40 || height < 40) return;
      const x = (v) => (width * (v - w0[0])) / (w0[1] - w0[0]), y = (v) => height - (height * (v - w1[0])) / (w1[1] - w1[0]);
      if (ends) {
        // One dot for every start, and the whole of them stretched over the picture.
        const small = element("canvas", { width: side, height: side }), dots = small.getContext("2d");
        ends.forEach((row, i) => row?.forEach((one, j) => {
          if (!one) return;
          const k = valleys.indexOf(one.valley);
          // From the seventh on they are few, and one colour is enough for them.
          dots.fillStyle = `rgb(${cssColor(one.moving ? "--line" : COLORS[k] ?? "--soft")})`;
          dots.globalAlpha = marked?.valley !== undefined && marked.valley !== k ? 0.12 : one.moving ? 1 : k > 5 ? 0.3 : 0.62;
          dots.fillRect(j, side - 1 - i, 1, 1);
        }));
        pen.imageSmoothingEnabled = false;
        pen.drawImage(small, 0, 0, width, height);
      }
      if (ground.held) { Object.assign(pen, { strokeStyle: `rgba(${cssColor("--ink")}, 0.3)`, lineWidth: 1 }); pen.strokeRect(x(ground.w0[0]), y(ground.w1.at(-1)), x(ground.w0.at(-1)) - x(ground.w0[0]), y(ground.w1[0]) - y(ground.w1.at(-1))); }
      ground.ways.forEach((way, k) => {
        if (ground.whose[k][0]) return;
        const to = Math.min(step, way.w0.length - 1);
        Object.assign(pen, { strokeStyle: `rgb(${cssColor("--ink")})`, fillStyle: `rgb(${cssColor("--ink")})`, lineWidth: 1.5, lineJoin: "round" });
        pen.beginPath(); for (let i = 0; i <= to; i++) pen.lineTo(x(way.w0[i]), y(way.w1[i])); pen.stroke();
        pen.beginPath(); pen.arc(x(way.w0[to]), y(way.w1[to]), 4, 0, 7); pen.fill();
      });
      if (!ends) desk.say("one training from every place");
    },
    math() {
      if (!valleys.length) return null;
      const all = valleys.reduce((sum, { many }) => sum + many, going);
      return [{ lead: `The cost at the end, from ${all} starts on this plane${going ? `. ${going} trainings were still moving after the last step, they are grey` : ""}`, rows: valleys.slice(0, 12).map(({ cost, many }, k) => ({ key: `valley ${k}`, bare: true, text: `C${k + 1}`, numbers: `${short((100 * many) / all, 2)} % of the starts`, value: cost, mark: { valley: k } })) }];
    } };
  },
};
