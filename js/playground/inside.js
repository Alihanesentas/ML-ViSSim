// How a network learns to solve an equation: its neurons, where the law is broken yet, and what pulls at the weights.
import { element, short } from "../core/format.js";
import { running } from "../core/formula.js";
import { prepare } from "../core/neurons.js";
import { $ } from "../core/page.js";
import { plot } from "../core/plot.js";
import { cssColor } from "../core/theme.js";
import { read } from "./boxes.js";
import { draw } from "./draw.js";
import { colorOf, drawMaps } from "./map.js";

const COLORS = ["--run-1", "--run-2", "--run-3", "--run-4", "--run-5", "--run-6"].map((name) => `var(${name})`);
export const colorOfEquation = (k) => COLORS[k % COLORS.length];
const LINE = 161, TILE = 26;
const KINDS = { law: "Equation", condition: "Condition", measured: "Measurements" };

/** Everything the backend says about the inside, ready to be calculated. */
export function prepareInside(told) {
  if (!told) return null;
  const count = {}, many = (kind) => told.kinds.filter((one) => one === kind).length > 1;
  return {
    parts: told.parts.map(running), sides: told.sides.map(running), kinds: told.kinds,
    slopes: told.slopes.map(({ text, steps }) => ({ text, run: running(steps) })),
    names: told.kinds.map((kind) => `${KINDS[kind]}${many(kind) ? ` ${(count[kind] = (count[kind] ?? 0) + 1)}` : ""}`),
  };
}

const formula = (text) => { try { return draw(read(text)[0]); } catch { return text; } };
const most = (list) => list.reduce((top, v) => (Number.isFinite(v) ? Math.max(top, Math.abs(v)) : top), 0);
const signed = (v) => short(v, 3);

/** The place somebody looks at: a slider for every variable. */
function placeOf(all, spans, look, onlook) {
  const names = Object.keys(spans), host = $("look-at");
  for (const name of names) {
    const [low, high] = spans[name];
    if (!(look[name] >= low && look[name] <= high)) look[name] = low + 0.4 * (high - low);
  }
  const key = JSON.stringify(spans);
  if (host.dataset.for !== key) {
    host.dataset.for = key;
    host.replaceChildren(...names.map((name) => {
      const [low, high] = spans[name], value = element("output", {}, short(look[name], 3));
      const drag = element("input", { type: "range", min: low, max: high, step: (high - low) / 200, value: look[name], "aria-label": `Look at ${name}` });
      const paint = () => drag.style.setProperty("--fill", `${(100 * (drag.valueAsNumber - low)) / (high - low)}%`);
      drag.addEventListener("input", () => { look[name] = drag.valueAsNumber; value.textContent = short(look[name], 3); paint(); onlook(); });
      paint();
      return element("label", {}, element("span", {}, `${name} =`), value, drag);
    }));
  }
  return Object.fromEntries(names.map((name) => [name, look[name]]));
}

/**
 * all: { inside, equations, predict, truth, solution, seen, spans, used, values, start, run, k, look, onlook, end, others }
 * values are the weights at the step k, and start those before the first one. run is missing for weights by hand.
 */
export function drawInside(all) {
  const { used } = all, wide = used.length > 1;
  $("inside").classList.toggle("wide", wide);
  $("assembled").toggleAttribute("hidden", wide);
  $("broken").toggleAttribute("hidden", wide);
  $("inside-maps").hidden = $("tiles-part").hidden = !wide;
  $("which-law").hidden = !wide || laws(all).length < 2;
  const place = placeOf(all, all.spans, all.look, all.onlook);
  if (wide) drawWide(all, place);
  else drawLine(all, place);
  drawSteps(all, place);
}

/** Those equations that can be broken at any place. */
const laws = ({ inside }) => inside.kinds.flatMap((kind, k) => (kind === "law" ? [k] : []));

function drawLine(all, place) {
  const { inside, predict, truth, solution, seen, spans, used, values, start, equations } = all, [name] = used, [low, high] = spans[name];
  const line = Float64Array.from({ length: LINE }, (_, i) => low + ((high - low) * i) / (LINE - 1)), given = { ...values, [name]: line };
  const asked = all.end === null ? [] : [{ axis: "x", at: all.end, name: "collocation points up to", top: true }];
  const points = (list) => Array.from(line, (x, i) => [x, list[i]]), here = [{ axis: "x", at: place[name], name: `${name} =` }, ...asked];
  const measured = inside.kinds.indexOf("measured");
  // Other networks for the same law, once somebody has asked them.
  const others = all.others.map(({ weights }) => ({ color: "var(--run-6)", name: "", faded: 0.75, points: points(predict({ ...values, ...weights, [name]: line }, LINE)) }));
  plot($("assembled"), {
    x: { title: name }, y: { title: "Pale: all neurons" }, legend: true, references: here,
    lines: [...inside.parts.map((part) => ({ color: "var(--ink)", name: "", faded: 0.32, points: points(part(given, LINE)) })), ...others, ...(others.length ? [{ name: "others", color: "var(--run-6)", points: [] }] : []), { name: "network", color: "var(--run-1)", points: points(predict(given, LINE)) }, ...(truth ? [{ name: solution.toLowerCase(), color: "var(--run-5)", points: [] }] : [])],
    dots: [
      ...(measured < 0 ? [] : [{ points: Array.from(seen.columns[name], (x, i) => [x, seen.y[i]]), color: "var(--soft)", radius: 2, opacity: 0.6 }]),
      ...(truth ? [{ above: true, color: "var(--run-5)", radius: 2.2, points: points(truth({ [name]: line }, LINE)).filter((_, i) => i % 5 === 0) }] : []),
    ],
  });
  const shown = laws(all);
  plot($("broken"), {
    x: { title: name }, y: { title: "Residual (left − right side). Pale: at the start" }, legend: true, references: [...here, { axis: "y", at: 0, name: "fulfilled:" }],
    lines: [...shown.map((k) => ({ name: "", color: colorOfEquation(k), faded: 0.3, points: points(inside.sides[k]({ ...start, [name]: line }, LINE)) })), ...shown.map((k) => ({ name: inside.names[k], color: colorOfEquation(k), points: points(inside.sides[k](given, LINE)) }))],
  });
}

function drawWide(all, place) {
  const { inside, predict, truth, solution, seen, spans, used, sides, values, start } = all, shown = laws(all), menu = $("which-law");
  if (menu.dataset.for !== shown.join()) { menu.dataset.for = shown.join(); menu.replaceChildren(...shown.map((k) => element("option", { value: k }, inside.names[k]))); }
  const k = Number(menu.value) || shown[0] || 0;
  const over = (work, weights) => (grid, count) => work({ ...weights, ...grid }, count);
  // The scale is that of the start, so that one sees the colours go.
  const scaled = Object.fromEntries(Object.entries(spans).map(([name, [low, high]]) => [name, Float64Array.from({ length: 400 }, (_, i) => low + (high - low) * ((0.5 + (i + 1) * (name === used[0] ? 0.754877 : name === used[1] ? 0.56984 : 0.4301)) % 1))]));
  const first = Math.max(most(inside.sides[k]({ ...start, ...scaled }, 400)), 1e-9);
  drawMaps($("inside-maps"), {
    maps: [
      { title: "The network", predict: over(predict, values) },
      ...(truth ? [{ title: solution, predict: truth }] : []),
      { title: (list) => `Residual: up to ${short(most(list), 2)}`, predict: over(inside.sides[k], values), ends: () => [-first, first] },
    ],
    rows: seen, names: sides, used, ranges: spans, dots: false, still: place, mark: place,
  });
  drawTiles(all, place);
}

/** What every neuron adds, as small maps with the same scale. */
function drawTiles({ inside, spans, sides, values }, place) {
  const { pen, width, height } = prepare($("tiles")), many = inside.parts.length;
  if (!many || !width) return;
  // As many beside each other as make them largest.
  const sized = (columns) => Math.min(width / columns, height / Math.ceil(many / columns)) - 6;
  const columns = Array.from({ length: many }, (_, i) => i + 1).reduce((best, one) => (sized(one) > sized(best) ? one : best), 1), size = sized(columns);
  if (size < 6) return;
  const [a, b] = sides, grid = { ...values, ...place }, count = TILE * TILE, at = ([low, high], i) => low + ((high - low) * (i + 0.5)) / TILE;
  grid[a] = Float64Array.from({ length: count }, (_, i) => at(spans[a], i % TILE));
  grid[b] = Float64Array.from({ length: count }, (_, i) => at(spans[b], TILE - 1 - Math.floor(i / TILE)));
  const found = inside.parts.map((part) => part(grid, count)), top = Math.max(...found.map(most), 1e-9);
  pen.imageSmoothingEnabled = false;
  found.forEach((list, n) => {
    const sheet = new OffscreenCanvas(TILE, TILE), ink = sheet.getContext("2d"), image = ink.createImageData(TILE, TILE);
    list.forEach((v, i) => image.data.set([...(Number.isFinite(v) ? colorOf((v / top + 1) / 2) : cssColor("--page")), 255], 4 * i));
    ink.putImageData(image, 0, 0);
    pen.drawImage(sheet, (n % columns) * (size + 6), Math.floor(n / columns) * (size + 6), size, size);
  });
}

/** One step of the training at one place, from the answer of the network to the weights that move. */
function drawSteps(all, place) {
  const { inside, equations, values, run, k, learned } = all, given = { ...values, ...place }, one = (work) => work(given, 1)[0];
  const card = (title, ...children) => element("section", {}, element("h3", {}, title), ...children), row = (left, right, k) => element("div", { class: "fact", ...(k === undefined ? {} : { style: `--run:${colorOfEquation(k)}` }) }, left, element("b", {}, right));
  const where = Object.entries(place).map(([name, value]) => `${name} = ${short(value, 3)}`).join(", ");
  const cards = [
    card(`1. Output of the network at ${where}`, ...inside.slopes.map(({ text, run: work }) => row(formula(text), signed(one(work))))),
    card("2. Inserted into the equations: residual", ...laws(all).map((n) => row(formula(equations[n].text), signed(one(inside.sides[n])), n))),
  ];
  if (run) {
    const total = run.cost[k], next = run.path[k + 1];
    cards.push(card(`3. Mean of the squares: cost ${short(total, 3)}`, ...inside.names.map((name, n) => row(element("span", {}, element("i"), `${name}${equations[n].weight === 1 ? "" : ` ×${short(equations[n].weight, 3)}`}`), short(run.parts[n][k], 2), n)), ...(run.parts.length > inside.names.length ? [row("data term", short(run.parts.at(-1)[k], 2))] : [])));
    const moves = next ? learned.map((name, i) => [name, run.path[k][i], next[i]]).sort((p, q) => Math.abs(q[2] - q[1]) - Math.abs(p[2] - p[1])).slice(0, 4) : [];
    cards.push(card(next ? `4. ${run.name} updates the weights. Largest changes:` : "4. Last step: no further updates", ...moves.map(([name, from, to]) => row(formula(name), `${signed(from)} → ${signed(to)}`))));
  }
  $("one-step").replaceChildren(...cards);
}

/** What each equation costs after every step, and how hard it pulls at the weights. */
export function drawShares({ inside, equations, run, k, last }) {
  const x = { title: "Step", range: [0, Math.max(last, 1)] }, some = equations.flatMap(({ weight }, n) => (weight ? [n] : []));
  const chart = (id, title, lines) => plot($(id), { x, y: { title, log: true }, cursor: k, tooltip: id === "shares", lines });
  $("share-keys").replaceChildren(...inside.names.map((name, n) => element("span", { style: `--run:${colorOfEquation(n)}` }, element("i"), name)));
  chart("shares", "Share of the cost", some.map((n) => ({ name: inside.names[n], color: colorOfEquation(n), points: run.parts[n].map((v, step) => [step, v]) })));
  chart("pulls", "Gradient norm", some.map((n) => ({ name: inside.names[n], color: colorOfEquation(n), points: run.pulls.steps.map((step, i) => [step, run.pulls.each[n][i]]) })));
}

/** The numbers of the law that are looked for, on their way. `real` are those the data were made with. */
export function drawFound({ sought, learned, real, run, k, last }) {
  $("found-keys").replaceChildren(...sought.map((name, n) => element("span", { style: `--run:${COLORS[n % COLORS.length]}` }, element("i"), `${name} = ${short(run.path[k][learned.indexOf(name)], 4)}`)));
  plot($("found"), {
    x: { title: "Step", range: [0, Math.max(last, 1)] }, y: { title: "Parameter of the equation" }, cursor: k, tooltip: true,
    lines: sought.map((name, n) => ({ name, color: COLORS[n % COLORS.length], points: run.path.map((w, step) => [step, w[learned.indexOf(name)]]) })),
    references: real ? sought.filter((name) => name in real).map((name) => ({ axis: "y", at: real[name], name: `true ${name} =` })) : [],
  });
}
