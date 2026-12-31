// A sketch of the lab: a screen for everything, all of them on the same rows, the same model and the same step.
import { post } from "../core/api.js";
import { drawing, element, short } from "../core/format.js";
import { prepare } from "../core/neurons.js";
import { $, say } from "../core/page.js";
import { cssColor, onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";
import { Profiles, middleRow } from "./profile.js";
import { RowMap } from "./rowmap.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const FONT = "12px Barlow, system-ui, sans-serif";
const percent = (part) => `${(100 * part).toFixed(0)} %`;
let page, wide = null;
const lab = { row: 0, at: {}, moved: false, map: "pca", maps: {}, tint: "y", screens: [], tested: null };
const run = () => page.state.result.runs[0];
const color = (name) => `rgb(${cssColor(name)})`;

// ---- The screens

const KINDS = {
  features: { title: "Features", size: 4, make: (host, tell) => {
    const profiles = new Profiles(host, { onmove: (name, value) => { lab.at = { ...lab.at, [name]: value }; lab.moved = true; drawAll(["features", "predictions"]); } });
    return { draw: (values) => {
      const { result } = page.state, { seen, used, predict, truth } = result, [low, high] = heights(seen.y);
      const columns = Object.keys(seen.columns).filter((name) => used.includes(name)).map((name) => ({ name, low: lab.spans[name][0], high: lab.spans[name][1] }));
      const lines = result.runs.map((one) => ({ color: color(one.color), predict: (given, count) => predict({ ...page.valuesOf(one), ...given }, count) }));
      if (truth) lines.push({ color: color("--soft"), dashed: true, predict: (given, count) => truth({ ...lab.at, ...given }, count) });
      profiles.show({ columns, at: lab.at, lines, heights: [low, high] });
      const back = element("button", { type: "button", class: "text", hidden: !lab.moved, onclick: () => choose(lab.row) }, "Back to the row");
      tell(lab.moved ? `row ${lab.row + 1}, changed by hand` : `along each one, the others as in row ${lab.row + 1}`, back);
    } };
  } },
  training: { title: "Training", size: 2, make: (host, tell) => {
    const canvas = element("canvas", { class: "ground", "aria-label": "The cost over the plane in which the weights moved most" }), labels = element("div", { class: "labels", "aria-hidden": "true" });
    host.append(canvas, labels);
    const scene = new Scene(canvas, labels, { names: ["main direction", "second direction", "cost"], bold: 1.5 });
    onTheme(() => scene.recolour());
    let last;
    return { scene, draw: () => {
      const { result, time, playing } = page.state, { surface } = result;
      if (last !== result && surface?.ways) {
        last = result;
        scene.setSurface(surface, { places: [], cost: Math.min(...surface.cost.flat()) }, null, true);
        const none = (one) => one.cost.map(() => 0);
        scene.setRuns(surface.ways.map((way, k) => ({ ...way, color: result.runs[k].color, cost: result.runs[k].cost, slope0: none(result.runs[k]), slope1: none(result.runs[k]), bare: true })));
        tell(`${percent(surface.held[0])} of the way lies in this plane`);
      }
      scene.setTime(time, !playing);
    } };
  } },
  data: { title: "Data", size: 2, make: (host, tell) => {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "Every row as a dot, near each other where they are alike" });
    host.append(canvas);
    const map = new RowMap(canvas, { onpick: choose });
    const pick = (name, options) => element("select", { "aria-label": name, onchange: ({ target }) => { lab[name === "Map" ? "map" : "tint"] = target.value; tellNow(); needMap().then(() => drawAll(["data"])); } }, ...options.map(([value, label]) => element("option", { value, selected: lab[name === "Map" ? "map" : "tint"] === value }, label)));
    const tellNow = () => tell("", pick("Map", [["pca", "PCA"], ["umap", "UMAP"]]), pick("Colour", [["y", "true y"], ["off", "how far off"]]));
    tellNow();
    return { draw: (values, large) => {
      const { seen, predict } = page.state.result, there = lab.maps[lab.map];
      if (!there) return;
      let parts;
      if (lab.tint === "y") { const low = Math.min(...seen.y), high = Math.max(...seen.y); parts = seen.y.map((v) => (v - low) / (high - low || 1)); }
      else {
        // The colours stay those of the first step, so one sees the errors fade.
        const said = predict({ ...values, ...seen.columns }, seen.y.length), most = lab.off;
        parts = seen.y.map((v, i) => 0.5 + (0.5 * (said[i] - v)) / most);
      }
      map.show({ places: there.places, parts, chosen: lab.row, ways: large ? there.ways : null });
    } };
  } },
  predictions: { title: "Predictions", size: 2, make: (host, tell) => {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "What the model predicts against the true y" });
    host.append(canvas);
    return { draw: (values) => {
      const { seen, new: fresh, predict } = page.state.result, { pen, width, height } = prepare(canvas), [low, high] = heights(seen.y);
      if (width < 60 || height < 60) return;
      const left = 36, x = (v) => left + ((width - left - 10) * (v - low)) / (high - low), y = (v) => height - 26 - ((height - 34) * (v - low)) / (high - low);
      Object.assign(pen, { font: FONT, strokeStyle: color("--line"), fillStyle: color("--soft"), lineWidth: 1 });
      pen.beginPath(); pen.moveTo(x(low), y(low)); pen.lineTo(x(high), y(high)); pen.stroke();
      const dots = ({ columns, y: ys }, tone, radius, alpha) => {
        const said = predict({ ...values, ...columns }, ys.length);
        Object.assign(pen, { fillStyle: tone, globalAlpha: alpha });
        ys.forEach((v, i) => { pen.beginPath(); pen.arc(x(v), Math.min(Math.max(y(said[i]), 4), height - 22), radius, 0, 7); pen.fill(); });
        pen.globalAlpha = 1;
        const mean = ys.reduce((sum, v) => sum + v, 0) / ys.length;
        return 1 - ys.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0) / ys.reduce((sum, v) => sum + (v - mean) ** 2, 0);
      };
      dots(seen, color("--soft"), 1.75, 0.45);
      const good = dots(fresh, color(run().color), 2.25, 0.85);
      if (!lab.moved) {
        const i = lab.row, one = predict({ ...values, ...lab.at }, 1)[0];
        pen.beginPath(); pen.arc(x(seen.y[i]), y(one), 6, 0, 7);
        Object.assign(pen, { strokeStyle: color("--ink"), lineWidth: 1.75 }); pen.stroke();
      }
      pen.fillStyle = color("--soft");
      pen.textAlign = "right"; pen.fillText(short(high, 2), left - 6, y(high) + 8); pen.fillText(short(low, 2), left - 6, y(low)); pen.fillText("true y", width - 10, height - 6);
      pen.textAlign = "left"; pen.fillText("predicted", left + 4, 12);
      tell(`R² ${good < -9 ? "far below 0" : good.toFixed(2)} on new rows`);
    } };
  } },
  compare: { title: "Compare", size: 2, make: (host, tell) => {
    const canvas = element("canvas", { class: "whole", role: "img", "aria-label": "The error of every model on rows it has not learned from" }), button = element("button", { type: "button", class: "begin" }, "Test it against ready models");
    host.append(canvas, button);
    button.addEventListener("click", () => test(() => drawAll(["compare"])));
    return { draw: () => {
      const { tested } = lab;
      button.hidden = !!tested;
      if (!tested) return tell("");
      const { pen, width, height } = prepare(canvas), rows = [...tested.models].sort((a, b) => a.mean - b.mean).slice(0, Math.max(3, Math.floor(height / 23))), tall = Math.min(height / rows.length, 34), most = Math.max(...rows.flatMap((one) => one.errors)) * 1.04, left = Math.min(width * 0.44, 156);
      pen.font = "13px Barlow, system-ui, sans-serif";
      rows.forEach((one, k) => {
        const own = one.name === "own", y = tall * (k + 0.5), x = (v) => left + ((width - left - 50) * v) / most, tone = own ? color(run().color) : color("--soft");
        pen.fillStyle = own ? color("--ink") : color("--soft"); pen.textAlign = "left"; pen.fillText(one.label, 0, y + 4);
        pen.textAlign = "right"; pen.fillText(short(one.mean, 3), width, y + 4);
        Object.assign(pen, { fillStyle: tone, globalAlpha: 0.55 });
        for (const v of one.errors) { pen.beginPath(); pen.arc(x(v), y, 3, 0, 7); pen.fill(); }
        pen.globalAlpha = 1; pen.fillStyle = own ? tone : color("--ink"); pen.fillRect(x(one.mean) - 1, y - 8, 2, 16);
      });
      tell(tested.going ? `split ${tested.done} of ${tested.splits}` : `error on new rows, ${tested.splits} splits`);
    } };
  } },
};

/** A page of the site as a screen: it keeps its own steps. */
const pageScreen = (title, address) => ({ title, size: 2, make: (host, tell) => {
  host.append(element("iframe", { src: `${address}${address.includes("?") ? "&" : "?"}screen=1`, title }));
  tell("its own example and steps");
  return { draw() {} };
} });
const MENU = [
  ["On your data", [["features", "Features"], ["training", "Training"], ["data", "Data"], ["predictions", "Predictions"], ["compare", "Compare"]]],
  ["Another model on your data", [["", "Decision tree"], ["", "Random forest"], ["", "Neural network"], ["", "Finding groups"], ["", "Odd ones out"]]],
  ["With their own example", [["lab.html?page=ants", "Ants find the way"], ["maze.html", "Learning agent"], ["lab.html?page=balance", "Keeping it upright"], ["lab.html?page=swarms", "Swarms"]]],
];

// ---- What all of them share

const heights = (ys) => { const low = Math.min(...ys), high = Math.max(...ys), room = 0.06 * (high - low || 1); return [low - room, high + room]; };

function choose(row) {
  const { seen } = page.state.result;
  Object.assign(lab, { row, moved: false, at: Object.fromEntries(Object.entries(seen.columns).map(([name, xs]) => [name, xs[row]])) });
  drawAll();
}

async function needMap() {
  if (lab.maps[lab.map]) return;
  const asked = lab.maps, kind = lab.map;
  asked[kind] = await post("map_rows", { ...page.asked(), kind });
}

async function test(then) {
  const body = { ...page.asked(), test: { folds: 5, rounds: 1, hold: "random", starts: 1, tuned: true } };
  const about = await post("begin_test", body), models = [{ name: "own", label: "Your model" }, ...about.ready].map((one) => ({ ...one, errors: [] }));
  lab.tested = { models, done: 0, splits: about.splits, going: true };
  for (let split = 0; split < about.splits; split++) {
    const { models: told } = await post("test_split", { ...body, rivals: about.ready.map(({ name }) => name), split });
    told.forEach(({ error }, k) => { models[k].errors.push(error); models[k].mean = models[k].errors.reduce((a, b) => a + b, 0) / models[k].errors.length; });
    lab.tested.done++;
    then();
  }
  lab.tested.going = false;
  then();
}

function drawAll(only) {
  if (!page.state.result?.seen) return;
  const values = page.valuesOf(run());
  for (const one of lab.screens) if (one.seen && (!only || only.includes(one.kind))) one.screen.draw(values, one === wide);
}

function add(kind) {
  const { title, size, make } = KINDS[kind] ?? pageScreen(MENU.flatMap(([, list]) => list).find(([key]) => key === kind)[1], kind);
  const more = element("div", { class: "more" }), said = element("p", {}), body = element("div", { class: "body" });
  const one = { kind, seen: true }, head = element("header", {}, element("h2", {}, title), said, more,
    element("button", { type: "button", "aria-label": `Enlarge ${title}`, title: "Large, and small again", onclick: () => { wide?.host.classList.remove("wide"); wide = wide === one ? null : one; wide?.host.classList.add("wide"); arrange(); } }, icon("M14 4h6v6M10 20H4v-6")),
    element("button", { type: "button", "aria-label": `Close ${title}`, title: "Close", onclick: () => { if (wide === one) wide = null; one.host.remove(); lab.screens.splice(lab.screens.indexOf(one), 1); watcher.unobserve(one.host); sight.unobserve(one.host); one.screen.scene?.renderer.dispose(); arrange(); } }, icon("M6 6l12 12M18 6 6 18")));
  one.host = element("section", { class: "screen", "data-kind": KINDS[kind] ? kind : "page", "aria-label": title, style: `--size:${size}` }, head, body);
  $("screens").append(one.host);
  one.screen = make(body, (text, ...controls) => { if (said.textContent !== text) said.textContent = text; if (controls.length && (more.childElementCount !== controls.length || controls[0].hidden !== more.firstChild.hidden)) more.replaceChildren(...controls); });
  lab.screens.push(one);
  watcher.observe(one.host);
  sight.observe(one.host);
  arrange();
  return one;
}
const watcher = new ResizeObserver((entries) => { for (const { target } of entries) { const one = lab.screens.find(({ host }) => host === target); if (one?.seen && page.state.result?.seen) one.screen.draw(page.valuesOf(run()), one === wide); } });
const sight = new IntersectionObserver((entries) => { for (const { target, isIntersecting } of entries) { const one = lab.screens.find(({ host }) => host === target); if (one) { one.seen = isIntersecting; if (isIntersecting) drawAll([one.kind]); } } });

function arrange() { $("screens").dataset.count = lab.screens.length; }

// ---- The way in from the page

export function begin(given) {
  page = given;
  document.body.dataset.lab = "";
  const menu = element("div", { id: "menu", hidden: true }, ...MENU.map(([group, list]) => element("div", { role: "group", "aria-label": group }, element("h3", {}, group), ...list.map(([key, label]) => element("button", { type: "button", disabled: !key, onclick: () => { menu.hidden = true; add(key); drawAll(); } }, label)))));
  const plus = element("button", { type: "button", id: "plus", "aria-label": "Add a screen", title: "Add a screen", onclick: () => { menu.hidden = !menu.hidden; } }, icon("M12 5v14M5 12h14"));
  $("bench").querySelector(".top").append(plus, menu);
  $("bench").after(element("section", { id: "screens", "aria-label": "Screens" }), element("section", { id: "timeline", "aria-label": "Playback" }, element("canvas", { id: "way", "aria-hidden": "true" })));
  $("timeline").append($("player"));
  for (const kind of ["features", "training", "data", "predictions", "compare"]) add(kind);
  onTheme(() => { drawAll(); drawWay(); });
  new ResizeObserver(drawWay).observe($("way"));
  Object.assign(window, { lab, page, drawAll, test, needMap, add, choose });
}

export async function showLab() {
  const { result } = page.state, { seen } = result, sign = JSON.stringify([page.state.plan.data, seen.y.length]);
  lab.spans = Object.fromEntries(Object.entries(seen.columns).map(([name, xs]) => [name, [Math.min(...xs), Math.max(...xs)]]));
  const first = { ...result.fixed, ...Object.fromEntries(result.learned.map((name, i) => [name, run().path[0][i]])) }, said = result.predict({ ...first, ...seen.columns }, seen.y.length);
  lab.off = Math.max(...seen.y.map((v, i) => Math.abs(v - said[i]))) * 0.5 || 1;
  lab.tested = null;
  if (sign !== lab.sign) { Object.assign(lab, { sign, maps: {} }); choose(middleRow(seen.columns, seen.y.length)); }
  drawAll(); drawWay();
  try { await needMap(); } catch (error) { say(error.message); }
  drawAll();
}

export function stepLab() { if (lab.spans) drawAll(["features", "training", "data", "predictions"]); }

/** The bar of the steps is the curve of the cost. */
function drawWay() {
  const { result } = page.state;
  if (!result) return;
  const { pen, width, height } = prepare($("way")), all = result.runs.flatMap((one) => [...one.cost]).filter((v) => v > 0), low = Math.log(Math.min(...all)), high = Math.log(Math.max(...all));
  const box = $("time").getBoundingClientRect(), left = box.left - $("way").getBoundingClientRect().left, x = (k) => left + 2 + ((box.width - 4) * k) / result.last;
  for (const one of result.runs) {
    pen.beginPath();
    one.cost.forEach((v, k) => pen.lineTo(x(k), height - 7 - ((height - 14) * (Math.log(Math.max(v, 1e-300)) - low)) / (high - low || 1)));
    Object.assign(pen, { strokeStyle: color(one.color), lineWidth: 1.75, lineJoin: "round" });
    pen.stroke();
  }
}
