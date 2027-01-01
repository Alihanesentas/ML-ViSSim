// Gradient descent, step by step, on a phone. Every part is a page with its own picture above its words, and one swipe brings the next: both move together.
//
// One scene behind the pages draws all surfaces, and each picture keeps a copy. So the next page is there before a finger pulls it in,
// and the phone has to hold only one scene. A walk plays when its page has arrived, and has a bar to go through it by hand.
import { drawing, element, short } from "../core/format.js";
import { calm } from "../core/page.js";
import { onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";
import { BEST, costOf, gridOf } from "./learn.js";
import { all, fitOf, ONE, PARTS, pictureOf, START, STEPS, topics, weightsAt } from "./parts.js";

const $ = (id) => document.getElementById(id), PACE = 130; // milliseconds for one step
const track = document.querySelector("article"), sections = [...track.children], last = sections.length - 1;
const source = $("surface");

// ---- What stands in the frame of every part

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const PLAY = "M7 4l13 8l-13 8z", PAUSE = "M7 4v16M17 4v16";

const views = PARTS.map((part, k) => {
  const frame = sections[k].querySelector(".frame"), view = { part, frame, time: part.end ? STEPS : 0 };
  if (part.big === "surface") {
    Object.assign(view, { canvas: element("canvas"), labels: element("div", { class: "labels" }) });
    frame.append(view.canvas, view.labels);
  }
  if (part.fit || part.big === "fit") {
    const svg = drawing("svg", { class: `fit${part.mistakes ? " with-mistakes" : ""}` });
    frame.append(svg);
    frame.classList.toggle("on-data", part.big === "fit");
    view.fit = fitOf(svg);
    view.fit(START);
  }
  if (part.names) frame.after(element("ul", { class: "who" }, ...part.runs.map(({ color, name }) => element("li", { style: `--run:var(${color})` }, element("i"), name))));
  if (part.walk) {
    view.bar = element("input", { type: "range", min: 0, max: STEPS, step: 1, value: 0, "aria-label": "Step", oninput: () => { stop(); show(k, +view.bar.value); } });
    view.button = element("button", { type: "button", class: "play", onclick: () => (playing?.k === k ? stop() : play(k)) });
    view.said = element("output");
    frame.after(element("div", { class: "player" }, view.button, view.bar, view.said));
    face(view, false);
  }
  return view;
});
function face({ button }, on) {
  button.replaceChildren(icon(on ? PAUSE : PLAY));
  button.setAttribute("aria-label", on ? "Pause" : "Play");
}

// ---- Surfaces

const scene = Object.assign(new Scene(source, $("labels"), { bold: 1.3 }), { tidy: true });
scene.setSurface(gridOf([-3, 4], [-2.2, 4]), { places: [BEST], cost: costOf(BEST) }, null, true);
scene.drawNow(1e4);
let runs = null;

/** Draws the surface of a part at its time, and copies it. The numbers at the axes change only with the view. */
function paint({ part, canvas, labels, time }, numbers) {
  if (!source.clientWidth) return;
  if (part.runs !== runs) scene.setRuns(runs = part.runs);
  const { space, turning } = scene.cameras;
  // A little further away than in a wide window: the names at the axes need the room.
  space.position.set(...(part.from ?? [2.1, 3.9, 3.4])).multiplyScalar(1.1);
  turning.target.set(0, 0.3, 0);
  space.lookAt(turning.target);
  scene.setTime(time);
  scene.drawNow(0);
  if (canvas.width !== source.width || canvas.height !== source.height) Object.assign(canvas, { width: source.width, height: source.height });
  const pen = canvas.getContext("2d");
  pen.clearRect(0, 0, canvas.width, canvas.height);
  pen.drawImage(source, 0, 0);
  if (numbers) labels.replaceChildren(...[...$("labels").children].map((one) => one.cloneNode(true)));
}

/** Shows a part at a time, which may lie between two steps. */
function show(k, time) {
  const view = views[k], { part } = view, run = part.runs[0], step = Math.floor(time);
  view.time = time;
  paint(view, false);
  view.fit?.(weightsAt(run, time));
  view.bar.value = step;
  view.bar.style.setProperty("--fill", `${(100 * step) / STEPS}%`);
  view.said.textContent = `${step} of ${STEPS}`;
  if (!part.fit) return;
  $("walked").textContent = short(run.cost[step], 3);
  $("steps").textContent = `${step} ${step === 1 ? "step" : "steps"}`;
}

let now = -1, order = 0;
/** All surfaces anew, one in each frame, and first the one that is seen. */
function paintAll() {
  const mine = ++order, waiting = views.filter(({ canvas }) => canvas).sort((a, b) => Math.abs(views.indexOf(a) - now) - Math.abs(views.indexOf(b) - now));
  const next = () => {
    if (mine !== order || !waiting.length) return;
    paint(waiting.shift(), true);
    requestAnimationFrame(next);
  };
  next();
}

// ---- Playing

let playing = null;
function stop() {
  if (!playing) return;
  cancelAnimationFrame(playing.frame);
  face(views[playing.k], false);
  playing = null;
}
function play(k) {
  stop();
  const view = views[k], from = view.time >= STEPS ? 0 : view.time, mine = playing = { k };
  face(view, true);
  let begun;
  const go = (ms) => {
    if (playing !== mine) return;
    const time = Math.min(from + (ms - (begun ??= ms)) / PACE, STEPS);
    show(k, time);
    if (time < STEPS) mine.frame = requestAnimationFrame(go);
    else stop();
  };
  mine.frame = requestAnimationFrame(go);
}

// ---- All simulations

const picture = (one) => element("a", { href: one.href, title: one.title, tabindex: -1 }, element("img", { alt: "", width: 640, height: 400 }));
const shelves = PARTS.flatMap((part, k) => (part.big !== "shelf" ? [] : [{ k, shelf: element("div", { class: "shelf", "aria-hidden": "true" }), shown: [] }]));
for (const { k, shelf } of shelves) views[k].frame.append(shelf);
function hang(one, list, lit = () => true) {
  one.shown = list;
  one.shelf.replaceChildren(...list.map((page) => { const link = picture(page); link.classList.toggle("on", lit(page)); return link; }));
  one.shelf.style.setProperty("--columns", list.length > 12 ? 8 : list.length > 4 ? 3 : 2);
  fetchPictures(one);
}
/** The pictures are fetched when somebody comes near them. */
const fetchPictures = ({ k, shelf, shown }) => { if (now >= k - 2) [...shelf.children].forEach(({ firstChild }, n) => { firstChild.src = pictureOf(shown[n]); }); };
const chips = topics.map(([name], k) => element("button", { type: "button", onclick: () => speakOf(k) }, name));
function speakOf(k) {
  const [name, pages] = topics[k];
  chips.forEach((one, n) => one.setAttribute("aria-pressed", n === k));
  chips[k].parentElement.scrollTo({ left: chips[k].offsetLeft - 20, behavior: calm() ? "auto" : "smooth" });
  $("titles").replaceChildren(...pages.map(([href, title]) => element("a", { href }, title)));
  hang(shelves[0], all.filter((one) => one.name === name));
}
$("topic").replaceWith(element("div", { class: "topics-row" }, ...chips));
speakOf(0);
hang(shelves[1], all, ({ lab }) => lab);

// ---- From page to page

const go = (k) => sections[Math.min(Math.max(k, 0), last)].scrollIntoView({ behavior: calm() ? "auto" : "smooth" });
$("back").onclick = () => go(now - 1);
$("next").onclick = () => go(now + 1);
function look() {
  const middle = track.scrollTop + track.clientHeight / 2, k = Math.max(sections.findLastIndex((one) => one.offsetTop <= middle), 0);
  if (k === now) return;
  now = k;
  document.body.dataset.part = k + 1;
  $("count").textContent = `${k + 1} of ${last + 1}`;
  $("back").disabled = !k;
  $("next").disabled = k === last;
  stop();
  shelves.forEach(fetchPictures);
}
/** A walk plays once, when its page stands still. */
function arrive() {
  const view = views[now];
  if (!view.part.walk || view.played || playing) return;
  view.played = true;
  if (calm()) show(now, STEPS);
  else play(now);
}
let rest;
track.addEventListener("scroll", () => {
  look();
  clearTimeout(rest);
  rest = setTimeout(arrive, 160);
}, { passive: true });

$("cost").textContent = short(costOf(START), 3);
look();
views.forEach(({ part }, k) => { if (part.walk) show(k, 0); });
let sized;
new ResizeObserver(() => {
  clearTimeout(sized);
  sized = setTimeout(() => { scene.drawNow(0); paintAll(); }, 60);
}).observe(source);
onTheme(() => {
  scene.recolour();
  paintAll();
  shelves.forEach(fetchPictures);
});
