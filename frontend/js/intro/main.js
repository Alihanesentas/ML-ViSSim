// The introduction: a row of slides, each with a picture that plays. The browser itself does the swiping, so a finger always has hold of it.
// No slide turns by itself. What the pictures show first was calculated by the backend of the lab: backend/tests/unit/record_intro.py and
// record_slides.py. What somebody changes is calculated here, in live/*.js, and the tests compare both.
import { showCourse } from "../core/course.js";
import { drawing, element } from "../core/format.js";
import { calm } from "../core/page.js";
import { fill } from "../core/slider.js";
import { onTheme } from "../core/theme.js";
import { Bench } from "./bench.js";
import { View } from "./view.js";

const $ = (id) => document.getElementById(id);
const deck = $("deck"), bar = $("time"), slides = [...deck.children], last = slides.length - 1;

try { localStorage.setItem("intro", "seen"); } catch { /* Then it comes again next time. */ }

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const PLAY = "M8 5l11 7l-11 7z", PAUSE = "M8 5v14M16 5v14", LEFT = "M15 5l-7 7l7 7", RIGHT = "M9 5l7 7l-7 7", LESS = "M7 6v12M17 6l-7 6l7 6", MORE = "M17 6v12M7 6l7 6l-7 6";
$("back").append(icon(LEFT));
$("next").append(icon(RIGHT));
$("less").append(icon(LESS));
$("more").append(icon(MORE));

// ---- The pictures. Each is a module with { seconds, at(part from 0 to 1), told(): what stands below,
// choose(value), course(): { what, rows } for the colours of the bar, each row a function of the part that is low when it is good }.
// One that calculates in the page has more, see bench.js for what stands below the words, and view.js for the hand in the picture:
// { knobs, set(name, value), effect(name, value), effects, sum(part), lit(key), chart(part), state(), restore(state) } and { hint, grab, click, over }.
// steps, stepOf(part) and partOf(step) tell where its steps are.

const shows = slides.map(() => null), views = slides.map(() => null), benches = slides.map(() => null), asked = slides.map(() => null);
const data = {};
const host = (k) => ({
  frame: slides[k].querySelector(".picture"), view: views[k], chosen: (selector) => (selector ? slides[k].querySelector(selector)?.value : chip(k)),
  data: (name) => (data[name] ??= fetch(`assets/intro/${name}.json`).then((answer) => answer.json())),
  redraw: () => shows[k]?.at(parts[k]),
  renew: (how) => renew(k, how),
  menu: (name, value) => menu(k, name, value),
});
/** The run of a slide is another one. However often that is said, everything is drawn once for every picture of the screen. */
const fresh = new Map();
function renew(k, { from } = {}) {
  const waits = fresh.has(k);
  fresh.set(k, from ?? fresh.get(k));
  if (waits || !shows[k]) return;
  requestAnimationFrame(() => {
    const start = fresh.get(k);
    fresh.delete(k);
    if (k !== now) return;
    paint();
    benches[k]?.renew();
    put(k, start !== undefined && !calm() ? start : parts[k]);
    if (start !== undefined && !calm()) { paused = -1; run(true); }
  });
}
/** Chooses a chip for a slide, or tells which one is chosen. */
function chip(k, value) {
  if (value !== undefined) for (const one of slides[k].querySelectorAll(".chips input")) one.checked = one.value === value;
  return slides[k].querySelector(".chips :checked")?.value;
}
/** The same for one of its menus. */
function menu(k, name, value) {
  const one = slides[k].querySelector(`select[name=${name}]`);
  if (value !== undefined) one.value = value;
  return one.value;
}
const parts = slides.map(() => 0);
function prepare(k) {
  if (!slides[k]) return null;
  return (asked[k] ??= import(`./shows/${slides[k].dataset.show}.js`).then(async ({ default: make, hold }) => {
    // A picture that can be held is drawn again when it is turned. While it plays, the next moment does that.
    if (hold) views[k] = new View(slides[k].querySelector(".picture"), hold, () => { if (!running || k !== now) shows[k]?.at(parts[k]); });
    shows[k] = await make(host(k));
    const show = shows[k], call = (name) => show[name] && ((...given) => show[name](...given));
    if (show.knobs || show.sum || show.chart) benches[k] = new Bench(slides[k].querySelector(".words"), show, { chip: (value) => chip(k, value), bar: views[k]?.bar, renew: () => renew(k), goTo: stand });
    if (views[k] && (show.grab || show.click || show.over)) views[k].hand = { grab: call("grab"), click: call("click"), over: call("over"), done: () => benches[k]?.settle() };
    if (show.hint) views[k]?.invite(show.hint);
    put(k, calm() ? 1 : 0);
    slides[k].dataset.drawn = "";
  }).catch((error) => { console.error(error); asked[k] = null; }));
}
function put(k, part) {
  parts[k] = part;
  shows[k].at(part);
  benches[k]?.at(part);
  if (k !== now) return;
  $("told").textContent = shows[k].told?.() ?? "";
  bar.value = part * bar.max;
  fill(bar);
}
/** The bar below has the colours of the run that the picture shows. */
function paint() {
  const { what, rows = [] } = shows[now].course?.() ?? {};
  showCourse(bar, rows.map((valueAt) => Array.from({ length: 97 }, (_, n) => valueAt(n / 96))), { what, ruler: false });
}

// ---- Where one is

const marks = slides.map(({ dataset }, k) => element("button", { type: "button", "aria-label": `Slide ${k + 1}: ${dataset.name}`, onclick: () => go(k) }, element("span", {}, dataset.name)));
$("marks").append(...marks);
let now = -1, goal = 0, still = true, running = false;

function go(k, smooth = !calm()) {
  goal = Math.min(Math.max(k, 0), last);
  deck.scrollTo({ left: goal * deck.clientWidth, behavior: smooth ? "smooth" : "instant" });
}
function look() {
  const k = Math.min(Math.max(Math.round(deck.scrollLeft / Math.max(deck.clientWidth, 1)), 0), last);
  if (k === now) return;
  now = goal = k;
  document.body.dataset.part = k + 1;
  delete document.body.dataset.rests;
  marks.forEach((one, n) => {
    one.classList.toggle("seen", n <= k);
    if (n === k) one.setAttribute("aria-current", "true"); else one.removeAttribute("aria-current");
  });
  slides.forEach((one, n) => { one.inert = n !== k; });
  $("count").textContent = `${k + 1} / ${last + 1}`;
  $("back").disabled = !k;
  $("next").disabled = k === last;
  $("told").textContent = "";
  $("turn").toggleAttribute("data-still", slides[k].dataset.show === "wall");
  for (const id of ["less", "more"]) $(id).disabled = !shows[k]?.steps;
}

// ---- Playing

let before = 0, paused = -1; // the slide somebody has stopped
function face() {
  $("play").replaceChildren(icon(running ? PAUSE : PLAY));
  $("play").setAttribute("aria-label", running ? "Pause" : "Play");
}
function run(on) {
  if (running === on) return;
  running = on;
  face();
  if (on) { before = 0; requestAnimationFrame(tick); }
}
function tick(ms) {
  if (!running) return;
  const show = shows[now], gone = before ? Math.min(ms - before, 150) : 0;
  before = ms;
  requestAnimationFrame(tick);
  // While a finger moves the slides, the phone has nothing else to draw.
  if (!still || !show) return;
  put(now, Math.min(parts[now] + gone / (1000 * show.seconds), 1));
  if (parts[now] === 1) run(false);
}
/** A slide stands still: its picture begins, and those beside it are made ready. */
async function arrive() {
  still = true;
  const k = now;
  await prepare(k);
  if (k !== now || !still) return;
  paint();
  benches[k]?.renew();
  for (const id of ["less", "more"]) $(id).disabled = !shows[k].steps;
  put(k, calm() ? 1 : 0);
  if (!calm() && paused !== k) run(true);
  document.body.dataset.rests = "";
  setTimeout(() => { if (k === now) prepare(k + 1)?.then(() => k === now && prepare(k - 1)); }, 250);
}
$("play").addEventListener("click", () => {
  if (running) { paused = now; return run(false); }
  paused = -1;
  if (parts[now] >= 1) put(now, 0);
  run(true);
});
/** Stops at a moment. */
function stand(part) {
  paused = now;
  run(false);
  put(now, Math.min(Math.max(part, 0), 1));
}
for (const [id, by] of [["less", -1], ["more", 1]]) $(id).addEventListener("click", () => {
  const show = shows[now];
  if (!show?.steps) return;
  const at = show.stepOf?.(parts[now]) ?? parts[now] * show.steps, step = Math.min(Math.max(by < 0 ? Math.ceil(at - 1e-6) - 1 : Math.floor(at + 1e-6) + 1, 0), show.steps);
  stand(show.partOf?.(step) ?? step / show.steps);
});
let pressed = false;
deck.addEventListener("pointerdown", () => { pressed = true; });
addEventListener("keydown", () => { pressed = false; }, true);
bar.addEventListener("input", () => {
  if (shows[now]) stand(bar.value / bar.max);
});
deck.addEventListener("change", async ({ target }) => {
  // The sliders speak for themselves, see bench.js.
  if (target.closest(".bench")) return;
  // After a finger or the mouse, the arrow keys go on turning the slides. Whoever came here with the Tab key goes on choosing with them.
  if (pressed && !target.matches("select")) target.blur();
  await prepare(now);
  shows[now].choose?.(target.value);
  benches[now]?.renew({ sliders: true });
  benches[now]?.settle();
  paint();
  put(now, calm() ? 1 : 0);
  if (!calm()) run(true);
});

// ---- Moving: a finger, a mouse, a wheel and the keys

let rest;
deck.addEventListener("scroll", () => {
  still = false;
  look();
  clearTimeout(rest);
  rest = setTimeout(arrive, 110);
}, { passive: true });

let pull = null;
deck.addEventListener("pointerdown", (event) => {
  if (event.pointerType !== "mouse" || event.button || event.target.closest("a, button, label, select, input, [data-live], .bench")) return;
  pull = { x: event.clientX, left: deck.scrollLeft, from: now, moved: 0 };
});
addEventListener("pointermove", (event) => {
  if (!pull) return;
  pull.moved = event.clientX - pull.x;
  if (Math.abs(pull.moved) < 5 && !deck.dataset.pulled) return;
  deck.dataset.pulled = "";
  deck.scrollLeft = pull.left - pull.moved;
});
addEventListener("pointerup", () => {
  if (!pull) return;
  const { moved, from } = pull;
  pull = null;
  if (!("pulled" in deck.dataset)) return;
  go(from - (Math.abs(moved) > 60 ? Math.sign(moved) : 0));
  setTimeout(() => { delete deck.dataset.pulled; }, calm() ? 0 : 600);
});

// A wheel turns one slide for every time it is moved, however far. What rolls on afterwards belongs to the same turn.
// Over a picture it brings that one nearer, and only a pad that is stroked sideways turns the slide.
let rolled = -Infinity, strength = 0, turned = -Infinity, zooms = false;
deck.addEventListener("wheel", (event) => {
  const { timeStamp: ms, deltaX, deltaY } = event, aside = Math.abs(deltaX) > Math.abs(deltaY), way = aside ? deltaX : deltaY, size = Math.abs(way);
  // One stroke does one thing, even if it gets crooked.
  if (ms - rolled > 180) zooms = !!event.target.closest("[data-live]") && (event.ctrlKey || !aside);
  if (zooms) { rolled = ms; event.preventDefault(); return views[now]?.wheel(event); }
  if (event.ctrlKey) return;
  event.preventDefault();
  const fresh = ms - rolled > 120 || size > 1.5 * strength + 4;
  [rolled, strength] = [ms, size];
  if (!fresh || ms - turned < 450 || size < 3) return;
  turned = ms;
  go(goal + Math.sign(way));
}, { passive: false });

$("back").onclick = () => { go(goal - 1); };
$("next").onclick = () => { go(goal + 1); };
const KEYS = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
document.addEventListener("keydown", (event) => {
  const { key, target } = event;
  if ((event.ctrlKey || event.metaKey) && key.toLowerCase() === "z" && !target.matches?.("[type=number]") && benches[now]) {
    event.preventDefault();
    return benches[now][event.shiftKey ? "forth" : "back"]();
  }
  if (event.altKey || event.ctrlKey || event.metaKey || target.matches?.("input, select")) return;
  const view = views[now], turns = event.shiftKey && { ArrowLeft: [-24, 0], ArrowRight: [24, 0], ArrowUp: [0, -24], ArrowDown: [0, 24] }[key];
  if (view && (turns || "+=-0".includes(key))) {
    event.preventDefault();
    return turns ? view.turn(...turns) : key === "0" ? view.home() : view.closer(key === "-" ? 1 / 1.25 : 1.25);
  }
  if (key === " " && !target.closest?.("a, button")) { event.preventDefault(); return $("play").click(); }
  const to = key === "Home" ? 0 : key === "End" ? last : KEYS[key] && goal + KEYS[key];
  if (to === undefined) return;
  event.preventDefault();
  go(to);
});
document.addEventListener("visibilitychange", () => { before = 0; });
new ResizeObserver(() => { if (now >= 0) go(now, false); }).observe(deck);
onTheme(() => { shows.forEach((show, k) => { show?.look?.(); show?.at(parts[k]); }); });

face();
look();
await arrive();
document.body.dataset.ready = "";
