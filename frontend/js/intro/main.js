// The introduction: a row of slides, each with a picture that plays. The browser itself does the swiping, so a finger always has hold of it.
// Until somebody takes over, the slides turn by themselves when a picture has played. What the pictures show was calculated before, by the
// backend of the lab: backend/tests/unit/record_intro.py and record_slides.py.
import { drawing, element } from "../core/format.js";
import { calm } from "../core/page.js";
import { onTheme } from "../core/theme.js";

const $ = (id) => document.getElementById(id);
const deck = $("deck"), slides = [...deck.children], last = slides.length - 1;
const HOLD = 1700; // milliseconds a picture stands still at its end before the next slide comes

try { localStorage.setItem("intro", "seen"); } catch { /* Then it comes again next time. */ }

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const PLAY = "M8 5l11 7l-11 7z", PAUSE = "M8 5v14M16 5v14", LEFT = "M15 5l-7 7l7 7", RIGHT = "M9 5l7 7l-7 7";
$("back").append(icon(LEFT));
$("next").append(icon(RIGHT));

// ---- The pictures. Each is a module with { seconds, at(part from 0 to 1), told(): what stands below, choose(value), stop() }.

const shows = slides.map(() => null), asked = slides.map(() => null);
const data = {};
const host = (k) => ({
  frame: slides[k].querySelector(".picture"), chosen: () => slides[k].querySelector(":checked")?.value,
  data: (name) => (data[name] ??= fetch(`assets/intro/${name}.json`).then((answer) => answer.json())),
  redraw: () => shows[k]?.at(parts[k]),
  /** Marks another choice as the one that is shown, without choosing it. */
  mark: (value) => { const box = slides[k].querySelector(`input[value=${value}]`); if (!box.checked) box.checked = true; },
});
const parts = slides.map(() => 0);
function prepare(k) {
  if (!slides[k]) return null;
  return (asked[k] ??= import(`./shows/${slides[k].dataset.show}.js`).then(async ({ default: make }) => {
    shows[k] = await make(host(k));
    put(k, calm() ? 1 : 0);
    slides[k].dataset.drawn = "";
  }).catch((error) => { console.error(error); asked[k] = null; }));
}
function put(k, part) {
  parts[k] = part;
  shows[k].at(part);
  if (k !== now) return;
  $("told").textContent = shows[k].told?.() ?? "";
  marks[k].style.setProperty("--done", part);
}

// ---- Where one is

const marks = slides.map(({ dataset }, k) => element("button", { type: "button", "aria-label": `Slide ${k + 1}: ${dataset.name}`, onclick: () => { take(); go(k); } }, element("i"), element("span", {}, dataset.name)));
$("marks").append(...marks);
let now = -1, goal = 0, still = true, auto = !calm(), running = false;

function go(k, smooth = !calm()) {
  goal = Math.min(Math.max(k, 0), last);
  deck.scrollTo({ left: goal * deck.clientWidth, behavior: smooth ? "smooth" : "instant" });
}
function look() {
  const k = Math.min(Math.max(Math.round(deck.scrollLeft / Math.max(deck.clientWidth, 1)), 0), last);
  if (k === now) return;
  now = goal = k;
  document.body.dataset.part = k + 1;
  marks.forEach((one, n) => {
    one.style.setProperty("--done", n < k ? 1 : 0);
    if (n === k) one.setAttribute("aria-current", "true"); else one.removeAttribute("aria-current");
  });
  slides.forEach((one, n) => { one.inert = n !== k; });
  $("count").textContent = `${k + 1} / ${last + 1}`;
  $("back").disabled = !k;
  $("next").disabled = k === last;
  $("told").textContent = "";
}
/** Somebody has taken over: nothing turns by itself any more. */
const take = () => { auto = false; };

// ---- Playing

let before = 0, held = 0, paused = -1; // the slide somebody has stopped
function face() {
  $("play").replaceChildren(icon(running ? PAUSE : PLAY));
  $("play").setAttribute("aria-label", running ? "Pause" : "Play");
}
function run(on) {
  if (running === on) return;
  running = on;
  face();
  if (on) { before = 0; held = 0; requestAnimationFrame(tick); }
}
function tick(ms) {
  if (!running) return;
  const show = shows[now], gone = before ? Math.min(ms - before, 50) : 0;
  before = ms;
  requestAnimationFrame(tick);
  // While a finger moves the slides, the phone has nothing else to draw.
  if (!still || !show) return;
  if (parts[now] < 1) return put(now, Math.min(parts[now] + gone / (1000 * show.seconds), 1));
  held += gone;
  if (!auto || now === last) return run(false);
  if (held > HOLD) { held = 0; go(now + 1); }
}
/** A slide stands still: its picture begins, and those beside it are made ready. */
async function arrive() {
  still = true;
  const k = now;
  await prepare(k);
  if (k !== now || !still) return;
  put(k, calm() ? 1 : 0);
  held = 0;
  if (!calm() && paused !== k) run(true);
  setTimeout(() => { if (k === now) prepare(k + 1)?.then(() => k === now && prepare(k - 1)); }, 250);
}
$("play").addEventListener("click", () => {
  if (running) { take(); paused = now; return run(false); }
  paused = -1;
  if (parts[now] >= 1) put(now, 0);
  run(true);
});
let pressed = false;
deck.addEventListener("pointerdown", () => { pressed = true; });
addEventListener("keydown", () => { pressed = false; }, true);
deck.addEventListener("change", async ({ target }) => {
  take();
  // After a finger or the mouse, the arrow keys go on turning the slides. Whoever came here with the Tab key goes on choosing with them.
  if (pressed) target.blur();
  await prepare(now);
  shows[now].choose?.(target.value);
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
deck.addEventListener("touchstart", take, { passive: true });

let pull = null;
deck.addEventListener("pointerdown", (event) => {
  if (event.pointerType !== "mouse" || event.button || event.target.closest("a, button, label, input")) return;
  pull = { x: event.clientX, left: deck.scrollLeft, from: now, moved: 0 };
});
addEventListener("pointermove", (event) => {
  if (!pull) return;
  pull.moved = event.clientX - pull.x;
  if (Math.abs(pull.moved) < 5 && !deck.dataset.pulled) return;
  take();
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
let rolled = -Infinity, strength = 0, turned = -Infinity;
deck.addEventListener("wheel", (event) => {
  if (event.ctrlKey) return;
  event.preventDefault();
  const { timeStamp: ms, deltaX, deltaY } = event, way = Math.abs(deltaX) > Math.abs(deltaY) ? deltaX : deltaY, size = Math.abs(way);
  const fresh = ms - rolled > 120 || size > 1.5 * strength + 4;
  [rolled, strength] = [ms, size];
  if (!fresh || ms - turned < 450 || size < 3) return;
  turned = ms;
  take();
  go(goal + Math.sign(way));
}, { passive: false });

$("back").onclick = () => { take(); go(goal - 1); };
$("next").onclick = () => { take(); go(goal + 1); };
const KEYS = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
document.addEventListener("keydown", (event) => {
  const { key, target } = event;
  if (event.altKey || event.ctrlKey || event.metaKey || target.matches?.("input")) return;
  if (key === " " && !target.closest?.("a, button")) { event.preventDefault(); return $("play").click(); }
  const to = key === "Home" ? 0 : key === "End" ? last : KEYS[key] && goal + KEYS[key];
  if (to === undefined) return;
  event.preventDefault();
  take();
  go(to);
});
document.addEventListener("visibilitychange", () => { before = 0; });
new ResizeObserver(() => { if (now >= 0) go(now, false); }).observe(deck);
onTheme(() => { shows.forEach((show, k) => { show?.look?.(); show?.at(parts[k]); }); });

face();
look();
await arrive();
document.body.dataset.ready = "";
