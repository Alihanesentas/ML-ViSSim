// The introduction: what the lab does, in one example. Every part is a page with its screens and its words, and both move together.
// What the screens show was calculated by the backend of the lab: backend/tests/unit/record_intro.py.
import { drawing, element } from "../core/format.js";
import { calm } from "../core/page.js";
import "../core/theme.js";
import { screensOf } from "./screens.js";

const $ = (id) => document.getElementById(id);
const track = $("pages"), sections = [...track.children], last = sections.length - 1;

try { localStorage.setItem("intro", "seen"); } catch { /* Then it comes again next time. */ }

// ---- From page to page

const names = sections.map(({ dataset }, k) => element("button", { type: "button", onclick: () => go(k) }, dataset.name));
$("names").append(...names);
let now = -1, goal = 0;
function go(k) {
  goal = Math.min(Math.max(k, 0), last);
  track.scrollTo({ top: sections[goal].offsetTop, behavior: calm() ? "auto" : "smooth" });
}
$("back").onclick = () => go(now - 1);
$("next").onclick = () => go(now + 1);
function look() {
  const middle = track.scrollTop + track.clientHeight / 2, k = Math.max(sections.findLastIndex((one) => one.offsetTop <= middle), 0);
  if (k === now) return;
  now = goal = k;
  document.body.dataset.part = k + 1;
  names.forEach((one, n) => (n === k ? one.setAttribute("aria-current", "true") : one.removeAttribute("aria-current")));
  $("count").textContent = `${k + 1} of ${last + 1}`;
  $("back").disabled = !k;
  $("next").disabled = k === last;
  stop();
}
let rest;
track.addEventListener("scroll", () => {
  look();
  clearTimeout(rest);
  rest = setTimeout(arrive, 140);
}, { passive: true });

// A wheel turns one page for every time it is moved, however far. What rolls on afterwards belongs to the same turn.
let rolled = -Infinity, strength = 0, turned = -Infinity;
track.addEventListener("wheel", (event) => {
  if (event.ctrlKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
  event.preventDefault();
  const { timeStamp: ms, deltaY } = event, size = Math.abs(deltaY), fresh = ms - rolled > 120 || size > 1.5 * strength + 4;
  [rolled, strength] = [ms, size];
  if (!fresh || ms - turned < 500 || size < 3) return;
  turned = ms;
  go(now + Math.sign(deltaY));
}, { passive: false });

const KEYS = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target.matches?.("input")) return;
  const to = event.key === "Home" ? 0 : event.key === "End" ? last : KEYS[event.key] && goal + KEYS[event.key];
  if (to === undefined) return;
  event.preventDefault();
  go(to);
});

// ---- Playing. A run plays once when its page stands still, and has a bar to go through it by hand.

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const PLAY = "M7 4l13 8l-13 8z", PAUSE = "M7 4v16M17 4v16";
let playing = null, runs = [];

/** run: { last, pace: milliseconds for a step, show(time) }. The time may lie between two steps. */
function playerOf(section, run) {
  const bar = element("input", { type: "range", min: 0, max: run.last, step: 1, value: 0, "aria-label": "Step" });
  const button = element("button", { type: "button", class: "play" }), said = element("output");
  const player = { ...run, time: 0, played: false, face: (on) => { button.replaceChildren(icon(on ? PAUSE : PLAY)); button.setAttribute("aria-label", on ? "Pause" : "Play"); } };
  player.at = (time) => {
    player.time = time;
    const step = Math.floor(time);
    run.show(time);
    bar.value = step;
    bar.style.setProperty("--fill", `${(100 * step) / run.last}%`);
    said.textContent = `Step ${step} of ${run.last}`;
  };
  bar.addEventListener("input", () => { stop(); player.played = true; player.at(+bar.value); });
  button.addEventListener("click", () => (playing === player ? stop() : play(player)));
  section.querySelector(".desk").append(element("div", { class: "player" }, button, bar, said));
  player.face(false);
  return player;
}
function stop() {
  if (!playing) return;
  cancelAnimationFrame(playing.frame);
  playing.face(false);
  playing = null;
}
function play(player, from = player.time >= player.last ? 0 : player.time) {
  stop();
  player.played = true;
  if (calm()) return player.at(player.last);
  playing = player;
  player.face(true);
  let begun;
  const tick = (ms) => {
    if (playing !== player) return;
    const time = Math.min(from + (ms - (begun ??= ms)) / player.pace, player.last);
    player.at(time);
    if (time < player.last) player.frame = requestAnimationFrame(tick);
    else stop();
  };
  player.frame = requestAnimationFrame(tick);
}
function arrive() {
  const player = runs[now];
  if (player && !player.played && !playing) play(player);
}

look();
const data = await (await fetch("assets/intro/sine.json")).json();
runs = screensOf(data, { again: (k) => play(runs[k], 0) }).map((run, k) => run && playerOf(sections[k], run));
runs.forEach((player) => player?.at(0));
document.body.dataset.ready = "";
arrive();
