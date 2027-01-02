// What every page needs: its messages, its tabs, its keys, its playback and the numbers beside the picture.
import { drawing, element } from "./format.js";

export const $ = (id) => document.getElementById(id);
export const pause = (ms) => new Promise((done) => setTimeout(done, ms));
const still = matchMedia("(prefers-reduced-motion: reduce)");
/** Whether somebody wants no movement. */
export const calm = () => still.matches;
export const grouped = (count) => count.toLocaleString("en");

/** Numbers that came as text: base64 of single bytes, or of 4-byte numbers. */
export const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
export const floats = (text) => new Float32Array(bytes(text).buffer);
/** The way back, for 4-byte numbers. */
export function packed(numbers) {
  const all = new Uint8Array(numbers.buffer, numbers.byteOffset, numbers.byteLength), parts = [];
  for (let at = 0; at < all.length; at += 0x8000) parts.push(String.fromCharCode(...all.subarray(at, at + 0x8000)));
  return btoa(parts.join(""));
}

let quiet;
/** Shows a message. A bad one stays until the next, unless `ms` says how long. */
export function say(text, bad = !!text, ms = bad ? 0 : 4000) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  clearTimeout(quiet);
  if (text && ms) quiet = setTimeout(() => say(""), ms);
}

/** The large numbers: [value, what it is], and the list below them: [name, value]. */
export const box = (value, text) => element("div", {}, element("strong", {}, value), element("span", {}, text));
export const showScores = (pairs) => $("scores").replaceChildren(...pairs.map(([value, text]) => box(value, text)));
export const showAbout = (rows) => $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));

const tabs = (list) => [...list.querySelectorAll("[role=tab]")];

/** Opens the panel of one tab and closes the others of its list. */
export function openTab(tab) {
  for (const other of tabs(tab.closest("[role=tablist]"))) {
    other.setAttribute("aria-selected", other === tab);
    other.tabIndex = other === tab ? 0 : -1;
    $(other.getAttribute("aria-controls")).hidden = other !== tab;
  }
}

/** Makes the tabs work, with the arrow keys as well. `onopen` is called when somebody has opened one. */
export function connectTabs(onopen) {
  const open = (tab) => { openTab(tab); onopen(); };
  for (const tab of tabs(document)) {
    tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
    tab.addEventListener("click", () => open(tab));
    tab.addEventListener("keydown", (event) => {
      const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!by) return;
      event.stopPropagation();
      const shown = tabs(tab.closest("[role=tablist]")).filter((other) => !other.hidden), next = shown[(shown.indexOf(tab) + by + shown.length) % shown.length];
      open(next);
      next.focus();
    });
  }
}

/** Goes to a place of the bar, as if somebody had drawn its handle there. */
export function goTo(place) {
  const bar = $("time");
  bar.step = 1;
  bar.value = place;
  bar.dispatchEvent(new Event("input"));
}

/** So many steps are one stride, which the arrow keys take together with Shift. */
const STRIDE = 10;
let stride = null;

/** The buttons for one step back and one step on, at both sides of the one that plays. `go` gets by how many steps. */
export function connectSteps(go, what = "step") {
  stride = go;
  const button = (id, by, words, key, d) => element("button", { type: "button", id, title: `${words} (${key})`, "aria-label": words, onclick: () => go(by) }, drawing("svg", { viewBox: "0 0 24 24" }, drawing("path", { d })));
  $("play").before(button("back", -1, `One ${what} back`, "←", "m15 5-9 7 9 7"));
  $("play").after(button("step", 1, `One ${what}`, "→", "m9 5 9 7-9 7"));
}

/**
 * actions: what a key does, by its name
 * ready: whether there is something to act on
 * fly: gets every letter with whether it goes down, and tells whether the camera has taken it
 */
export function connectKeys(actions, ready, fly = () => false) {
  const far = { ArrowRight: () => stride(STRIDE), ArrowLeft: () => stride(-STRIDE) }, ends = { Home: () => goTo($("time").min), End: () => goTo($("time").max) };
  document.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const on = event.target.closest("input, textarea, select, button, summary"), { key, shiftKey } = event;
    // On a key of the player only the space bar means that key, and the bar itself has its own arrows, but no strides.
    if (on && !(on.closest("#player") && (on.matches("button") ? key !== " " && key !== "Enter" : on.id === "time" && (shiftKey && key in far || key === " ")))) return;
    if (!on && fly(key.toLowerCase(), true)) return;
    const action = (shiftKey && stride && far[key]) || actions[key] || (stride && !event.target.closest("[role=tab]") && ends[key]);
    if (!action || !ready()) return;
    event.preventDefault();
    action();
  });
  document.addEventListener("keyup", (event) => fly(event.key.toLowerCase(), false));
}

/** The button shows what a click on it does. */
export function showPlaying(on) {
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("play-icon").setAttribute("d", on ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
}

/**
 * A clock for the playback. `tick` gets the milliseconds since the last picture, and the clock goes on
 * for as long as it says true. The function that comes back starts it with true and stops it with false.
 */
export function clock(tick) {
  let frame;
  return (on) => {
    cancelAnimationFrame(frame);
    showPlaying(on);
    if (!on) return;
    let before = performance.now();
    const next = (now) => {
      const passed = Math.max(now - before, 0);
      before = now;
      if (tick(passed)) frame = requestAnimationFrame(next);
    };
    frame = requestAnimationFrame(next);
  };
}
