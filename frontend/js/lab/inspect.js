// The calculation at a place that somebody chooses in the picture of a lab. The backend makes it for the frame that is
// shown, from the numbers of that very step: Frame.ask in backend/labs/lab.py. When the step changes, the place is asked again.
import { ApiError, post } from "../core/api.js";
import { element } from "../core/format.js";
import { $, say } from "../core/page.js";
import { tell } from "../core/told.js";
import { withLinks } from "./links.js";

/** How far an arrow key moves the cross, as a part of the width, and with Shift. */
const STEP = 80, FINE = 400;

/**
 * state: of the page, with `run`, `frame` and `cross`
 * plane: says which place of the picture lies under a pixel
 * body(): what a request needs to name the run that is shown
 * redraw(): draws the same frame again
 * hint(): what can be asked in this method, in words, or nothing
 * alone: whether a click into the picture has no other meaning, so that it always asks
 */
export function inspector({ name, state, plane, body, redraw, hint, alone }) {
  const canvas = $("plane"), now = { on: false, at: null, answer: null, run: null, k: -1, asking: false };
  const key = element("button", { type: "button", id: "inspect", "aria-pressed": "false", title: "Shows how the value at a place of the picture is calculated (I)", onclick: () => turn(!now.on) }, "Inspect");
  const text = element("span", {}), chip = element("p", { id: "asked", hidden: true, role: "status" }, text, element("button", { type: "button", "aria-label": "Back to the equations of the step", title: "Back to the equations of the step", onclick: () => forget() }, "×"));
  $("film").before(key);
  $("stage").append(chip);

  const asks = (k = Math.floor(state.frame)) => !!state.run?.frames[k]?.asks;
  const sides = () => { const [left, bottom, right, top] = state.run.frames[Math.floor(state.frame)].box; return [[left, right], [bottom, top]]; };

  function showHint() {
    const able = !!state.run?.frames.some((frame) => frame.asks);
    key.hidden = !able;
    if (!able && now.on) turn(false);
    chip.hidden = !(now.at || now.on);
    chip.classList.toggle("open", !!now.at);
    text.textContent = now.at ? now.answer?.what ?? "…" : `Click to inspect ${hint()}`;
  }

  function turn(on) {
    now.on = on;
    key.setAttribute("aria-pressed", String(on));
    canvas.classList.toggle("inspecting", on);
    if (on) canvas.focus({ preventScroll: true });
    showHint();
  }

  /** Nothing is asked any more: the equations are those of the step again. */
  function forget() {
    Object.assign(now, { at: null, answer: null, run: null, k: -1 });
    state.cross = null;
    turn(false);
    redraw();
  }

  /** The equations stand beside the picture. They are opened by whoever asks for them. */
  async function unfold() {
    if (self !== top) return;
    await import("../core/math-beside.js");
    const fold = $("math-beside");
    if (fold) fold.open = true;
  }

  async function ask() {
    if (now.asking) return;
    now.asking = true;
    try {
      // While it plays, only the newest step is asked for.
      for (let { run } = state, k = Math.floor(state.frame); now.at && asks(k) && (now.run !== run || now.k !== k || now.asked !== now.at); run = state.run, k = Math.floor(state.frame)) {
        const { at } = now, answer = await post(`ask_lab/${name}`, { ...body(), at, frame: k });
        if (run !== state.run || now.at !== at) continue;
        Object.assign(now, { answer, run, k, asked: at });
        if (k === Math.floor(state.frame)) redraw();
      }
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      say(error.message);
      now.at = null;
    } finally {
      now.asking = false;
      showHint();
    }
  }

  function choose(place) {
    now.at = place.map((v, i) => Number(Math.min(Math.max(v, sides()[i][0]), sides()[i][1]).toPrecision(8)));
    state.cross = null;
    showHint();
    ask().then(unfold);
  }

  const here = (event) => { const box = canvas.getBoundingClientRect(); return plane.place(event.clientX - box.left, event.clientY - box.top); };
  const mine = () => state.run && asks() && (now.on || alone);
  const stop = (event) => { event.preventDefault(); event.stopImmediatePropagation(); };
  // These come before those of the page, which add points or draw a curve.
  canvas.addEventListener("click", (event) => { if (mine()) { stop(event); choose(here(event)); } }, true);
  for (const kind of ["pointerdown", "pointermove", "pointerup"]) canvas.addEventListener(kind, (event) => { if (now.on) event.stopImmediatePropagation(); }, true);
  canvas.addEventListener("keydown", (event) => {
    if (!mine()) return;
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (step) {
      const from = state.cross ?? now.answer?.at ?? sides().map(([low, high]) => (low + high) / 2);
      state.cross = from.map((v, i) => { const [low, high] = sides()[i]; return Math.min(Math.max(v + (step[i] * (high - low)) / (event.shiftKey ? FINE : STEP), low), high); });
      redraw();
    } else if (event.key === "Enter" && state.cross) choose(state.cross);
    else if (event.key === "Escape" && (now.at || now.on)) forget();
    else return;
    stop(event);
  }, true);
  addEventListener("keydown", (event) => {
    if (event.key.toLowerCase() !== "i" || event.ctrlKey || event.metaKey || event.altKey || key.hidden || event.target.closest?.("input:not([type=range]), select, textarea")) return;
    event.preventDefault();
    turn(!now.on);
  });

  const fits = (run, k) => now.at && now.answer && now.run === run && now.k === k;
  return {
    /** The run with what decides at the chosen place drawn over its frame. */
    over(run, k) {
      if (!fits(run, k) || !now.answer.layers.length) return run;
      const { layers } = now.answer, frames = run.frames.slice();
      frames[k] = { ...frames[k], layers: [...frames[k].layers, ...layers.map((_, i) => run.layers.length + i)] };
      return { ...run, layers: [...run.layers, ...layers], frames };
    },
    /** The equations of the frame: those of the chosen place, or those of the step. */
    tell(run, k) {
      const frame = run.frames[k];
      if (!now.at || !asks(k)) tell(withLinks(run, k), frame.step);
      else if (fits(run, k)) tell(now.answer.math, frame.step);
      if (now.at) ask();
      showHint();
    },
    /** Another method or other data: what was chosen there means nothing here. */
    forget() { if (now.at || now.on) { Object.assign(now, { at: null, answer: null, run: null, k: -1 }); turn(false); } },
  };
}
