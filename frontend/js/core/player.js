// A run that is a row of frames: asking for it, going through it, and taking a video of it.
import { ApiError } from "./api.js";
import { element } from "./format.js";
import { $, clock, connectKeys, say } from "./page.js";
import { fill } from "./slider.js";
import { connectTime } from "./travel.js";

/**
 * Asks for a run with the newest settings, one request at a time. What arrives while the settings have
 * changed again is thrown away, and the newest ones are asked for.
 *
 * ask: gets the run
 * then: what happens with it if the caller does not say anything else
 * after: happens at the end, also when nothing has come
 * The function that comes back starts it.
 */
export function newest({ state, ask, then: usual, after }) {
  let working = false, again = false, next;
  return async function start(then = usual) {
    again = true;
    next = then;
    if (working) return;
    working = true;
    document.body.setAttribute("aria-busy", "true");
    try {
      while (again) {
        again = false;
        const take = await ask(structuredClone(state.plan));
        if (!again) take();
      }
      say("");
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      say(error.message);
    } finally {
      working = false;
      document.body.removeAttribute("aria-busy");
    }
    if (again) return start(next);
    for (const part of document.querySelectorAll("#head, #stage, #facts, #record")) part.inert = false;
    if (state.run) next();
    after();
  };
}

/**
 * Plays the frames of `state.run`. `last` tells the number of the newest one, and `pace` how many
 * milliseconds each is shown. The function that comes back starts it with true and stops it with false.
 */
export function player({ state, setFrame, last, pace }) {
  const moving = clock((passed) => {
    setFrame(state.frame + passed / pace());
    if (state.frame >= last()) play(false);
    return state.playing;
  });
  function play(on) {
    state.playing = on;
    if (!on || !state.run) {
      moving(false);
      return setFrame(Math.floor(state.frame));
    }
    if (state.frame >= last()) setFrame(0);
    moving(true);
  }
  return Object.assign(play, { rate: () => (state.run ? 1000 / pace() : 0) });
}

/** Puts the bar at a frame and says which step that is. While it plays, the bar moves without jumps. */
export function showTime(state, k, step, steps) {
  $("time").step = state.playing ? "any" : 1;
  $("time").value = state.playing ? state.frame : k;
  $("time").setAttribute("aria-valuetext", `Step ${step}`);
  fill($("time"));
  $("now").textContent = `Step ${step} of ${steps}`;
}

/** The buttons, the bar and the keys that go through the frames. `fly` is for a camera, see `connectKeys`. */
export function connectPlayer({ state, play, setFrame, fly }) {
  const goTo = (frame) => { play(false); setFrame(frame); }, turn = () => play(!state.playing);
  $("play").addEventListener("click", turn);
  $("reset").addEventListener("click", () => goTo(0));
  connectTime((by) => goTo(state.frame + by), { rate: play.rate });
  $("time").addEventListener("input", (event) => goTo(Math.round(event.target.valueAsNumber)));
  connectKeys({ " ": turn, ArrowRight: () => goTo(state.frame + 1), ArrowLeft: () => goTo(state.frame - 1), r: () => goTo(0) }, () => state.run, fly);
}

/** A flat picture as something `filmButton` can take a video of. */
export function flatScene(canvas) {
  const labels = element("div", { hidden: true });
  $("stage").append(labels);
  return { canvas, labels, draw() { this.ondrawn?.(); } };
}
