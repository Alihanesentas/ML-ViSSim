// The field in which somebody draws a shape of their own, for the pages that learn a shape.
import { $ } from "./page.js";
import { Sketch } from "./sketch.js";

/**
 * drop: ends what is being learned
 * changed: begins to learn with the settings as they are now
 * begins: what every stroke begins anew, for the hint
 */
export function connectPad({ state, drop, play, showControls, changed, begins }) {
  const sketch = new Sketch($("pad"), {
    onbegin: () => {
      drop();
      play(false);
      if (state.plan.shape !== "drawing") {
        state.plan.shape = "drawing";
        state.drawing.length = 0;
        showControls();
      }
      sketch.strokes = state.drawing;
    },
    onstroke: () => changed({ wait: 900 }),
  });

  function empty() {
    drop();
    play(false);
    document.body.removeAttribute("aria-busy");
    state.drawing.length = 0;
    sketch.strokes = state.drawing;
    sketch.setPlaces([]);
  }

  /** After another shape was chosen. An empty drawing has nothing to learn from yet. */
  function choose() {
    showControls();
    if (state.plan.shape === "drawing" && !state.drawing.length) return empty();
    changed({ wait: 0 });
  }

  function showHint() {
    const own = state.plan.shape === "drawing";
    $("clear").hidden = !own;
    $("pad-hint").textContent = own ? `Every stroke adds to the shape and begins a new ${begins}.` : "Draw here to use a shape of your own.";
  }

  $("clear").addEventListener("click", empty);
  return { sketch, choose, showHint };
}
