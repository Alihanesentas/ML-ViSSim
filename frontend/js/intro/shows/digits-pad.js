// The corner in which somebody writes a digit: a sheet for the strokes, and the row of 64 pixels that comes out of them. Each pixel can be changed.
import { element } from "../../core/format.js";
import { ink } from "../picture.js";
import { FULL, SIDE } from "../live/digits.js";

const SHARP = 2, STEP = 0.012; // how far the pen has to move for another point, as a part of the sheet
const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

/** A square canvas that can be written on. move(x, y, first) gets every place of the pen, from 0 to 1. */
function square(given, { move, end }) {
  const canvas = element("canvas", given);
  let held = null;
  const places = (event) => {
    const box = canvas.getBoundingClientRect(), all = event.getCoalescedEvents?.() ?? [];
    return (all.length ? all : [event]).map(({ clientX, clientY }) => [clamp((clientX - box.left) / box.width, 0, 1), clamp((clientY - box.top) / box.height, 0, 1)]);
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (held !== null || event.button) return;
    event.stopPropagation();
    event.preventDefault();
    if (canvas.tabIndex >= 0) canvas.focus({ preventScroll: true });
    held = event.pointerId;
    canvas.setPointerCapture(held);
    move(places(event).slice(-1), true);
  });
  canvas.addEventListener("pointermove", (event) => { if (event.pointerId === held) move(places(event), false); });
  for (const kind of ["pointerup", "pointercancel"]) canvas.addEventListener(kind, (event) => { if (event.pointerId === held) { held = null; end(); } });
  // The browser would otherwise take the finger for turning the slides.
  for (const kind of ["touchstart", "touchmove"]) canvas.addEventListener(kind, (event) => { if (event.cancelable) event.preventDefault(); event.stopPropagation(); }, { passive: false });
  return canvas;
}

export class Pad {
  /**
   * onstrokes(strokes, done): somebody writes. onpixel(number, value or null to choose it only, done): a pixel is set. onclear(): the key
   * read(): { strokes, row, pixel, lit, terms, says }: what has to be seen. terms: what every pixel adds, and lit: the one that is pointed at
   */
  constructor(frame, { onstrokes, onpixel, onclear, read }) {
    Object.assign(this, { read });
    let strokes = [], paint = 0;
    this.sheet = square({ "aria-label": "Write a digit here with the mouse or a finger", role: "img", class: "sheet" }, {
      move: (places, first) => {
        if (first) strokes = [...read().strokes, [places[0]]];
        const now = strokes.at(-1);
        for (const one of places) if (Math.hypot(one[0] - now.at(-1)[0], one[1] - now.at(-1)[1]) > STEP) now.push(one.map((v) => Number(v.toFixed(3))));
        onstrokes(strokes, false);
      },
      end: () => onstrokes(strokes, true),
    });
    const at = ([x, y]) => Math.min(Math.floor(y * SIDE), SIDE - 1) * SIDE + Math.min(Math.floor(x * SIDE), SIDE - 1);
    this.pixels = square({ class: "row", role: "application", tabindex: 0 }, {
      move: (places, first) => {
        if (first) paint = (read().row?.[at(places[0])] ?? 0) >= FULL / 2 ? 0 : FULL;
        for (const one of places) onpixel(at(one), paint, false);
      },
      end: () => onpixel(read().pixel, null, true),
    });
    this.pixels.addEventListener("keydown", (event) => {
      const { pixel, row } = read(), value = row?.[pixel] ?? 0, to = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -SIDE, ArrowDown: SIDE }[event.key], set = { "+": value + 2, "=": value + 2, "-": value - 2, " ": value >= FULL / 2 ? 0 : FULL }[event.key];
      if (event.altKey || event.ctrlKey || event.metaKey || (to === undefined && set === undefined)) return;
      event.preventDefault();
      event.stopPropagation();
      if (to !== undefined) onpixel(clamp(pixel + to, 0, SIDE * SIDE - 1), null, true); else onpixel(pixel, clamp(set, 0, FULL), true);
    });
    this.clear = element("button", { type: "button", onclick: onclear, disabled: true }, "Clear");
    this.said = element("span", {}, "");
    this.root = element("div", { class: "pad", role: "group", "aria-label": "A digit of your own", "data-live": "" },
      element("figure", {}, this.sheet, element("figcaption", {}, element("span", {}, "Draw a digit"), this.clear)),
      element("figure", {}, this.pixels, element("figcaption", {}, this.said)));
    frame.after(this.root);
  }

  /** What the picture has to leave free: at its right on a computer, below it on a phone. */
  room(frame) {
    const box = frame.getBoundingClientRect(), own = this.root.getBoundingClientRect(), below = own.width > own.height;
    return { right: below ? 0 : box.right - own.left, below: below ? box.bottom - own.top : 0 };
  }

  draw() {
    const { strokes, row, pixel, lit, terms, says } = this.read();
    this.#paper(this.sheet, (pen, wide) => {
      if (!strokes.length) {
        pen.fillStyle = ink("--soft"); pen.font = `italic ${wide * 0.13}px ${getComputedStyle(this.root).getPropertyValue("--large")}`; pen.textAlign = "center"; pen.textBaseline = "middle";
        pen.fillText("draw here", wide / 2, wide / 2);
      }
      pen.strokeStyle = ink("--ink"); pen.lineWidth = wide * 0.085; pen.lineCap = pen.lineJoin = "round";
      for (const one of strokes) { pen.beginPath(); one.forEach(([x, y], k) => pen[k ? "lineTo" : "moveTo"](x * wide, y * wide)); if (one.length === 1) pen.lineTo(one[0][0] * wide + 0.1, one[0][1] * wide); pen.stroke(); }
    });
    this.#paper(this.pixels, (pen, wide) => {
      const cell = wide / SIDE;
      for (let j = 0; row && j < SIDE * SIDE; j++) if (row[j]) { pen.fillStyle = ink("--ink", (row[j] / FULL) * (terms ? 0.3 : 1)); pen.fillRect((j % SIDE) * cell, Math.floor(j / SIDE) * cell, cell + 0.3, cell + 0.3); }
      // What every pixel adds, as large as its square: full ones add, and empty ones take away.
      const most = terms ? Math.max(...terms.map(Math.abs)) || 1 : 1;
      for (let j = 0; terms && j < SIDE * SIDE; j++) {
        const size = cell * 0.9 * Math.sqrt(Math.abs(terms[j]) / most), x = ((j % SIDE) + 0.5) * cell - size / 2, y = (Math.floor(j / SIDE) + 0.5) * cell - size / 2;
        if (size < 0.8) continue;
        pen.fillStyle = ink("--run-1"); pen.strokeStyle = ink("--run-2"); pen.lineWidth = 1.4;
        if (terms[j] > 0) pen.fillRect(x, y, size, size); else pen.strokeRect(x + 0.7, y + 0.7, Math.max(size - 1.4, 0.5), Math.max(size - 1.4, 0.5));
      }
      for (const [j, name, thick] of [[row ? pixel : -1, "--run-3", 1.5], [lit ?? -1, "--run-1", 3]]) if (j >= 0) { pen.strokeStyle = ink(name); pen.lineWidth = thick; pen.strokeRect((j % SIDE) * cell + 1, Math.floor(j / SIDE) * cell + 1, cell - 2, cell - 2); }
    });
    if (this.said.textContent !== says) this.said.textContent = says;
    this.pixels.setAttribute("aria-label", `64 pixels. The arrow keys choose one, + and − change it. Row ${Math.floor(pixel / SIDE) + 1}, column ${(pixel % SIDE) + 1}: ${row?.[pixel] ?? 0} of ${FULL}`);
    this.clear.disabled = !row && !strokes.length;
  }
  /** A square with the thin lines between the 64 pixels. */
  #paper(canvas, draw) {
    const wide = canvas.clientWidth, pen = canvas.getContext("2d");
    if (!wide) return;
    if (canvas.width !== wide * SHARP) canvas.width = canvas.height = wide * SHARP;
    pen.setTransform(SHARP, 0, 0, SHARP, 0, 0);
    pen.clearRect(0, 0, wide, wide);
    draw(pen, wide);
    pen.strokeStyle = ink("--soft", 0.2); pen.lineWidth = 1;
    pen.beginPath();
    for (let k = 1; k < SIDE; k++) { const v = Math.round((k * wide) / SIDE) + 0.5; pen.moveTo(v, 0); pen.lineTo(v, wide); pen.moveTo(0, v); pen.lineTo(wide, v); }
    pen.stroke();
  }
}
