// Points of one's own: drawn with a pointer, or out of a table.
import { element } from "../core/format.js";
import { TONES, prepare } from "../core/neurons.js";
import { grouped } from "../core/page.js";
import { onTheme } from "../core/theme.js";

const REACH = 1.8, MOST = 2000, APART = 0.09, SPREAD = 0.07, RUBBER = 0.16;
const inside = (v) => Number(Math.min(Math.max(v, -REACH), REACH).toFixed(2));
const spread = () => (Math.random() + Math.random() - 1) * SPREAD;

export class Board {
  /** brush: gives "0", "1" or "erase". done: gets the points when the pointer is lifted. */
  constructor(canvas, count, brush, done) {
    Object.assign(this, { canvas, count, brush, done, x: [], y: [] });
    canvas.addEventListener("pointerdown", (event) => {
      canvas.setPointerCapture(event.pointerId);
      this.last = null;
      this.#go(event);
    });
    canvas.addEventListener("pointermove", (event) => { if (canvas.hasPointerCapture(event.pointerId)) this.#go(event); });
    canvas.addEventListener("lostpointercapture", () => this.done({ x: this.x, y: this.y }));
    new ResizeObserver(() => this.#draw()).observe(canvas);
    onTheme(() => this.#draw());
  }

  show({ x, y }) {
    Object.assign(this, { x: [...x], y: [...y] });
    this.#draw();
  }

  empty() {
    this.show({ x: [], y: [] });
  }

  #go(event) {
    const box = this.canvas.getBoundingClientRect(), brush = this.brush();
    const place = [((event.clientX - box.left) / box.width) * 2 * REACH - REACH, REACH - ((event.clientY - box.top) / box.height) * 2 * REACH];
    if (brush === "erase") {
      const stays = this.x.map(([a, b]) => Math.hypot(a - place[0], b - place[1]) > RUBBER);
      this.x = this.x.filter((_, k) => stays[k]);
      this.y = this.y.filter((_, k) => stays[k]);
    } else if (this.x.length < MOST && (!this.last || Math.hypot(place[0] - this.last[0], place[1] - this.last[1]) > APART)) {
      // The first point lies exactly where it was put, and those of a line a little beside it.
      this.x.push(place.map((v) => inside(this.last ? v + spread() : v)));
      this.y.push(Number(brush));
      this.last = place;
    }
    this.#draw();
  }

  #draw() {
    const ones = this.y.filter(Boolean).length;
    this.count.textContent = `${grouped(this.y.length - ones)} blue, ${grouped(ones)} orange`;
    if (!this.canvas.clientWidth) return;
    const { pen, width, height } = prepare(this.canvas);
    this.x.forEach(([a, b], k) => {
      pen.fillStyle = `rgb(${TONES[this.y[k] ? 2 : 0]})`;
      pen.beginPath();
      pen.arc(((a + REACH) / (2 * REACH)) * width, ((REACH - b) / (2 * REACH)) * height, 2.6, 0, 7);
      pen.fill();
    });
  }
}

/** Which columns of the table are x₁, x₂ and the class. */
export function chooseColumns(host, { numbers, classes, chosen }, onset) {
  const pick = (name, label, names) => element("label", { class: "row", "data-name": name }, label, element("select", { "aria-label": label, onchange: (event) => onset({ ...chosen, [name]: event.target.value }) },
    ...names.map((column) => element("option", { value: column, selected: column === chosen[name] }, column))));
  const free = numbers.filter((name) => name !== chosen.label);
  host.hidden = false;
  host.replaceChildren(pick("x1", "x₁", free.filter((name) => name !== chosen.x2)), pick("x2", "x₂", free.filter((name) => name !== chosen.x1)), pick("label", "Class", classes));
}
