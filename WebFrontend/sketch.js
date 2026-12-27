// A field that shows the real points, and takes strokes for a shape of one's own.

const REACH = [2.6, 1.95];
const NEAR = 0.04; // two points of a stroke lie at least this far apart

/** A flat picture of points. `places` holds two numbers per point. */
export function drawPoints(canvas, places, colour, [wide, high] = REACH, size = 1.1) {
  const { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
  if (!width || !height) return;
  Object.assign(canvas, { width: Math.round(width * sharp), height: Math.round(height * sharp) });
  const pen = canvas.getContext("2d"), scale = Math.min(width / wide, height / high) / 2;
  pen.setTransform(sharp * scale, 0, 0, -sharp * scale, (sharp * width) / 2, (sharp * height) / 2);
  for (let i = 0; i < places.length / 2; i++) {
    pen.fillStyle = typeof colour === "string" ? colour : `rgb(${[0, 1, 2].map((c) => 255 * colour[3 * i + c])})`;
    pen.beginPath();
    pen.arc(places[2 * i], places[2 * i + 1], size / scale, 0, 7);
    pen.fill();
  }
  return pen;
}

export class Sketch {
  /** `onstroke` is called after every stroke, `onbegin` before the first one. */
  constructor(canvas, { onbegin, onstroke }) {
    Object.assign(this, { canvas, strokes: [], places: [] });
    let stroke = null;
    const at = (event) => {
      const box = canvas.getBoundingClientRect(), place = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
      return place.map((part, k) => Number((REACH[k] * Math.min(Math.max(2 * part - 1, -1), 1) * (k ? -1 : 1)).toFixed(2)));
    };
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button) return;
      event.preventDefault();
      canvas.setPointerCapture(event.pointerId);
      onbegin();
      this.places = [];
      stroke = [at(event)];
      this.strokes.push(stroke);
      this.draw();
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!stroke) return;
      for (const part of event.getCoalescedEvents?.() ?? [event]) {
        const place = at(part), last = stroke.at(-1);
        if (Math.hypot(place[0] - last[0], place[1] - last[1]) >= NEAR) stroke.push(place);
      }
      this.draw();
    });
    const end = () => {
      if (!stroke) return;
      stroke = null;
      onstroke();
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  /** Show the points the network learns from. */
  setPlaces(places) {
    this.places = places;
    this.draw();
  }

  draw() {
    const ink = getComputedStyle(this.canvas).color, pen = drawPoints(this.canvas, this.places, ink);
    if (!pen || this.places.length) return;
    pen.strokeStyle = pen.fillStyle = ink;
    pen.lineWidth = 0.06;
    pen.lineCap = pen.lineJoin = "round";
    for (const stroke of this.strokes) {
      pen.beginPath();
      stroke.forEach(([x, y]) => pen.lineTo(x, y));
      if (stroke.length === 1) pen.lineTo(stroke[0][0], stroke[0][1] + 0.001);
      pen.stroke();
    }
  }
}

/** Strokes as a short text for the address: three digits per number, strokes parted by "-". */
export const strokesToText = (strokes) => strokes.map((stroke) => stroke.flat().map((v) => String(Math.round((v + REACH[0]) * 100)).padStart(3, "0")).join("")).join("-");

export function strokesFromText(text) {
  if (!/^(\d{6})+(-(\d{6})+)*$/.test(text)) return [];
  return text.split("-").map((stroke) => stroke.match(/\d{6}/g).map((pair) => [0, 3].map((k) => Number((pair.slice(k, k + 3) / 100 - REACH[0]).toFixed(2)))));
}
