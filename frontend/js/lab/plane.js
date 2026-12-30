// Draws the layers of a lab: dots, lines, bands, tables of colours and words. It knows no method.
import { readColor, rgba } from "../core/paper.js";

const NAMES = ["run-1", "run-2", "run-3", "run-4", "run-5", "run-6"];
const EDGE = { top: 60, side: 26 };
/** A place along something, from 0 to 1, as a colour. */
const RAMP = [[51, 90, 220], [40, 170, 200], [90, 200, 110], [235, 200, 70], [231, 90, 50]];

/** Up to so many words of a frame give way to each other. More of them are marks, such as digits as points. */
const FEW = 60;
/** The width at which words have their full size, and the smallest size they get. */
const WIDE = 620, LEAST = 9;

const blend = (a, b, part) => a.map((v, i) => v + (b[i] - v) * part);
function ramp(part) {
  const at = Math.min(Math.max(part, 0), 1) * (RAMP.length - 1), low = Math.min(Math.floor(at), RAMP.length - 2);
  return blend(RAMP[low], RAMP[low + 1], at - low);
}

function palette(host) {
  const some = Object.fromEntries(["ink", "soft", "bad", "panel"].map((name) => [name, readColor(host, `--${name}`)]));
  return { ...some, numbers: NAMES.map((name) => readColor(host, `--${name}`)) };
}

export class LabPlane {
  constructor(canvas, small = false) {
    Object.assign(this, { canvas, small });
  }

  /** Clears the picture and finds out where a place of the box lies on it. */
  #prepare([left, bottom, right, top], equal) {
    const { canvas, small } = this, { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
    Object.assign(canvas, { width: Math.round(width * sharp), height: Math.round(height * sharp) });
    this.pen = canvas.getContext("2d");
    this.pen.scale(sharp, sharp);
    this.pen.lineCap = this.pen.lineJoin = "round";
    const side = small ? 3 : EDGE.side, up = small ? 3 : EDGE.top, down = small ? 3 : document.getElementById("player").offsetHeight + 40;
    const room = [width - 2 * side, height - up - down];
    let unit = [room[0] / (right - left), room[1] / (top - bottom)];
    if (equal) unit = Array(2).fill(Math.min(...unit));
    const middle = [side + room[0] / 2, up + room[1] / 2], centre = [(left + right) / 2, (bottom + top) / 2];
    this.at = ([x, y]) => [middle[0] + (x - centre[0]) * unit[0], middle[1] - (y - centre[1]) * unit[1]];
    this.place = (x, y) => [centre[0] + (x - middle[0]) / unit[0], centre[1] - (y - middle[1]) / unit[1]];
    Object.assign(this, { width, height, foot: height - down });
    return room[0] > 20 && room[1] > 20;
  }

  draw(run, k, cross = null) {
    const frame = run.frames[k];
    if (!this.#prepare(frame.box, run.equal)) return;
    const colors = palette(this.canvas.parentElement);
    this.told = [];
    if (!this.small && run.rules) this.#rules(colors);
    for (const at of frame.layers) this[`_${run.layers[at].kind}`](run.layers[at], colors);
    this.#write();
    if (cross) this.#cross(cross, colors);
  }

  /** The colour of one part: a number of the palette, a name, a shade from 0 to 1, or a tone from -1 to 1. */
  #color(layer, i, colors) {
    if (layer.shade) return ramp(layer.shade[i]);
    if (layer.tone) return blend(colors.soft, colors.numbers[layer.tone[i] > 0 ? 0 : 1], Math.sqrt(Math.min(Math.abs(layer.tone[i]), 1)));
    const { color } = layer, one = Array.isArray(color) ? color[i] : color;
    return typeof one === "string" ? colors[one] : colors.numbers[one % colors.numbers.length];
  }

  _dots(layer, colors) {
    const { pen, small } = this, { at, size = 1, ring } = layer, usual = small ? 1.3 : at.length > 250 ? 3 : 3.8;
    at.forEach((place, i) => {
      const alpha = Array.isArray(layer.alpha) ? layer.alpha[i] : layer.alpha ?? 1;
      const [x, y] = this.at(place), color = this.#color(layer, i, colors), radius = usual * (Array.isArray(size) ? size[i] : size);
      pen.beginPath();
      pen.arc(x, y, ring ? radius + (small ? 1.5 : 5) : radius, 0, 7);
      if (ring) {
        pen.strokeStyle = rgba(color, alpha);
        pen.lineWidth = small ? 1 : 1.8;
        return pen.stroke();
      }
      pen.fillStyle = rgba(color, alpha);
      pen.fill();
      if (small || radius < 2) return;
      pen.strokeStyle = `rgba(255, 255, 255, ${0.75 * alpha})`;
      pen.lineWidth = 0.8;
      pen.stroke();
    });
  }

  _lines(layer, colors) {
    const { pen, small } = this, { width = 1.5, alpha = 1, dash } = layer;
    pen.setLineDash(dash ? [5, 5] : []);
    layer.paths.forEach((path, i) => {
      pen.lineWidth = (Array.isArray(width) ? width[i] : width) * (small ? 0.6 : 1);
      pen.strokeStyle = rgba(this.#color(layer, i, colors), Array.isArray(alpha) ? alpha[i] : alpha);
      pen.beginPath();
      for (const place of path) pen.lineTo(...this.at(place));
      pen.stroke();
    });
    pen.setLineDash([]);
  }

  _band(layer, colors) {
    const { pen } = this, { x, low, high } = layer;
    pen.beginPath();
    x.forEach((v, i) => pen.lineTo(...this.at([v, high[i]])));
    for (let i = x.length - 1; i >= 0; i--) pen.lineTo(...this.at([x[i], low[i]]));
    pen.fillStyle = rgba(this.#color(layer, 0, colors), 0.17);
    pen.fill();
  }

  /** A table. Values above 0 are blue and below 0 orange, or with `gray` from black to white, or all of one `tint`. */
  _cells(layer, colors) {
    const { pen } = this, { rows, columns, values, box: [left, bottom, right, top], gray, tint, smooth, alpha = 0.6 } = layer;
    const sheet = new OffscreenCanvas(columns, rows), ink = sheet.getContext("2d"), image = ink.createImageData(columns, rows);
    values.forEach((v, i) => {
      const color = gray ? Array(3).fill(24 + 231 * Math.max(v, 0)) : tint ? colors[tint] : colors.numbers[v > 0 ? 0 : 1];
      image.data.set([...color, gray ? 255 : 255 * alpha * Math.abs(v)], 4 * i);
    });
    ink.putImageData(image, 0, 0);
    const [x, y] = this.at([left, top]), [a, b] = this.at([right, bottom]);
    pen.imageSmoothingEnabled = !!smooth;
    pen.drawImage(sheet, x, y, a - x, b - y);
  }

  /** Words are kept until the rest is drawn, so that they can make room for each other. */
  _words(layer, colors) {
    const { pen, small, width } = this, { at, texts, size = 13 } = layer;
    if (small && size < 20) return;
    const font = getComputedStyle(this.canvas).fontFamily, places = at.map((place) => this.at(place));
    let points = small ? size / 3 : Math.max(size * Math.min(width / WIDE, 1), Math.min(size, 10));
    const measured = () => { pen.font = `${points}px ${font}`; return texts.map((text) => pen.measureText(text).width); };
    let wide = measured();
    // Names along a row get smaller until they fit beside each other.
    const crowded = () => places.length <= FEW && places.some(([x, y], i) => places.slice(0, i).some(([a, b], j) => Math.abs(y - b) < 1 && Math.abs(x - a) > 8 && Math.abs(x - a) < (wide[i] + wide[j]) / 2 + 3));
    while (!small && points > LEAST && crowded()) {
      points -= 0.5;
      wide = measured();
    }
    places.forEach(([x, y], i) => this.told.push({ text: texts[i], x, y, points, wide: wide[i], color: rgba(this.#color({ color: "ink", ...layer }, i, colors)), layer }));
  }

  #write() {
    const { pen, told, width } = this, font = getComputedStyle(this.canvas).fontFamily;
    if (!this.small) for (const one of told) one.x = Math.min(Math.max(one.x, one.wide / 2 + 2), width - one.wide / 2 - 2);
    if (!this.small && told.length <= FEW) this.#part(told);
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    for (const { text, x, y, points, color } of told) {
      pen.font = `${points}px ${font}`;
      pen.fillStyle = color;
      pen.fillText(text, x, y);
    }
    pen.textAlign = "left";
    pen.textBaseline = "alphabetic";
  }

  /** Words that lie over each other move apart, up or down, but never far from where they belong. */
  #part(told) {
    for (const one of told) one.home = one.y;
    const move = (one, way) => { one.y = Math.min(Math.max(one.y + way, one.home - 1.3 * one.points), one.home + 1.3 * one.points); };
    for (let round = 0; round < 20; round++) {
      let moved = false;
      told.forEach((one, i) => told.slice(0, i).forEach((other) => {
        const across = (one.wide + other.wide) / 2 + 2 - Math.abs(one.x - other.x), down = 0.55 * (one.points + other.points) - Math.abs(one.y - other.y);
        if (across <= 0 || down <= 0.5 || (one.layer === other.layer && one.home === other.home)) return;
        const way = (one.y < other.y ? -down : down) / 2;
        move(one, way);
        move(other, -way);
        moved = true;
      }));
      if (!moved) return;
    }
  }

  #rules({ soft }) {
    const { pen, width, height, foot } = this, [low, up] = this.place(0, 0), [high, down] = this.place(width, height);
    pen.font = `12px ${getComputedStyle(this.canvas).fontFamily}`;
    pen.fillStyle = rgba(soft, 0.75);
    pen.strokeStyle = rgba(soft, 0.13);
    pen.lineWidth = 1;
    const line = (a, b, c, d) => { pen.beginPath(); pen.moveTo(a, b); pen.lineTo(c, d); pen.stroke(); };
    const gap = (wide) => { const power = 10 ** Math.floor(Math.log10(wide / 5)); return power * [1, 2, 5, 10].find((n) => (n * power * 8) >= wide); };
    const text = (v) => String(Number(v.toPrecision(6))).replace("-", "−"), across = gap(high - low), along = gap(up - down);
    pen.textAlign = "center";
    for (let v = Math.ceil(low / across) * across; v <= high; v += across) {
      const [x] = this.at([v, 0]);
      line(x, 0, x, height);
      if (x > 30 && x < width - 16) pen.fillText(text(v), x, foot + 14);
    }
    pen.textAlign = "left";
    for (let v = Math.ceil(down / along) * along; v <= up; v += along) {
      const y = this.at([0, v])[1];
      line(0, y, width, y);
      if (y > EDGE.top && y < foot) pen.fillText(text(v), 8, y - 4);
    }
  }

  /** What a hand is drawing at this moment, over the picture. */
  trace(path) {
    const { pen } = this;
    pen.strokeStyle = rgba(readColor(this.canvas.parentElement, "--run-2"));
    pen.lineWidth = 4;
    pen.beginPath();
    for (const place of path) pen.lineTo(...this.at(place));
    pen.stroke();
  }

  #cross(place, { ink }) {
    const { pen } = this, [x, y] = this.at(place);
    pen.strokeStyle = rgba(ink, 0.8);
    pen.lineWidth = 1.25;
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      pen.beginPath();
      pen.moveTo(x + 4 * dx, y + 4 * dy);
      pen.lineTo(x + 12 * dx, y + 12 * dy);
      pen.stroke();
    }
  }
}
