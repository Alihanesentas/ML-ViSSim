// Draws the layers of a lab: dots, lines, bands, tables of colours and words. It knows no method.
import { blend, glowing, halo, readColor, rgba } from "../core/paper.js";

const NAMES = ["run-1", "run-2", "run-3", "run-4", "run-5", "run-6"];
const EDGE = { top: 26, side: 34 };
/** A place along something, from 0 to 1, as a colour. */
const RAMP = [[92, 104, 255], [60, 178, 250], [70, 220, 160], [255, 214, 92], [255, 118, 72]];

/** Up to so many words of a frame give way to each other. More of them are marks, such as digits as points. */
const FEW = 60;
/** The width at which words have their full size, and the smallest size they get. */
const WIDE = 620, LEAST = 9;

/** More dots than this shine so little that nobody would see it. */
const SHINING = 140;
/** Lines of equal height on a field. */
const LEVELS = 9;
/** How many frames a trail goes back. */
const TRAIL = 9;

function ramp(part) {
  const at = Math.min(Math.max(part, 0), 1) * (RAMP.length - 1), low = Math.min(Math.floor(at), RAMP.length - 2);
  return blend(RAMP[low], RAMP[low + 1], at - low);
}

function palette(host) {
  const some = Object.fromEntries(["ink", "soft", "bad", "panel", "stage"].map((name) => [name, readColor(host, `--${name}`)]));
  return { ...some, numbers: NAMES.map((name) => readColor(host, `--${name}`)) };
}

/** Fields that are drawn already. Many frames share the same one. */
const kept = new WeakMap();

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
    const side = small ? 3 : EDGE.side, up = small ? 3 : EDGE.top, down = small ? 3 : document.getElementById("player").offsetHeight + 38;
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
    frame.layers.forEach((at, i) => {
      const layer = run.layers[at];
      if (layer.trail && !this.small) this.#trail(run, k, i, layer, colors);
      this[`_${layer.kind}`](layer, colors);
    });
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

  /** The last places of dots that are the same ones in every frame. All of them were calculated, and only those are joined. */
  #trail(run, k, i, layer, colors) {
    const { pen } = this, past = [];
    for (let j = k; j >= Math.max(k - TRAIL, 0); j--) {
      const before = run.layers[run.frames[j].layers[i]];
      if (before?.kind !== "dots" || before.at.length !== layer.at.length) break;
      past.push(before.at.map((place) => this.at(place)));
    }
    pen.globalCompositeOperation = "lighter";
    for (let j = 1; j < past.length; j++) {
      const young = 1 - (j - 1) / TRAIL;
      pen.lineWidth = 0.6 + 1.8 * young;
      past[j].forEach((from, n) => {
        pen.strokeStyle = rgba(this.#color(layer, n, colors), 0.42 * young * young);
        pen.beginPath();
        pen.moveTo(...from);
        pen.lineTo(...past[j - 1][n]);
        pen.stroke();
      });
    }
    pen.globalCompositeOperation = "source-over";
  }

  _dots(layer, colors) {
    const { pen, small } = this, { at, size = 1, ring } = layer, usual = small ? 1.4 : at.length > 250 ? 2.7 : 3.7;
    const each = at.map((place, i) => ({
      at: this.at(place), color: this.#color(layer, i, colors), radius: usual * (Array.isArray(size) ? size[i] : size),
      alpha: Array.isArray(layer.alpha) ? layer.alpha[i] : layer.alpha ?? 1,
    }));
    const round = ([x, y], radius) => { pen.beginPath(); pen.arc(x, y, radius, 0, 7); };
    if (!small && layer.color !== "soft" && (at.length <= SHINING || layer.trail)) {
      pen.globalCompositeOperation = "lighter";
      for (const { at: [x, y], color, radius, alpha } of each) {
        if (radius < 2.4) continue;
        const wide = radius * (ring ? 4.4 : 4);
        pen.globalAlpha = alpha * (ring ? 0.35 : 0.55);
        pen.drawImage(halo(color), x - wide, y - wide, 2 * wide, 2 * wide);
      }
      pen.globalAlpha = 1;
      pen.globalCompositeOperation = "source-over";
    }
    for (const { at: place, color, radius, alpha } of each) {
      if (ring) {
        round(place, radius + (small ? 1.5 : 5));
        pen.strokeStyle = rgba(color, alpha);
        pen.lineWidth = small ? 1 : 2;
        pen.stroke();
        continue;
      }
      // A dark edge parts it from what lies below and beside it.
      if (!small && radius >= 2) {
        round(place, radius + 1.3);
        pen.fillStyle = rgba(colors.stage, 0.8 * alpha);
        pen.fill();
      }
      round(place, radius);
      pen.fillStyle = rgba(color, alpha);
      pen.fill();
    }
  }

  _lines(layer, colors) {
    const { pen, small } = this, { width = 1.5, alpha = 1, dash } = layer, few = layer.paths.length <= 12;
    pen.setLineDash(dash ? (small ? [2, 3] : [2, 6]) : []);
    layer.paths.forEach((path, i) => {
      const thick = (Array.isArray(width) ? width[i] : width) * (small ? 0.6 : 1), strong = Array.isArray(alpha) ? alpha[i] : alpha, color = this.#color(layer, i, colors);
      pen.beginPath();
      for (const place of path) pen.lineTo(...this.at(place));
      // A line that matters shines a little.
      if (!small && !dash && few && thick >= 2 && thick <= 6 && strong > 0.6 && layer.color !== "soft") {
        for (const [wide, much] of [[5.5, 0.07], [3, 0.12]]) {
          pen.lineWidth = thick * wide;
          pen.strokeStyle = rgba(color, much);
          pen.stroke();
        }
      }
      pen.lineWidth = dash && !small ? Math.max(thick, 1.6) : thick;
      pen.strokeStyle = rgba(color, strong);
      pen.stroke();
    });
    pen.setLineDash([]);
  }

  _band(layer, colors) {
    const { pen } = this, { x, low, high } = layer, color = this.#color(layer, 0, colors);
    const over = x.map((v, i) => this.at([v, high[i]])), under = x.map((v, i) => this.at([v, low[i]])), heights = [...over, ...under].map(([, y]) => y);
    const fade = pen.createLinearGradient(0, Math.min(...heights), 0, Math.max(...heights));
    for (const [at, much] of [[0, 0.3], [0.5, 0.16], [1, 0.3]]) fade.addColorStop(at, rgba(color, much));
    pen.beginPath();
    for (const place of over) pen.lineTo(...place);
    for (const place of under.toReversed()) pen.lineTo(...place);
    pen.fillStyle = fade;
    pen.fill();
  }

  /** A table. Values above 0 are blue and below 0 orange, or with `gray` from black to white, or all of one `tint`. */
  _cells(layer, colors) {
    const { pen, small } = this, { rows, columns, box: [left, bottom, right, top], smooth } = layer;
    const [x, y] = this.at([left, top]), [a, b] = this.at([right, bottom]), wide = (a - x) / columns, high = (b - y) / rows;
    if (smooth) return this.#field(layer, colors, x, y, a - x, b - y);
    const paint = this.#paints(layer, colors), space = small || Math.min(wide, high) < 5 ? 0 : Math.min(Math.min(wide, high) * 0.1, 2), curve = space && Math.min(Math.min(wide, high) * 0.2, 6);
    if (!space || rows * columns > 9000) {
      const sheet = new OffscreenCanvas(columns, rows), ink = sheet.getContext("2d"), image = ink.createImageData(columns, rows);
      layer.values.forEach((v, i) => paint(v, image.data, 4 * i));
      ink.putImageData(image, 0, 0);
      pen.imageSmoothingEnabled = false;
      return pen.drawImage(sheet, x, y, a - x, b - y);
    }
    const color = [0, 0, 0, 0];
    layer.values.forEach((v, i) => {
      paint(v, color, 0);
      if (color[3] < 4) return;
      pen.fillStyle = rgba(color.slice(0, 3), color[3] / 255);
      pen.beginPath();
      pen.roundRect(x + (i % columns) * wide + space / 2, y + Math.floor(i / columns) * high + space / 2, wide - space, high - space, curve);
      pen.fill();
    });
  }

  /** What colour a value of a table has. The function that comes back writes it as four bytes. */
  #paints({ gray, tint, alpha = 0.6, smooth }, colors) {
    const { stage } = colors;
    if (gray) {
      const none = blend(stage, [255, 255, 255], 0.07);
      return (v, to, at) => { for (let c = 0; c < 3; c++) to[at + c] = none[c] + (250 - none[c]) * Math.max(v, 0); to[at + 3] = 255; };
    }
    const [high, low] = tint ? [colors[tint] ?? colors.numbers[0], null] : colors.numbers, up = glowing(high, stage), down = low && glowing(low, stage), most = 0.22 + 0.72 * alpha;
    return (v, to, at) => {
      const part = Math.min(Math.abs(v), 1), table = v < 0 && down ? down : up, k = 3 * Math.round(255 * Math.min(part * most, 1));
      for (let c = 0; c < 3; c++) to[at + c] = table[k + c];
      // Where there is nothing, the stage is seen.
      to[at + 3] = 255 * Math.min(part * (smooth ? 5 : 9), 1);
    };
  }

  /**
   * A field without steps. With `relief` it is ground, lit from the upper left and with lines of equal height:
   * 1 if large values are high, -1 if they are deep.
   */
  #field(layer, colors, x, y, wide, high) {
    const { pen, small } = this, { rows, columns, values } = layer, relief = small ? 0 : layer.relief, fine = relief ? 1 : small ? 1 : 2;
    const across = Math.max(Math.round(wide / fine), 1), down = Math.max(Math.round(high / fine), 1), size = `${across}x${down}`;
    if (kept.get(layer)?.size !== size) kept.set(layer, { size, sheet: null });
    const store = kept.get(layer);
    if (!store.sheet) {
      const paint = this.#paints(layer, colors), sheet = new OffscreenCanvas(across, down), ink = sheet.getContext("2d"), image = ink.createImageData(across, down), { data } = image;
      const place = (k, count, all) => { const at = Math.min(Math.max(((k + 0.5) / all) * count - 0.5, 0), count - 1), first = Math.min(Math.floor(at), Math.max(count - 2, 0)); return [first, Math.min(first + 1, count - 1), at - first]; };
      const xs = Array.from({ length: across }, (_, i) => place(i, columns, across)), ys = Array.from({ length: down }, (_, j) => place(j, rows, down)), all = new Float32Array(across * down);
      ys.forEach(([r, s, v], j) => xs.forEach(([c, d, u], i) => {
        all[j * across + i] = (values[r * columns + c] * (1 - u) + values[r * columns + d] * u) * (1 - v) + (values[s * columns + c] * (1 - u) + values[s * columns + d] * u) * v;
      }));
      for (let j = 0, k = 0; j < down; j++) {
        for (let i = 0; i < across; i++, k++) {
          const value = all[k];
          paint(value, data, 4 * k);
          if (!relief) continue;
          const dx = (all[k + (i < across - 1 ? 1 : 0)] - all[k - (i ? 1 : 0)]) / 2, dy = (all[j < down - 1 ? k + across : k] - all[j ? k - across : k]) / 2, steep = Math.hypot(dx, dy);
          const level = value * LEVELS, away = Math.abs(level - Math.round(level)) / (steep * LEVELS + 1e-6);
          const line = Math.round(level) > 0 ? Math.max(1.1 - away, 0) * 0.2 : 0, light = 1 + 0.5 * relief * Math.tanh(((dx + dy) * across) / 8);
          for (let c = 4 * k; c < 4 * k + 3; c++) data[c] = Math.min(data[c] * light + 235 * line, 255);
          data[4 * k + 3] = Math.max(data[4 * k + 3], 255 * line);
        }
      }
      ink.putImageData(image, 0, 0);
      store.sheet = sheet;
    }
    pen.save();
    pen.beginPath();
    pen.roundRect(x, y, wide, high, small ? 3 : 14);
    pen.clip();
    pen.imageSmoothingEnabled = true;
    pen.imageSmoothingQuality = "high";
    pen.drawImage(store.sheet, x, y, wide, high);
    pen.restore();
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

  /** Numbers at the edges, and a faint point wherever two of them meet. */
  #rules({ soft }) {
    const { pen, width, height, foot } = this, [low, up] = this.place(0, 0), [high, down] = this.place(width, height);
    pen.font = `12px ${getComputedStyle(this.canvas).fontFamily}`;
    const gap = (wide) => { const power = 10 ** Math.floor(Math.log10(wide / 5)); return power * [1, 2, 5, 10].find((n) => (n * power * 8) >= wide); };
    const text = (v) => String(Number(v.toPrecision(6))).replace("-", "−"), across = gap(high - low), along = gap(up - down);
    const xs = [], ys = [];
    for (let k = Math.ceil(low / across); k * across <= high; k++) xs.push([k * across, this.at([k * across, 0])[0]]);
    for (let k = Math.ceil(down / along); k * along <= up; k++) ys.push([k * along, this.at([0, k * along])[1]]);
    pen.fillStyle = rgba(soft, 0.42);
    for (const [, x] of xs) for (const [, y] of ys) if (y < foot + 2) pen.fillRect(x - 1, y - 1, 2, 2);
    pen.fillStyle = rgba(soft, 0.8);
    pen.textAlign = "center";
    for (const [v, x] of xs) if (x > 40 && x < width - 16) pen.fillText(text(v), x, foot + 18);
    pen.textAlign = "left";
    for (const [v, y] of ys) if (y > EDGE.top - 6 && y < foot) pen.fillText(text(v), 10, y + 4);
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
