// Draws the network with what every neuron answers, and the answer of the whole network.
import { FEATURES, bytesOf } from "../network/features.js";
import { drawMine } from "./mine.js";
import { glowing } from "./paper.js";
import { cssColor, onTheme } from "./theme.js";

/** Class 0, no opinion, class 1. The colours are those of --run-1, the stage and --run-2. Another look changes them in place. */
export const TONES = [[], [], []];
const FIELD = [];
const mix = () => {
  ["--run-1", "--stage", "--run-2"].forEach((name, k) => TONES[k].splice(0, 3, ...cssColor(name)));
  FIELD.splice(0, 2, glowing(TONES[0], TONES[1]), glowing(TONES[2], TONES[1]));
};
mix();
onTheme(mix);

export const unpack = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

/** Bytes from 0 to 255 as a small picture: 128 has no colour. */
export function picture(bytes, side, strength) {
  const image = new ImageData(side, side);
  bytes.forEach((byte, k) => {
    const part = (byte / 255) * 2 - 1, table = FIELD[Number(part >= 0)], at = 3 * Math.round(255 * Math.min(Math.abs(part) ** 0.8 * strength, 1));
    for (let c = 0; c < 3; c++) image.data[4 * k + c] = table[at + c];
    image.data[4 * k + 3] = 255;
  });
  const canvas = new OffscreenCanvas(side, side);
  canvas.getContext("2d").putImageData(image, 0, 0);
  return canvas;
}

export function prepare(canvas) {
  const { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(width * sharp) || canvas.height !== Math.round(height * sharp)) Object.assign(canvas, { width: Math.round(width * sharp), height: Math.round(height * sharp) });
  const pen = canvas.getContext("2d");
  pen.setTransform(sharp, 0, 0, sharp, 0, 0);
  pen.clearRect(0, 0, width, height);
  pen.imageSmoothingQuality = "high";
  return { pen, width, height };
}

const onto = (reach, x, y, width, height = width) => ([a, b]) => [x + ((a + reach) / (2 * reach)) * width, y + ((reach - b) / (2 * reach)) * height];
const INK = { get ink() { return cssColor("--ink"); }, get stage() { return TONES[1]; } };

/** Where the network cannot decide, both colours fade into the background. mine: the border of the model in the lab. */
export function drawAnswer(canvas, output, points, reach, mine) {
  const { pen, width, height } = prepare(canvas);
  if (!width) return;
  const side = Math.sqrt(output.length), [low, none, high] = TONES.map((c) => `rgb(${c})`);
  pen.drawImage(picture(output, side, 0.55), 0, 0, width, height);
  pen.strokeStyle = none;
  pen.lineWidth = 1;
  points.x.forEach(([a, b], k) => {
    pen.beginPath();
    pen.arc(((a + reach) / (2 * reach)) * width, ((reach - b) / (2 * reach)) * height, points.x.length > 500 ? 2 : 3.2, 0, 7);
    pen.fillStyle = points.y[k] ? high : low;
    pen.fill();
    pen.stroke();
  });
  drawMine(pen, mine, onto(reach, 0, 0, width, height), INK);
}

/** Where everything of the network stands: every neuron, and every place of a connection between two. */
export function layoutOf({ clientWidth: width, clientHeight: height }, sizes) {
  const most = Math.max(...sizes), top = 84, bottom = document.getElementById("player").offsetHeight + 36, room = height - top - bottom;
  const side = Math.min(46, (room / most) * 0.84, (width / sizes.length) * 0.5);
  const last = Math.min(room * 0.6, width / sizes.length, 132);
  // The names of the features stand in front of them where there is room.
  const named = width > 560, first = named ? 84 : 40;
  const across = (layer) => first + ((width - first - 20 - last) * layer) / (sizes.length - 1);
  const at = (layer, i) => {
    const gap = Math.min(room / sizes[layer], side * 1.5);
    return [across(layer), top + room / 2 + (i - (sizes[layer] - 1) / 2) * gap];
  };
  const ends = (l, i, j) => {
    const [x0, y0] = at(l, i), [x1, y1] = at(l + 1, j);
    return [x0 + side / 2, y0, x1 - (l + 2 === sizes.length ? 0 : side / 2), y1];
  };
  /** A connection is a bow. `part` goes from 0 at its beginning to 1 at its end. */
  const wire = (l, i, j, part) => {
    const [from, y0, to, y1] = ends(l, i, j), rest = 1 - part, bend = 3 * rest * part;
    return [rest ** 3 * from + (bend * (from + to)) / 2 + part ** 3 * to, (rest ** 3 + bend * rest) * y0 + (part ** 3 + bend * part) * y1];
  };
  return { top, side, last, named, across, at, ends, wire };
}

export function drawNet(canvas, run, k, mine) {
  const { pen, width, height } = prepare(canvas);
  if (width < 200 || height < 220) return;
  const { sizes } = run, { neurons, weights, output } = run.frames[k], { top, side, last, named, across, at, ends } = layoutOf(canvas, sizes);
  const style = getComputedStyle(canvas), ink = style.color, [low, , high] = TONES;
  // Strong connections are thick. Their colour tells whether they speak for or against.
  weights.forEach((layer, l) => {
    const strongest = Math.max(...layer.flat().map(Math.abs)) || 1;
    layer.forEach((row, i) => row.forEach((weight, j) => {
      const strength = Math.abs(weight) / strongest;
      if (strength < 0.03) return;
      const [from, y0, to, y1] = ends(l, i, j), middle = (from + to) / 2;
      pen.beginPath();
      pen.moveTo(from, y0);
      pen.bezierCurveTo(middle, y0, middle, y1, to, y1);
      pen.strokeStyle = `rgba(${weight < 0 ? low : high}, ${(0.08 + 0.62 * strength ** 1.3).toFixed(3)})`;
      pen.lineWidth = 0.5 + 1.7 * strength;
      pen.stroke();
    }));
  });
  const tile = (image, x, y, size) => {
    pen.save();
    pen.beginPath();
    pen.roundRect(x, y - size / 2, size, size, 2);
    pen.clip();
    pen.drawImage(image, x, y - size / 2, size, size);
    pen.restore();
    pen.beginPath();
    pen.roundRect(x, y - size / 2, size, size, 2);
    pen.strokeStyle = ink;
    pen.globalAlpha = 0.35;
    pen.lineWidth = 1;
    pen.stroke();
    pen.globalAlpha = 1;
  };
  const cells = 400;
  for (let l = 1, n = 0; l < sizes.length - 1; l++) {
    for (let i = 0; i < sizes[l]; i++, n++) {
      const [x, y] = at(l, i);
      tile(picture(neurons.subarray(n * cells, (n + 1) * cells), 20, 0.95), x - side / 2, y, side);
    }
  }
  run.features.forEach((name, i) => {
    const [x, y] = at(0, i);
    tile(picture(bytesOf(name, 20, run.reach), 20, 0.95), x - side / 2, y, side);
    if (!named) return;
    pen.fillStyle = ink;
    pen.font = `12px ${style.fontFamily}`;
    pen.textAlign = "right";
    const label = FEATURES[name][0];
    pen.fillText(label.length > 9 ? `${label.slice(0, 8)}…` : label, x - side / 2 - 8, y + 4);
  });
  const [x, y] = at(sizes.length - 1, 0);
  tile(picture(output, Math.sqrt(output.length), 0.8), x, y, last);
  drawMine(pen, mine, onto(run.reach, x, y - last / 2, last), INK);
  pen.fillStyle = ink;
  pen.font = `13px ${style.fontFamily}`;
  pen.textAlign = "center";
  const roomy = across(1) - across(0) > 60;
  sizes.forEach((_, l) => pen.fillText(l === 0 ? (roomy ? "features" : "in") : l === sizes.length - 1 ? "output" : roomy ? `layer ${l}` : l, across(l) + (l === sizes.length - 1 ? last / 2 : 0), top - 10));
}
