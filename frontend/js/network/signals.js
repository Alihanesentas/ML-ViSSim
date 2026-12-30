// One point of the data on its way through the network. Every light is a real number of this very
// point: what a neuron answers, times the weight of the connection it runs along.

import { built } from "../core/formula.js";
import { TONES } from "../core/neurons.js";
import { cssColor, isLight } from "../core/theme.js";
import { PLANE, featuresOf } from "./features.js";

export const BEND = {
  tanh: Math.tanh, sigmoid: (z) => 1 / (1 + Math.exp(-z)), relu: (z) => Math.max(z, 0),
  softplus: (z) => Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z))), sine: Math.sin,
};
/** Learns an activation somebody typed in. Its formula is its name. */
export function addActivation(formula, { tree }) {
  const value = built(tree);
  BEND[formula] = (z) => value({ z });
}
const ONWARD = 520; // milliseconds from one layer to the next
const REST = 900; // so long the answer can be read
const MOST = 140; // lights between two layers
const colors = () => [TONES[0].join(", "), TONES[2].join(", ")]; // against and for class 1, as everywhere on the page

/** The features of one point and what every neuron answers, layer by layer. The last one is the chance of class 1. */
export function forward(point, { weights, shifts }, activation, features = PLANE) {
  const answers = [featuresOf(point, features)];
  weights.forEach((layer, l) => {
    const z = shifts[l].map((shift, j) => layer.reduce((sum, row, i) => sum + row[j] * answers[l][i], shift));
    answers.push(z.map(l === weights.length - 1 ? BEND.sigmoid : BEND[activation]));
  });
  return answers;
}

const spot = {};
/** A soft light, drawn once for every colour. */
function light(color) {
  if (spot[color]) return spot[color];
  const canvas = new OffscreenCanvas(48, 48), pen = canvas.getContext("2d"), fade = pen.createRadialGradient(24, 24, 1, 24, 24, 24);
  for (const [at, much] of [[0, 1], [0.3, 0.9], [0.42, 0.25], [0.7, 0]]) fade.addColorStop(at, `rgba(${color}, ${much})`);
  pen.fillStyle = fade;
  pen.fillRect(0, 0, 48, 48);
  return (spot[color] = canvas);
}

export class Signals {
  /** canvas: lies over the network. now: gives { run, frame, layout }, or null while nothing is to be shown. */
  constructor(canvas, now) {
    Object.assign(this, { canvas, now, on: false, turn: 0 });
  }

  set(on) {
    this.on = on;
    this.once = false;
    this.#empty();
    this.#start();
  }

  /** Send a certain point next. When no others are on their way, this one goes alone. */
  send(index) {
    this.next = index;
    this.trip = null;
    this.once = !this.on;
    this.#start();
  }

  #start() {
    cancelAnimationFrame(this.waiting);
    if (this.on || this.once) this.waiting = requestAnimationFrame((time) => this.#tick(time));
  }

  /** The way of one point: the lights between the layers, with the strongest ones only. */
  #begin(time, { run, frame }) {
    const { x, y } = run.points, index = this.next ?? (this.turn++ * 61) % x.length, answers = forward(x[index], frame, run.activation, run.features);
    this.next = undefined;
    const lights = frame.weights.map((layer, l) => {
      const all = layer.flatMap((row, i) => row.map((weight, j) => ({ i, j, much: weight * answers[l][i] })));
      const strongest = Math.max(...all.map(({ much }) => Math.abs(much))) || 1;
      return all.map((one) => ({ ...one, part: Math.abs(one.much) / strongest })).filter(({ part }) => part > 0.06).sort((a, b) => b.part - a.part).slice(0, MOST);
    });
    this.trip = { begun: time, point: x[index], right: y[index], answers, lights, run };
  }

  #tick(time) {
    if (!this.on && !this.once) return;
    this.waiting = requestAnimationFrame((next) => this.#tick(next));
    const now = this.now();
    if (!now) return this.trip && this.#empty();
    if (!this.trip || this.trip.run !== now.run || time - this.trip.begun > now.run.sizes.length * ONWARD + REST) {
      if (this.once && this.trip) return this.set(false);
      this.#begin(time, now);
    }
    this.#draw(time - this.trip.begun, now);
  }

  /** Nothing is on the way. A canvas with a new size holds nothing. */
  #empty() {
    this.trip = null;
    this.canvas.width = 1;
  }

  #clear() {
    const { canvas } = this, sharp = Math.min(devicePixelRatio, 2), width = Math.round(canvas.clientWidth * sharp), height = Math.round(canvas.clientHeight * sharp);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const pen = canvas.getContext("2d");
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, width, height);
    pen.setTransform(sharp, 0, 0, sharp, 0, 0);
    return pen;
  }

  #draw(gone, { run, layout: { at, wire, side, last } }) {
    const pen = this.#clear(), COLORS = colors(), { point, right, answers, lights } = this.trip, layers = run.sizes.length;
    const here = (left, middle, size) => [left + ((point[0] + run.reach) / (2 * run.reach)) * size, middle - size / 2 + ((run.reach - point[1]) / (2 * run.reach)) * size];
    // Where the light has been, the place of the point shows in the picture of every neuron.
    for (let l = 0; l < layers; l++) {
      const since = gone - l * ONWARD;
      if (since < 0) break;
      const end = l === layers - 1, size = end ? last : side, much = Math.max(...answers[l].map(Math.abs)) || 1;
      answers[l].forEach((answer, i) => {
        const [x, y] = at(l, i), left = end ? x : x - side / 2, strength = end ? 1 : Math.abs(answer) / much, flash = Math.exp(-since / 260);
        const color = COLORS[Number(end ? answer > 0.5 : answer > 0)];
        pen.strokeStyle = `rgba(${color}, ${0.25 + 0.75 * strength * Math.max(flash, 0.35)})`;
        pen.lineWidth = 1 + 2.2 * strength * Math.max(flash, 0.3);
        pen.beginPath();
        pen.roundRect(left - 1, y - size / 2 - 1, size + 2, size + 2, 3);
        pen.stroke();
        const [a, b] = here(left, y, size), radius = end ? 4.5 : Math.max(1.6, side / 16);
        pen.beginPath();
        pen.arc(a, b, radius + 1.2, 0, 7);
        pen.fillStyle = `rgb(${cssColor("--rim")})`;
        pen.fill();
        pen.beginPath();
        pen.arc(a, b, radius, 0, 7);
        pen.fillStyle = `rgb(${COLORS[right]})`;
        pen.fill();
      });
    }
    // Light adds up in the dark. On paper it would only become white.
    if (!isLight()) pen.globalCompositeOperation = "lighter";
    const between = Math.floor(gone / ONWARD);
    for (const { i, j, much, part } of lights[between] ?? []) {
      const picture = light(COLORS[Number(much > 0)]), size = 5 + 13 * part;
      // The head and a few fainter lights behind it.
      for (let k = 0; k < 5; k++) {
        const t = (gone - between * ONWARD - 22 * k) / ONWARD;
        if (t < 0) break;
        const eased = t * t * (3 - 2 * t), [x, y] = wire(between, i, j, eased), small = size * (1 - 0.13 * k);
        pen.globalAlpha = (0.35 + 0.65 * part) * (1 - k / 5);
        pen.drawImage(picture, x - small / 2, y - small / 2, small, small);
      }
    }
    pen.globalAlpha = 1;
    pen.globalCompositeOperation = "source-over";
    if (gone < (layers - 1) * ONWARD) return;
    const [x, y] = at(layers - 1, 0), chance = answers.at(-1)[0], style = getComputedStyle(this.canvas);
    pen.font = `600 13px ${style.fontFamily}`;
    pen.textAlign = "center";
    pen.fillStyle = style.color;
    pen.fillText(`${(100 * Math.max(chance, 1 - chance)).toFixed(0)} % ${chance > 0.5 ? "orange" : "blue"}`, x + last / 2, y + last / 2 + 22);
    pen.font = `13px ${style.fontFamily}`;
    pen.globalAlpha = 0.7;
    pen.fillText(Number(chance > 0.5) === right ? "right" : "wrong", x + last / 2, y + last / 2 + 40);
    pen.globalAlpha = 1;
  }
}
