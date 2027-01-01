// What a network can be given of a point. The backend calculates the same for the training.
import { built } from "../core/formula.js";

export const FEATURES = {
  x1: ["x₁", (a) => a],
  x2: ["x₂", (_, b) => b],
  x1_squared: ["x₁²", (a) => a * a],
  x2_squared: ["x₂²", (_, b) => b * b],
  product: ["x₁x₂", (a, b) => a * b],
  sin_x1: ["sin 3x₁", (a) => Math.sin(3 * a)],
  sin_x2: ["sin 3x₂", (_, b) => Math.sin(3 * b)],
};

/** Learns a feature somebody typed in. Its formula is its name. */
export function addFeature(formula, { label, tree }) {
  const value = built(tree);
  FEATURES[formula] = [label.replaceAll("x1", "x₁").replaceAll("x2", "x₂"), (a, b) => value({ x1: a, x2: b })];
}

export const PLANE = ["x1", "x2"];
export const MOST = 32; // features of one network

export const featuresOf = ([a, b], names) => names.map((name) => FEATURES[name][1](a, b));

/** A feature over the plane as bytes, from its own lowest to its own highest value around 0. */
export function bytesOf(name, side, reach) {
  const at = (k) => ((k + 0.5) / side) * 2 * reach - reach;
  const values = Array.from({ length: side * side }, (_, k) => FEATURES[name][1](at(k % side), -at(Math.floor(k / side))));
  const most = Math.max(...values.map(Math.abs)) || 1;
  return Uint8Array.from(values, (value) => Math.round(((value / most + 1) / 2) * 255));
}
