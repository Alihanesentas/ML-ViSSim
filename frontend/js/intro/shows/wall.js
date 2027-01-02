// Some of the simulations in pictures, in rows that pass by.
import { element } from "../../core/format.js";
import { isLight } from "../../core/theme.js";

const ROWS = [
  ["index", "physics", "gan", "sampling", "dimensions", "swarms"],
  ["network", "race", "equations", "curves", "doubt", "offspring"],
  ["clusters", "diffusion", "forecast", "borders", "front", "chaos"],
  ["energy", "memory", "fooled", "flow", "tables", "zoo"],
];

export default async function wall({ frame }) {
  const images = [], picture = (name) => { const one = element("img", { alt: "", width: 640, height: 400, decoding: "async" }); images.push([one, name]); return one; };
  // Every row stands there twice, so that it can go on without an end.
  const rows = element("div", { class: "wall" }, ...ROWS.map((names) => element("div", {}, ...[...names, ...names].map(picture))));
  const look = () => { for (const [one, name] of images) one.src = `assets/gallery/${name}${isLight() ? "-light" : ""}.webp`; };
  look();
  frame.append(rows);
  return { seconds: 0.5, at() {}, look };
}
