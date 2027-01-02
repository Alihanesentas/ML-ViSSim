// Some of the simulations in pictures, in rows that pass by.
import { element } from "../../core/format.js";
import { isLight } from "../../core/theme.js";

const ROWS = [
  ["index", "physics", "gan", "maze", "digits", "swarms"],
  ["network", "race", "attention", "curves", "doubt", "genes"],
  ["clusters", "diffusion", "forecast", "borders", "front", "chaos"],
  ["energy", "memory", "ants", "flow", "tables", "zoo"],
];

export default async function wall({ frame }) {
  const all = await (await fetch("assets/gallery.json")).json(); // one file in this preview
  const images = [], picture = (name) => { const one = element("img", { alt: "", width: 640, height: 400, decoding: "async" }); images.push([one, name]); return one; };
  // Every row stands there twice, so that it can go on without an end.
  const rows = element("div", { class: "wall" }, ...ROWS.map((names) => element("div", {}, ...[...names, ...names].map(picture))));
  const look = () => { for (const [one, name] of images) one.src = all[`${name}${isLight() ? "-light" : ""}`]; };
  look();
  frame.append(rows);
  return { seconds: 0.5, at() {}, look };
}
