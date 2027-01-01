// What belongs together in a run of a lab: its picture, its charts and its equations.
import { element, short } from "../core/format.js";
import { onPointed, point } from "../core/linked.js";
import { wordsFor } from "./keys.js";

/** A chart may show a number as it is, in percent, or its power of ten. */
const AS = [(v) => v, (v) => 100 * v, Math.log10];
/** Six digits of every number in an equation are sent. */
const same = (a, b) => Math.abs(a - b) <= 3e-6 * Math.max(Math.abs(a), Math.abs(b));
const found = new WeakMap();

/** What a line is called among all charts: two of them may have a line with the same name. */
export const lineKey = (title, one) => (one === undefined ? title : `${title}: ${one}`);

/** Every line of the charts as { key: [a value for every frame, or null] }. */
function series({ frames }) {
  const all = {};
  frames.forEach(({ marks }, k) => { for (const [title, mark] of Object.entries(marks)) for (const [key, value] of mark && typeof mark === "object" ? Object.entries(mark).map(([one, v]) => [lineKey(title, one), v]) : [[lineKey(title), mark]]) (all[key] ??= Array(frames.length).fill(null))[k] = value; });
  return Object.entries(all);
}

/**
 * Which line of the charts a line of the equations is: the one that is the same number in every step of this run that has both. So it
 * is measured and not said by anybody. A number that never changes proves nothing.
 */
function linesOf(run) {
  if (found.has(run)) return found.get(run);
  const rows = new Map(), lines = series(run), links = new Map();
  run.frames.forEach(({ math }, k) => { for (const { rows: some } of math ?? []) for (const { text, value, words } of some) if (!words && value !== null) (rows.get(text) ?? rows.set(text, []).get(text)).push([k, value]); });
  for (const [text, values] of rows) for (const [key, line] of lines) {
    const both = values.filter(([k]) => line[k] !== null);
    if (both.length > 1 && new Set(both.map(([, v]) => v)).size > 1 && AS.some((as) => both.every(([k, v]) => same(as(v), line[k])))) { links.set(text, key); break; }
  }
  found.set(run, links);
  return links;
}

/** The equations of a frame, each with the line of the charts that it is. */
export function withLines(run, math) {
  const links = linesOf(run);
  return math?.map((one) => ({ ...one, rows: one.rows.map((row) => (links.has(row.text) ? { ...row, mark: { ...row.mark, line: links.get(row.text) } } : row)) }));
}

/** Pointing at a dot of the picture shows its numbers and what it stands for elsewhere, and the picture shows what is pointed at there. */
export function linkPlane({ canvas, plane, name, now, draw }) {
  const tip = element("div", { class: "of-dot", hidden: true });
  let held = null;
  canvas.after(tip);
  const see = (x, y) => {
    const { run, k } = now() ?? {}, dot = run && plane.near(run, k, x, y);
    tip.hidden = !dot;
    if (!dot) { if (held) point(null, "picture"); held = null; return; }
    held = dot;
    const rows = run.rules ? dot.at.map((v, i) => ["xy"[i], short(v)]) : [], words = wordsFor(name, run, dot.layer, dot.i);
    if (dot.moved !== undefined && run.rules) rows.push(["moved in this step", short(dot.moved, 3)]);
    tip.hidden = !rows.length && !words;
    tip.replaceChildren(...(words ? [element("b", {}, words)] : []), ...rows.map(([what, value]) => element("span", {}, element("i", {}, what), ` ${value}`)));
    const [left, top] = plane.at(dot.at), right = left > canvas.clientWidth - 190;
    Object.assign(tip.style, { left: right ? "auto" : `${left + 14}px`, right: right ? `${canvas.clientWidth - left + 14}px` : "auto", top: `${Math.max(top - 14, 4)}px` });
    point({ at: [dot.at] }, "picture");
  };
  canvas.addEventListener("pointermove", ({ clientX, clientY, pointerType, buttons }) => {
    if (pointerType === "touch" || buttons) return;
    const box = canvas.getBoundingClientRect();
    see(clientX - box.left, clientY - box.top);
  });
  canvas.addEventListener("pointerleave", () => see(-99, -99));
  onPointed((mark) => {
    const lit = mark?.at ?? [];
    if (!lit.length && !plane.lit?.length) return;
    plane.lit = lit;
    draw();
  });
}
