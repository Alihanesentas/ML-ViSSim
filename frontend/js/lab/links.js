// What belongs together in a run of a lab: its picture, its charts and its equations.
import { element, short } from "../core/format.js";
import { point, ringsOver } from "../core/linked.js";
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
  run.frames.forEach(({ math }, k) => { for (const { rows: some, total } of math ?? []) for (const { text, value, words } of total ? [...some, total] : some) if (!words && value !== null) (rows.get(text) ?? rows.set(text, []).get(text)).push([k, value]); });
  for (const [text, values] of rows) for (const [key, line] of lines) {
    const both = values.filter(([k]) => line[k] !== null);
    if (both.length > 1 && new Set(both.map(([, v]) => v)).size > 1 && AS.some((as) => both.every(([k, v]) => same(as(v), line[k])))) { links.set(text, key); break; }
  }
  found.set(run, links);
  return links;
}

/** Places are sent with four digits after the point. A round number may be anything, and says nothing. */
const digits = (v) => Math.round(v * 1e4), exact = (v) => Number.isFinite(v) && Math.abs(v) < 1e6 && digits(v) % 100 !== 0;
/** A line is about so many dots at once. More of them have the number by chance. */
const MEANT = 2, SEEN = 3;
/** Every number of a line, with what it is called there. */
const numbersOf = ({ text, value, given = {} }) => [[`${text}|`, value], ...Object.entries(given).map(([name, v]) => [`${text}|${name}`, v])].filter(([, v]) => exact(v));
const dotsOf = (run, k) => run.frames[k].layers.flatMap((number) => (run.layers[number].kind === "dots" ? run.layers[number].at : []));

/** For both coordinates the dots of a frame that have it. */
function indexOf(run, k) {
  const sides = [new Map(), new Map()];
  for (const dot of dotsOf(run, k)) sides.forEach((side, axis) => { const key = digits(dot[axis]); if (side.has(key)) side.get(key).push(dot); else side.set(key, [dot]); });
  return sides;
}
/** The dots with a coordinate, each place once. Six digits of a large number are less than four after the point. */
const having = (side, v) => [...new Map([-1, 0, 1].flatMap((by) => side.get(digits(v) + by) ?? []).filter((dot) => dot.some((w) => Math.abs(w - v) < 6e-5)).map((dot) => [`${dot}`, dot])).values()];

const axes = new WeakMap();
/** Which numbers of the lines are a coordinate of a dot in every step: { number: 0 across or 1 up }. Measured as well. */
function axesOf(run, index) {
  if (axes.has(run)) return axes.get(run);
  const seen = new Map(), is = new Map();
  run.frames.forEach(({ math }, k) => { for (const { rows } of math ?? []) for (const row of rows) for (const [name, v] of numbersOf(row)) (seen.get(name) ?? seen.set(name, []).get(name)).push([k, v]); });
  for (const [name, all] of seen) if (all.length >= SEEN && new Set(all.map(([, v]) => v)).size > 1) for (const axis of [0, 1]) if (!is.has(name) && all.every(([k, v]) => { const some = having(index(k)[axis], v).length; return some && some <= MEANT; })) is.set(name, axis);
  axes.set(run, is);
  return is;
}

/**
 * The dots that the lines of an equation speak of: those with both of their coordinates among its numbers, and those with a coordinate that
 * is this number in every step.
 */
function placesIn({ rows }, sides, is) {
  const all = new Set(rows.flatMap(numbersOf).map(([, v]) => digits(v)));
  return rows.map((row) => {
    const found = numbersOf(row).flatMap(([name, v]) => [0, 1].flatMap((axis) => having(sides[axis], v).filter((dot) => is.get(name) === axis || (exact(dot[1 - axis]) && all.has(digits(dot[1 - axis]))))));
    const places = [...new Map(found.map((dot) => [`${dot}`, dot])).values()];
    return places.length > MEANT ? [] : places;
  });
}

const linked = new WeakMap();
/** The equations of a frame, every line with the line of the charts that it is and the dots that it speaks of. */
export function withLinks(run, k) {
  const frame = run.frames[k];
  if (!frame.math || linked.has(frame)) return linked.get(frame);
  const indexed = new Map(), index = (n) => indexed.get(n) ?? indexed.set(n, indexOf(run, n)).get(n), links = linesOf(run), is = axesOf(run, index);
  linked.set(frame, frame.math.map((one) => {
    const places = placesIn(one, index(k), is);
    return { ...one, rows: one.rows.map((row, i) => ({ ...row, mark: { ...(links.has(row.text) ? { line: links.get(row.text) } : {}), ...(places[i].length ? { at: places[i] } : {}), ...row.mark } })), ...(one.total && links.has(one.total.text) ? { total: { ...one.total, mark: { line: links.get(one.total.text) } } } : {}) };
  }));
  return linked.get(frame);
}

/** Pointing at a dot of the picture shows its numbers and what it stands for elsewhere, and the picture rings what is pointed at there. */
export function linkPlane({ canvas, plane, name, now }) {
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
  return ringsOver(canvas, (place) => plane.at?.(place));
}
