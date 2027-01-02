// Handwritten digits: first as a sheet, then where PCA puts them, and then where UMAP moves them. Somebody can write one more, which finds its place
// among them at once.
import { bytes, calm } from "../../core/page.js";
import { along, between as amid, drawn, FULL, nearest, ties, vote } from "../live/digits.js";
import { between, cage, flat, gentle, GROUPS, ink, inside, line, rgb, spaceOf, unpacked } from "../picture.js";
import { Pad } from "./digits-pad.js";

const SIDE = 8, CELL = SIDE + 2, PIXELS = SIDE * SIDE, ROW = 25, NEAR = 5, MOST = 15, TERMS = 2;
const BEGINS = 0.38, LASTS = 0.58; // the part of the time in which UMAP moves the digits
const SETTLES = 0.06; // and the part of this way after which a new digit lies between its neighbours
const LARGE = 64, REACH = 16, BESIDE = 44; // pixels: of a digit that is pointed at, around the pointer, and from a place to its picture
const LOW = "₀₁₂₃₄₅₆₇₈₉", small = (n) => String(n).replace(/\d/g, (d) => LOW[d]);
const fixed = (v, digits = 2) => v.toFixed(digits).replace("-", "−"), named = (digit) => `${digit === "8" ? "an" : "a"} ${digit}`;

export const hold = { up: "z", height: "Height: share of the five nearest that are another digit" };

export default async function digits({ frame, data, chosen, redraw, renew, view }) {
  const kept = await data("digits"), { digit, steps } = kept, path = unpacked(kept.path), count = digit.length, pixels = bytes(kept.pixels), full = bytes(kept.full), last = steps.length - 1;
  const mean = unpacked(kept.mean), both = unpacked(kept.ways), ways = [both.subarray(0, PIXELS), both.subarray(PIXELS)];
  const rows = Float32Array.from({ length: count * PIXELS }, (_, p) => (p % 2 ? pixels[p >> 1] & 15 : pixels[p >> 1] >> 4) + ((full[p >> 3] >> (7 - (p & 7))) & 1));
  const rowOf = (n) => rows.slice(n * PIXELS, (n + 1) * PIXELS);
  const places = (k) => path.subarray(2 * count * k, 2 * count * (k + 1)), reach = steps.map((_, k) => places(k).reduce((most, v) => Math.max(most, Math.abs(v)), 0));
  /** The digits that are nearest to a place on the map, and how many of them are another one than `what`. */
  const around = (k, x, y, what, but = -1) => {
    const now = places(k), near = [];
    for (let m = 0; m < count; m++) {
      if (m === but) continue;
      const far = (now[2 * m] - x) ** 2 + (now[2 * m + 1] - y) ** 2;
      if (near.length === NEAR && far >= near[NEAR - 1][0]) continue;
      let at = near.length;
      while (at && near[at - 1][0] > far) at--;
      near.splice(at, 0, [far, m]);
      if (near.length > NEAR) near.pop();
    }
    return near.filter(([, m]) => digit[m] !== what).length / NEAR;
  };
  const strays = [], straysAt = (k) => (strays[k] ??= Float32Array.from({ length: count }, (_, n) => around(k, places(k)[2 * n], places(k)[2 * n + 1], digit[n], n)));
  const movedAt = (part) => inside((part - BEGINS) / LASTS);

  // ---- What somebody has done: the strokes, the row of pixels that came out, or one of the digits that are there.
  let strokes = [], row = null, picked = -1, pixel = 27, k = NEAR, over = -1, lit = null, method = chosen() === "pca" ? "pca" : "umap";
  let run = null, before = null; // what follows from the row, and its line in the chart before the last change
  let sprites = null, own = null, told = "", spots = [];

  /** Everything that follows from the row in the pad: its place along both directions, its neighbours, and how the run treats it. */
  function follow() {
    if (!row) { run = null; return; }
    const z = ways.map((way) => along(row, mean, way)), near = nearest(row, rows, k, picked), held = ties(near), found = vote(near, digit);
    run = { z, near, ties: held.ties, width: held.width, all: held.ties.reduce((a, b) => a + b, 0), ...found, trace: null };
    own = spriteOf(row, rgb("--ink"));
  }
  const placed = (t, one = run) => (picked >= 0 && one === run ? [places(t)[2 * picked], places(t)[2 * picked + 1]] : amid(one.near, one.ties, places(t)));
  /** Where it is at a moment: on its projection, and with UMAP soon between its neighbours. */
  function whereabouts(time, moved) {
    const t = Math.min(Math.floor(time), last - 1), first = picked >= 0 ? placed(0) : run.z.map(({ sum }) => sum * kept.scale);
    if (!moved) return first;
    const [a, b] = [placed(t), placed(t + 1)], on = picked >= 0 ? 1 : gentle(moved / SETTLES);
    return [0, 1].map((axis) => between(first[axis], between(a[axis], b[axis], time - t), on));
  }
  const traceOf = (one) => (one.trace ??= steps.map((_, t) => { const [x, y] = t || picked >= 0 ? placed(t, one) : one.z.map(({ sum }) => sum * kept.scale); return around(t, x, y, one.what, picked); }));
  /** Calculates it again. What was there before stays in the chart until the next change begins. */
  let changing = 0;
  function again() {
    const now = performance.now();
    if (now - changing > 400) before = run && traceOf(run);
    changing = now;
    follow();
  }
  const changed = (from) => { again(); renew(from); };
  /** On which side of its place the picture of the row hides none of its neighbours. It stays there for as long as it can. */
  let side = 0;
  function beside(x, y, large, [left, above, right, below]) {
    const spotOf = (k) => [x + (k % 2 ? -1 : 1) * BESIDE, y + (k > 1 ? 1 : -1) * BESIDE], room = large / 2 + 4;
    const free = [0, 1, 2, 3].map((k) => { const [a, b] = spotOf(k); return a - room < left || a + room > right || b - room < above || b + room > below ? 0 : Math.min(...run.near.map(({ n }) => Math.hypot(spots[n][1] - a, spots[n][2] - b))); }), best = free.indexOf(Math.max(...free));
    if (free[side] < room && free[best] > free[side] * 1.3) side = best;
    return spotOf(side);
  }

  // ---- The pictures of the digits

  function spriteOf(values, [r, g, b]) {
    const one = Object.assign(document.createElement("canvas"), { width: SIDE, height: SIDE }), pen = one.getContext("2d"), image = pen.createImageData(SIDE, SIDE);
    values.forEach((v, p) => image.data.set([r, g, b, (v / FULL) * 255], 4 * p));
    pen.putImageData(image, 0, 0);
    return one;
  }
  /** All digits side by side on one small canvas, each in the colour of its number. Without an empty border each would take on the colours of the next one. */
  function look() {
    sprites = Object.assign(document.createElement("canvas"), { width: CELL * ROW, height: CELL * Math.ceil(count / ROW) });
    const pen = sprites.getContext("2d"), image = pen.createImageData(sprites.width, sprites.height), tones = GROUPS.map(rgb);
    for (let n = 0; n < count; n++) for (let p = 0; p < PIXELS; p++) {
      const pair = pixels[(PIXELS * n + p) >> 1], much = p % 2 ? pair & 15 : pair >> 4, x = (n % ROW) * CELL + 1 + (p % SIDE), y = Math.floor(n / ROW) * CELL + 1 + Math.floor(p / SIDE), at = 4 * (y * sprites.width + x);
      image.data.set([...tones[+digit[n]], much * 17], at);
    }
    pen.putImageData(image, 0, 0);
    if (row) own = spriteOf(row, rgb("--ink"));
  }
  const pad = new Pad(frame, {
    read: () => ({ strokes, row, pixel, lit: lit?.startsWith("pixel") ? Number(lit.slice(6)) : null, terms: run && { z1: run.z[0].terms, z2: run.z[1].terms }[lit], says: !row ? "Its 64 pixels" : picked >= 0 ? `Digit ${picked + 1}, ${named(digit[picked])}` : "Its 64 pixels" }),
    onstrokes(now, done) {
      const first = !row || picked >= 0;
      strokes = now;
      picked = -1;
      row = drawn(strokes).pixels;
      changed(first ? { from: calm() ? undefined : 1 } : undefined);
      if (done) view?.hand?.done?.();
    },
    onpixel(j, value, done) {
      pixel = j;
      if (value !== null) {
        row = row ? row.slice() : new Float32Array(PIXELS);
        row[j] = value;
        // It is a digit of the data no longer.
        picked = -1;
        strokes = [];
        changed();
      } else renew();
      if (done) view?.hand?.done?.();
    },
    onclear() { strokes = []; row = null; picked = -1; before = null; follow(); renew(); view?.hand?.done?.(); },
  });
  const sheet = flat(frame, redraw, view);
  look();

  /** The digit of the data that is drawn at a place, or -1. */
  const at = (x, y) => {
    let best = -1, far = REACH ** 2;
    for (const [n, a, b] of spots) { const d = (a - x) ** 2 + (b - y) ** 2; if (d < far) [best, far] = [n, d]; }
    return best;
  };
  const shape = (pen, n, x, y, size) => { const all = (size * CELL) / SIDE; pen.drawImage(sprites, (n % ROW) * CELL, Math.floor(n / ROW) * CELL, CELL, CELL, x - all / 2, y - all / 2, all, all); };
  /** The 8 × 8 pixels of a digit beside its dot, as large as they can be told apart. */
  function closeUp(pen, n, x, y) {
    const right = x + 18 + LARGE < sheet.wide - pad.room(frame).right, a = right ? x + 18 : x - 18 - LARGE, b = inside(y - LARGE / 2, sheet.top + 2, sheet.high - LARGE - 20);
    pen.fillStyle = ink("--stage"); pen.fillRect(a - 4, b - 4, LARGE + 8, LARGE + 24);
    pen.strokeStyle = ink("--soft"); pen.lineWidth = 1; pen.strokeRect(a - 3.5, b - 3.5, LARGE + 7, LARGE + 23);
    pen.imageSmoothingEnabled = false;
    shape(pen, n, a + LARGE / 2, b + LARGE / 2, LARGE);
    pen.imageSmoothingEnabled = true;
    pen.fillStyle = ink("--ink"); pen.font = "12px Barlow, sans-serif"; pen.textAlign = "left"; pen.textBaseline = "alphabetic";
    pen.fillText(`${digit[n]}  (row ${n + 1})`, a, b + LARGE + 14);
  }

  const show = {
    seconds: 9, hint: "Draw a digit, or click one of the others.", look, steps: last,
    stepOf: (part) => movedAt(part) * last, partOf: (step) => (step ? BEGINS + (LASTS * step) / last : BEGINS),
    choose(one) { method = one; },
    at(part) {
      const { pen, wide: whole, high: tall, top } = sheet, free = pad.room(frame), wide = whole - free.right, high = tall - free.below, room = [wide / 2 - 16, (high - top) / 2 - 16], middle = [wide / 2, top + (high - top) / 2];
      // The sheet opens in the first part of the time, and UMAP has the rest.
      const open = gentle(part / (method === "pca" ? 0.6 : 0.3)), moved = method === "pca" ? 0 : movedAt(part), time = moved * last, t = Math.min(Math.floor(time), last - 1), rest = time - t;
      const from = places(t), to = places(t + 1), most = between(reach[t], reach[t + 1], rest), tiers = Math.ceil(count / ROW), cell = Math.min((2 * room[0]) / ROW, (2 * room[1]) / tiers), size = between(cell * 0.86, Math.max(Math.min(wide, high - top) / 27, 13), open);
      const space = spaceOf(sheet, middle), { flat: front } = space, shown = [], sharp = size * space.size ** 0.55;
      const [then, soon] = front ? [] : [straysAt(t), straysAt(t + 1)], near = new Set(run && open > 0.9 ? run.near.map(({ n }) => n) : []);
      sheet.clear();
      if (!front) cage(sheet, space, [{ ends: [-room[0], room[0]], marks: [] }, { ends: [-room[1], room[1]], marks: [] }, { ends: [0, 1], marks: [[0, "0"], [0.5, "0.5"], [1, "1"]] }]);
      pen.imageSmoothingEnabled = true;
      const put = ([x, y], height) => space.at((x / most) * room[0], (y / most) * room[1], front ? 0 : open * height);
      for (let n = 0; n < count; n++) {
        const x = (between(from[2 * n], to[2 * n], rest) / most) * room[0], y = (-between(from[2 * n + 1], to[2 * n + 1], rest) / most) * room[1];
        const sx = ((n % ROW) - (ROW - 1) / 2) * cell, sy = (Math.floor(n / ROW) - (tiers - 1) / 2) * cell;
        shown.push([n, ...space.at(between(sx, x, open), -between(sy, y, open), front ? 0 : open * between(then[n], soon[n], rest))]);
      }
      spots = shown.slice();
      // What is nearer lies over the rest.
      if (!front) shown.sort((a, b) => a[3] - b[3]);
      // While one of them is looked at, the others step back.
      pen.globalAlpha = near.size ? 0.42 : 1;
      for (const [n, x, y] of shown) if (!near.has(n)) shape(pen, n, x, y, sharp);
      pen.globalAlpha = 1;
      if (near.size) {
        const here = whereabouts(time, moved), high = front ? 0 : between(around(t, ...here, run.what, picked), around(t + 1, ...here, run.what, picked), rest), [x, y] = put(here, high);
        run.near.forEach(({ n }, i) => {
          const [, a, b] = spots[n];
          pen.strokeStyle = ink("--ink", method === "umap" && lit === "ties" ? 0.15 + 0.85 * run.ties[i] : lit === "near" && i ? 0.2 : 0.75); pen.lineWidth = lit === "near" && !i ? 2.6 : 1.2;
          pen.beginPath(); pen.moveTo(x, y); pen.lineTo(a, b); pen.stroke();
        });
        for (const { n } of run.near) { const [, a, b] = spots[n]; pen.fillStyle = ink("--stage", 0.8); sheet.dot(a, b, sharp * 0.62); shape(pen, n, a, b, sharp * 1.15); }
        // Its picture stands beside its place, so that the lines to its neighbours can be seen.
        const mine = Math.max(sharp * 1.25, 32), [a, b] = beside(x, y, mine, [0, top, wide, high]);
        line(pen, [[x, y], [a, b]], ink("--ink"), 1.2, [2, 3]);
        pen.fillStyle = ink("--ink"); sheet.dot(x, y, 4.5);
        pen.fillStyle = ink("--stage"); pen.fillRect(a - mine / 2 - 2, b - mine / 2 - 2, mine + 4, mine + 4);
        pen.strokeStyle = ink("--ink"); pen.lineWidth = 1.4; pen.strokeRect(a - mine / 2 - 2, b - mine / 2 - 2, mine + 4, mine + 4);
        pen.imageSmoothingEnabled = false;
        pen.drawImage(own, a - mine / 2, b - mine / 2, mine, mine);
        pen.imageSmoothingEnabled = true;
      }
      if (over >= 0 && spots[over]) closeUp(pen, over, spots[over][1], spots[over][2]);
      const where = open < 0.5 ? `${count} digits, 64 pixels each` : moved ? `UMAP, step ${steps[Math.round(time)]}` : "PCA, the two main directions";
      told = !run || open < 0.5 ? where : k === 1 ? `The nearest is ${named(run.what)}` : `${run.many} of ${k} nearest are ${named(run.what)}`;
      pad.draw();
    },
    course: () => (method === "pca" ? {} : { what: "how often a near neighbour is another digit", rows: [(part) => kept.apart[Math.round(movedAt(part) * last)]] }),
    told: () => told,

    get knobs() {
      return [{ name: "near", label: "Nearest neighbours k", low: 1, high: MOST, whole: true, value: k }, ...(row ? [{ name: `pixel-${pixel}`, label: `Pixel x${small(pixel + 1)}`, low: 0, high: FULL, whole: true, value: row[pixel] }] : [])];
    },
    set(name, value) {
      if (name === "near") k = value;
      else { row = row.slice(); row[pixel] = value; picked = -1; strokes = []; }
      again();
    },
    effects: "for k the share of the 500 digits that the vote of their k nearest names wrongly, for a pixel the distance to the nearest digit",
    effect(name, value) {
      if (name === "near") return kept.wrong[value - 1];
      const other = row.slice();
      other[pixel] = value;
      return nearest(other, rows, 1, picked)[0].d;
    },
    sum(part) {
      const moved = method === "pca" ? 0 : movedAt(part), step = Math.round(moved * last);
      if (!run) return [{ key: "apart", text: `Of the five nearest on the ${moved ? "map" : "plane"}, another digit`, value: `${fixed(100 * kept.apart[step], 1)} %`, words: true }];
      const [{ n, d }] = run.near, nearby = { key: "near", text: "d₁ = √Σ (x − x₁)²", numbers: `in 64 pixels to row ${n + 1}, ${named(digit[n])}. All: ${run.near.slice(0, 5).map((one) => fixed(one.d)).join(", ")}${k > 5 ? ", …" : ""}`, value: fixed(d, 3) };
      if (!moved) {
        const { terms, sum } = run.z[0], order = Array.from(terms.keys()).sort((a, b) => Math.abs(terms[b]) - Math.abs(terms[a])).slice(0, TERMS), rest = sum - order.reduce((all, j) => all + terms[j], 0);
        return [
          ...order.map((j) => ({ key: `pixel-${j}`, text: `p${small(1)},${small(j + 1)} (x${small(j + 1)} − x̄${small(j + 1)})`, numbers: `${fixed(ways[0][j], 3)} · (${fixed(row[j] / FULL, 3)} − ${fixed(mean[j], 3)})`, value: fixed(terms[j], 3) })),
          { key: "z1", text: "z₁ = Σᵢ p₁ᵢ (xᵢ − x̄ᵢ)", numbers: `${order.map((j) => fixed(terms[j], 3)).join(" + ")} + ${fixed(rest, 3)} of the other ${PIXELS - TERMS}`, value: fixed(sum, 3) },
          { key: "z2", text: "z₂ = Σᵢ p₂ᵢ (xᵢ − x̄ᵢ)", value: fixed(run.z[1].sum, 3) }, nearby,
        ];
      }
      const now = places(step);
      if (picked >= 0) {
        const mine = around(step, now[2 * picked], now[2 * picked + 1], digit[picked], picked);
        return [nearby, { key: "y1", text: "y₁", numbers: `found by UMAP, step ${steps[step]}`, value: fixed(now[2 * picked], 3) }, { key: "y2", text: "y₂", value: fixed(now[2 * picked + 1], 3) }, { key: "apart", text: "Of the five nearest on the map, another digit", value: `${Math.round(5 * mine)} of 5`, words: true }];
      }
      const place = placed(step), sumOf = (axis) => `(${run.near.slice(0, 3).map((one, i) => `${fixed(run.ties[i])} · ${fixed(now[2 * one.n + axis])}`).join(" + ")}${k > 3 ? " + …" : ""}) / ${fixed(run.all)}`;
      return [nearby,
        { key: "ties", text: run.width ? "wᵢ = exp(−(dᵢ − d₁) / σ)" : "wᵢ = 1", numbers: `${run.width ? `σ = ${fixed(run.width, 3)}: ` : ""}${run.ties.slice(0, 5).map((v) => fixed(v)).join(", ")}${k > 5 ? ", …" : ""}`, value: `Σ ${fixed(run.all)}` },
        { key: "y1", text: "y₁ = Σᵢ wᵢ yᵢ₁ / Σᵢ wᵢ", numbers: sumOf(0), value: fixed(place[0], 3) }, { key: "y2", text: "y₂ = Σᵢ wᵢ yᵢ₂ / Σᵢ wᵢ", numbers: sumOf(1), value: fixed(place[1], 3) },
      ];
    },
    lit(key) { lit = key; redraw(); },
    chart() {
      if (method === "pca") return null;
      return { title: "Neighbours of another digit", across: "Recorded moment of UMAP", lines: [
        { name: "All 500", color: "--run-1", values: kept.apart }, ...(run ? [{ name: picked >= 0 ? "This one" : "Yours", color: "--run-2", values: traceOf(run) }] : []), ...(run && before ? [{ name: "Before", color: "--run-2", values: before, before: true }] : []),
      ] };
    },
    over(x, y) { const now = x === null ? -1 : at(x, y); if (now !== over) { over = now; redraw(); } },
    click(x, y) {
      const found = at(x, y);
      if (found < 0 && !row) return;
      before = found >= 0 && run ? traceOf(run) : null;
      picked = found; strokes = []; row = found >= 0 ? rowOf(found) : null;
      follow();
      renew();
    },
    state: () => ({ strokes, row: row && Array.from(row), picked, pixel, k }),
    restore(was) { ({ strokes, picked, pixel, k } = was); row = was.row && Float32Array.from(was.row); before = null; follow(); },
  };
  return show;
}
