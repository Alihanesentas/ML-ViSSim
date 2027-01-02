// A comparison on rows that no model has seen: the rows with what every model has learned on this fold, and below them the errors on all folds.
// A row can be dragged, and all of it is calculated again at once, with the rules of the lab: see live/rivals.js.
import { short } from "../../core/format.js";
import { cutsOf, folded, judge, NOISE, partsOf, RIVALS, truth } from "../live/rivals.js";
import { axes, flat, gentle, ink, inside, line } from "../picture.js";

const REACH = 3.1, DEGREES = 12, FIRST = { noise: NOISE, degree: 8, near: 5 };
const LEAST = 0.1, MOST = 2.5; // the ends of the scale for the errors, which follows the powers of ten
const TONES = { own: "--way-2", polynomial: "--run-1", neighbours: "--run-3", tree: "--run-4", linear: "--violet", guess: "--soft" };
const NAMES = { own: () => "a sin(b x)", polynomial: ({ degree }) => `Polynomial, degree ${degree}`, neighbours: ({ near }) => (near === 1 ? "Nearest neighbour" : `${near} nearest neighbours`), tree: () => "Decision tree", linear: () => "Linear regression", guess: () => "Mean (baseline)" };
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const clamp = (v, low, high) => Math.min(Math.max(v, low), high);

export const hold = { up: null };

export default async function rivals({ frame, data, chosen, redraw, renew, view }) {
  const [sine, { orders }] = await Promise.all([data("sine"), data("rivals")]), sheet = flat(frame, redraw, view);
  // All rows but those that are held back for the test at the very end. Of every row: its x, how far noise and a hand have moved it.
  const known = sine.x.flatMap((x, k) => (sine.parts[k] === "h" ? [] : [{ x, noise: sine.y.clean[k] - truth(x), by: 0 }]));
  const folds = 5, share = 1 / (folds - 1);
  let rows = known, given = { ...FIRST }, count = Number(chosen() ?? known.length), model = 0, row = -1, picked = null, seen = null, lit = null, last = 0, fold = 0, room = null, boxes = null;
  let cuts, found, against, curve, part;

  const placesOf = (noise) => { const some = rows.slice(0, count); return [some.map(({ x }) => x), some.map((one) => truth(one.x) + (one.noise * noise) / NOISE + one.by)]; };
  function again() {
    const [x, y] = placesOf(given.noise), old = part;
    part = partsOf(orders[count], folds);
    cuts = cutsOf(x, y, part, folds);
    found = RIVALS.map((rival) => folded(rival, cuts, given)).map((one) => ({ ...one, mean: mean(one.errors), learned: mean(one.trained) }));
    against = found.map(({ errors }, k) => (k ? judge(found[0].errors, errors, share, RIVALS.length - 1) : null));
    const polynomial = RIVALS[1];
    curve = Array.from({ length: DEGREES }, (_, k) => { const one = folded(polynomial, cuts, { degree: k + 1 }); return [mean(one.trained), mean(one.errors)]; });
    if (old?.length !== part.length) { row = -1; picked = null; }
  }
  again();

  const now = () => seen ?? picked ?? { model, fold }, labelOf = (k) => NAMES[RIVALS[k].name](given), toneOf = (k) => TONES[RIVALS[k].name];
  const verdict = ({ low, high }) => (low > 0 ? "higher error" : high < 0 ? "lower error" : "no clear difference");
  /** The row whose miss is told: the chosen one if this fold holds it back, or else the one that is furthest off. */
  function told(k, at) {
    const [x, y] = placesOf(given.noise), fit = found[k].fits[at], off = (n) => fit(x[n]) - y[n], held = [...part.keys()].filter((n) => part[n] === at);
    const n = part[row] === at ? row : held.reduce((a, b) => (Math.abs(off(b)) > Math.abs(off(a)) ? b : a));
    return { n, x: x[n], y: y[n], p: fit(x[n]), off: off(n), sum: held.reduce((all, one) => all + off(one) ** 2, 0), held: held.length };
  }

  // ---- The picture

  /** A closed frame as around every chart of the lab, with ticks that point inwards and numbers outside it. */
  function framed({ left, top, right, bottom }, across, up, names) {
    const { pen } = sheet, style = getComputedStyle(sheet.canvas);
    pen.lineWidth = 1; pen.strokeStyle = ink("--soft", 0.75);
    pen.beginPath();
    pen.rect(Math.round(left) + 0.5, Math.round(top) + 0.5, Math.round(right - left) - 1, Math.round(bottom - top) - 1);
    for (const [x, word] of across) for (const [y, way] of [[bottom, -1], [top, 1]]) { pen.moveTo(Math.round(x) + 0.5, y); pen.lineTo(Math.round(x) + 0.5, y + way * (word ? 7 : 4)); }
    for (const [y, word] of up) for (const [x, way] of [[left, 1], [right, -1]]) { pen.moveTo(x, Math.round(y) + 0.5); pen.lineTo(x + way * (word ? 7 : 4), Math.round(y) + 0.5); }
    pen.stroke();
    pen.fillStyle = ink("--soft"); pen.textBaseline = "alphabetic";
    pen.font = `italic 15px ${style.getPropertyValue("--large")}`; pen.textAlign = "right";
    const wide = pen.measureText(names[0]).width;
    pen.fillText(names[0], right, bottom + 17);
    if (names[1]) { pen.textAlign = "left"; pen.fillText(names[1], left - 26, top - 7); }
    pen.font = `12px ${style.fontFamily}`; pen.textAlign = "center";
    for (const [x, word] of across) if (word && x < right - wide - 8) pen.fillText(word, x, bottom + 16);
    pen.textAlign = "right";
    for (const [y, word] of up) if (word) pen.fillText(word, left - 6, y + 4);
  }
  const level = (v) => inside(Math.log(Math.max(v, 1e-9) / LEAST) / Math.log(MOST / LEAST));
  const marks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2].map((v) => [level(v), [0.1, 0.2, 0.5, 1, 2].includes(v) ? String(v) : ""]);

  function drawRows(at, strong) {
    const { pen } = sheet, [x, y] = placesOf(given.noise), { px, py, bold } = room, { model: k, fold: f } = at;
    const pathOf = (fit) => Array.from({ length: 321 }, (_, n) => { const v = -REACH + (2 * REACH * n) / 320; return [px(v), py(clamp(fit(v), -30, 30))]; });
    const order = [5, 4, 3, 2, 1, 0].filter((n) => n !== k);
    for (const n of order) line(pen, pathOf(found[n].fits[f]), ink(toneOf(n), n > 2 ? 0.4 : 0.75), (n ? 1.4 : 2) * bold);
    // How far the chosen model is off at every row that this fold holds back
    const fit = found[k].fits[f], held = [...part.keys()].filter((n) => part[n] === f), tone = ink(toneOf(k), strong === "rmse" ? 1 : 0.8);
    pen.strokeStyle = tone; pen.lineWidth = strong === "rmse" ? 2.6 : 1.5;
    pen.beginPath();
    for (const n of held) { pen.moveTo(px(x[n]), py(y[n])); pen.lineTo(px(x[n]), py(fit(x[n]))); }
    pen.stroke();
    line(pen, pathOf(fit), ink(toneOf(k)), 3.2 * bold);
    pen.fillStyle = ink("--ink", 0.34);
    for (let n = 0; n < x.length; n++) if (part[n] !== f) sheet.dot(px(x[n]), py(y[n]), 2.9 * bold);
    for (const n of held) { pen.fillStyle = ink("--stage"); sheet.dot(px(x[n]), py(y[n]), 5.4 * bold); pen.fillStyle = ink("--ink"); sheet.dot(px(x[n]), py(y[n]), 4.1 * bold); }
    const { n } = told(k, f);
    if (strong === "r") line(pen, [[px(x[n]), py(y[n])], [px(x[n]), py(fit(x[n]))]], ink("--ink"), 4);
    pen.strokeStyle = ink("--ink"); pen.lineWidth = 1.5; pen.beginPath(); pen.arc(px(x[n]), py(y[n]), 8.5 * bold, 0, 7); pen.stroke();
  }

  function drawErrors(box, time, at, strong, narrow) {
    const { pen } = sheet, { left, top, right, bottom } = box, tall = (bottom - top) / found.length, across = (v) => left + (right - left) * level(v), dots = [];
    const own = across(mean(found[0].errors.slice(0, Math.max(Math.floor(time + 1e-6), 1))));
    framed(box, marks.map(([v, word]) => [left + (right - left) * v, word]), [], ["RMSE"]);
    line(pen, [[own, top + 1], [own, bottom - 1]], ink(TONES.own, 0.6), 1.2, [4, 4]);
    pen.textBaseline = "middle";
    found.forEach(({ errors }, k) => {
      const y = top + tall * (k + 0.5), chosenOne = k === at.model, tone = toneOf(k), size = Math.min(tall * 0.3, 11), radius = narrow ? 3.6 : 4.6;
      if (chosenOne) { pen.fillStyle = ink("--ink", 0.07); pen.fillRect(box.from, y - tall / 2, box.to - box.from, tall); }
      pen.font = `${chosenOne ? 600 : 400} ${narrow ? 13 : 15}px Barlow, sans-serif`; pen.textAlign = "left"; pen.fillStyle = ink("--ink");
      const says = k > 0 && tall > 37 && time >= folds - 1e-6, side = box.from + (narrow ? 15 : 20);
      pen.fillText(labelOf(k), side, says ? y - 7 : y, left - box.from - 22);
      if (says) { pen.font = "400 13px Barlow, sans-serif"; pen.fillStyle = ink("--soft"); pen.fillText(verdict(against[k]), side, y + 10); }
      pen.fillStyle = ink(tone); pen.fillRect(box.from + 2, y - 1.5, narrow ? 9 : 12, 3);
      const shown = errors.slice(0, Math.ceil(time - 1e-6)), middle = mean(shown.length ? shown : errors.slice(0, 1));
      if (k && time >= folds - 1e-6) {
        // Where the mean of this model would be for every difference that the interval allows
        const base = found[0].mean, { low, high } = against[k], [a, b] = [across(Math.max(base + low, LEAST)), across(base + high)];
        pen.strokeStyle = ink(tone, strong === "interval" && chosenOne ? 1 : 0.6); pen.lineWidth = strong === "interval" && chosenOne ? 3 : 1.5;
        pen.beginPath(); pen.moveTo(a, y); pen.lineTo(b, y);
        // An end that lies beyond the scale has no mark.
        for (const [v, x] of [[base + low, a], [base + high, b]]) if (v >= LEAST && v <= MOST) { pen.moveTo(x, y - size * 0.6); pen.lineTo(x, y + size * 0.6); }
        pen.stroke();
      }
      if (k && narrow && time >= folds - 1e-6) {
        // Here the names have no second line, so a short word stands beside the interval.
        const { low, high } = against[k], word = low > 0 ? "higher" : high < 0 ? "lower" : "unclear", end = across(found[0].mean + high) + 7;
        pen.font = "400 12px Barlow, sans-serif"; pen.fillStyle = ink("--soft");
        const aside = end + pen.measureText(word).width > right - 4;
        pen.textAlign = aside ? "right" : "left"; pen.fillText(word, aside ? across(Math.max(found[0].mean + low, LEAST)) - 7 : end, y);
      }
      shown.forEach((v, n) => {
        const come = n < shown.length - 1 || time >= folds ? 1 : gentle((time - n) * 2), x = left + (right - left) * level(v) * come, mine = chosenOne && n === at.fold;
        pen.fillStyle = ink(tone, (n === at.fold ? 1 : 0.62) * come); sheet.dot(x, y, radius + (n === at.fold ? 1 : 0));
        if (mine) { pen.strokeStyle = ink("--ink"); pen.lineWidth = 1.8; pen.beginPath(); pen.arc(x, y, radius + 3.6, 0, 7); pen.stroke(); }
        dots.push({ x, y, model: k, fold: n });
      });
      pen.fillStyle = ink("--ink"); pen.fillRect(across(middle) - (strong === "mean" && chosenOne ? 2 : 1.25), y - size, strong === "mean" && chosenOne ? 4 : 2.5, 2 * size);
      pen.font = `500 ${narrow ? 13 : 15}px Barlow, sans-serif`; pen.textAlign = "right"; pen.fillText(middle < 100 ? middle.toFixed(3) : short(middle, 3), right + 50, y);
    });
    pen.textBaseline = "alphabetic";
    return { ...box, tall, dots };
  }

  function drawDegrees(box) {
    const { pen } = sheet, { left, top, right, bottom } = box, across = (d) => left + 8 + ((right - left - 16) * (d - 1)) / (DEGREES - 1), up = (v) => bottom - (bottom - top) * level(v);
    line(pen, [[across(given.degree), top], [across(given.degree), bottom]], ink("--ink", 0.55), 1);
    for (const [which, tone, dash] of [[0, "--soft", [5, 4]], [1, "--run-1", []]]) {
      line(pen, curve.map((one, k) => [across(k + 1), up(one[which])]), ink(tone), 2, dash);
      pen.fillStyle = ink(tone); sheet.dot(across(given.degree), up(curve[given.degree - 1][which]), 4.2);
    }
    framed(box, Array.from({ length: DEGREES }, (_, k) => [across(k + 1), k % 2 ? "" : String(k + 1)]), marks.map(([v, word]) => [bottom - (bottom - top) * v, word]), ["degree", "RMSE"]);
    pen.font = "13px Barlow, sans-serif"; pen.textAlign = "right";
    pen.fillStyle = ink("--run-1"); pen.fillText("held-out rows", right - 10, top + 19);
    pen.fillStyle = ink("--soft"); pen.fillText("learned rows", right - 10, top + 36);
    return { ...box, degreeAt: (x) => clamp(Math.round(1 + ((x - left - 8) * (DEGREES - 1)) / (right - left - 16)), 1, DEGREES) };
  }

  const dotAt = (x, y, near) => boxes?.errors.dots.reduce((best, one) => { const far = Math.hypot(one.x - x, one.y - y); return far < best[1] ? [one, far] : best; }, [null, near])[0];
  const modelAt = (x, y) => { const { from, to, top, bottom, tall } = boxes.errors; return x >= from && x <= to && y >= top && y < bottom ? Math.floor((y - top) / tall) : -1; };
  const inDegrees = (x, y) => { const box = boxes?.degrees; return box && x >= box.left - 4 && x <= box.right + 4 && y >= box.top && y <= box.bottom; };
  function rowAt(x, y, near) {
    if (!room || x < room.left || x > room.right || y < room.top || y > room.bottom) return -1;
    const [xs, ys] = placesOf(given.noise);
    return xs.reduce((best, v, n) => { const far = Math.hypot(room.px(v) - x, room.py(ys[n]) - y); return far < best[1] ? [n, far] : best; }, [-1, near])[0];
  }
  const setDegree = (degree) => { if (degree === given.degree) return; given = { ...given, degree }; model = 1; picked = null; again(); renew(); };

  return {
    seconds: 6.5, steps: folds, hint: "Drag a row, or point at an error.",
    get knobs() {
      return [
        { name: "degree", label: "Degree of the polynomial", low: 1, high: DEGREES, whole: true, value: given.degree },
        { name: "near", label: "Neighbours k", low: 1, high: 30, whole: true, value: given.near },
        { name: "noise", label: "Noise σ of the rows", low: 0, high: 1, value: given.noise },
      ];
    },
    set(name, value) { given = { ...given, [name]: value }; if (name !== "noise") { model = name === "degree" ? 1 : 2; picked = null; } again(); },
    effects: "the mean error on the rows held back",
    effect(name, value) {
      if (name === "degree") return curve[value - 1][1];
      const some = name === "noise" ? cutsOf(...placesOf(value), part, folds) : cuts;
      return mean(folded(RIVALS[name === "noise" ? 0 : 2], some, { ...given, [name]: value }).errors);
    },
    choose(value) { count = Number(value); picked = null; row = -1; again(); },
    at(time) {
      if (time !== last) { last = time; picked = null; }
      const passed = time * folds;
      fold = clamp(Math.ceil(passed - 1e-6) - 1, 0, folds - 1);
      sheet.clear();
      const { pen, wide, high, top } = sheet, narrow = wide < 620, at = now(), strong = lit;
      // Below the rows: the errors of all folds, and beside them, where there is room, the error over the degree.
      const low = narrow ? Math.max(high * 0.4, 128) : clamp(high * 0.4, 190, 330), edge = high - low, both = wide > 860, until = both ? wide * 0.66 : wide, names = narrow ? 158 : 190;
      const tallest = 2.15 + 4 * given.noise;
      room = axes({ ...sheet, high: edge }, { x: [-REACH, REACH], y: [-Math.max(tallest, 3.1), Math.max(tallest, 3.1)], names: ["x", "y"] });
      drawRows(at, strong);
      room.frame();
      const from = narrow ? 10 : 20, errors = { from, to: until - (narrow ? 8 : 14), left: from + names, top: edge + (narrow ? 4 : 10), right: until - (narrow ? 62 : 72), bottom: high - (narrow ? 24 : 32) };
      boxes = { errors: drawErrors(errors, passed, at, strong, narrow) };
      if (both) boxes.degrees = drawDegrees({ left: until + 42, top: edge + 10, right: wide - 28, bottom: high - 32 });
      if (!narrow) {
        pen.font = "13px Barlow, sans-serif"; pen.textAlign = "left"; pen.textBaseline = "middle";
        const y = room.bottom - 16, x = room.left + 14;
        pen.fillStyle = ink("--ink"); sheet.dot(x, y, 4.1); pen.fillText("held back", x + 10, y);
        pen.fillStyle = ink("--ink", 0.34); sheet.dot(x + 86, y, 2.9); pen.fillStyle = ink("--soft"); pen.fillText("learned from", x + 95, y);
        pen.textBaseline = "alphabetic";
      }
    },
    course: () => ({ what: `the error of ${labelOf(model)} on every fold`, rows: [(time) => found[model].errors[clamp(Math.ceil(time * folds - 1e-6) - 1, 0, folds - 1)]] }),
    told() { const at = now(); return `Fold ${at.fold + 1} of ${folds}, ${cuts[at.fold].newX.length} of ${count} rows held back`; },

    // ---- The calculation: one miss, the error of its fold, and whether the difference to the formula is more than luck
    sum() {
      const { model: k, fold: f } = now(), { errors } = found[k], miss = told(k, f), n = (v) => (v < 0 ? `(${short(v, 4)})` : short(v, 4)), other = k || found.reduce((best, one, m) => (m && one.mean < found[best].mean ? m : best), 1), is = against[other];
      return [
        { key: "r", text: "r = p − y", numbers: `${short(miss.p, 4)} − ${n(miss.y)}, ${labelOf(k)} at x = ${short(miss.x, 3)}`, value: miss.off },
        { key: "rmse", text: "e = √mean(r²)", numbers: `√(${short(miss.sum, 4)} / ${miss.held}), the rows of fold ${f + 1}`, value: errors[f] },
        { key: "mean", text: "ē = mean(e)", numbers: `(${errors.map((v) => short(v, 4)).join(" + ")}) / ${folds}`, value: found[k].mean },
        { key: "mean", text: "d = ē − ē of a sin(b x)", numbers: `${short(found[other].mean, 4)} − ${short(found[0].mean, 4)}, ${labelOf(other)}`, value: is.mean },
        { key: "interval", text: "d ± t · s · √(1/K + n₂/n₁)", numbers: `${n(is.mean)} ± ${short(is.likely, 4)} · ${short(Math.sqrt(is.spread), 4)} · √(1/${folds} + 1/${folds - 1}): ${verdict(is)}`, value: `${short(is.low, 3)} … ${short(is.high, 3)}` },
      ];
    },
    lit(key) { lit = key; redraw(); },

    // ---- The hand
    grab(x, y, near) {
      if (inDegrees(x, y)) return { move: (a) => setDegree(boxes.degrees.degreeAt(a)), drop() {} };
      const k = rowAt(x, y, near);
      return k < 0 ? null : {
        move(a, b) {
          const to = room.place(a, b), { noise } = rows[k];
          if (!to) return;
          const [low, high] = room.range.y, at = clamp(to[0], -REACH, REACH), y = clamp(to[1], low, high);
          rows = rows.with(k, { x: at, noise, by: y - truth(at) - (noise * given.noise) / NOISE });
          row = k;
          again();
          renew();
        },
        drop() {},
      };
    },
    click(x, y) {
      if (inDegrees(x, y)) return setDegree(boxes.degrees.degreeAt(x));
      const dot = dotAt(x, y, 14), k = rowAt(x, y, 16);
      if (dot) { picked = { model: dot.model, fold: dot.fold }; model = dot.model; return renew(); }
      if (k >= 0) { row = k; picked = { model, fold: part[k] }; return renew(); }
      const line = modelAt(x, y);
      if (line >= 0) { model = line; picked = null; renew(); }
    },
    over(x, y) {
      const dot = x === null ? null : dotAt(x, y, 12), next = dot && { model: dot.model, fold: dot.fold };
      if (next?.model === seen?.model && next?.fold === seen?.fold) return;
      seen = next;
      renew();
    },
    state: () => ({ given, moved: rows.flatMap((one, k) => (one === known[k] ? [] : [[k, one]])), model }),
    restore(kept) { given = { ...kept.given }; rows = known.map((one, k) => kept.moved.find(([n]) => n === k)?.[1] ?? one); model = kept.model; picked = null; again(); },
  };
}
