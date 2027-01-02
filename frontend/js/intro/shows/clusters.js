// The same points for three methods that look for groups, step by step. Points and centres can be dragged, and the groups follow at once.
import { short } from "../../core/format.js";
import { agreement, away, density, distances, means, mixture, NARROWEST, ready } from "../live/clusters.js";
import { axes, between, field, flat, GROUPS, hills, ink, inside, over, rgb } from "../picture.js";

const REACH = 1.72, FAR = 2.4; // FAR is the squared distance that is as high as the picture goes
const HEIGHTS = { means: "Height: squared distance to the nearest centre", mixture: "Height: density of the mixture", density: "Height: points within the radius" };
const CHOSEN = 417; // a point between two centres
const SAME = 400; // ms in which one change after the other counts as the same one
const below = (k) => [...String(k)].map((digit) => "₀₁₂₃₄₅₆₇₈₉"[digit]).join("");
const colorOf = (group) => GROUPS[group % GROUPS.length];
const many = (count, one) => `${count} ${one}${count === 1 ? "" : "s"}`;
const exact = (v, digits = 3) => v.toFixed(digits).replace("-", "−"), signed = (v, digits) => (v < 0 ? `(${exact(v, digits)})` : exact(v, digits));

export const hold = { up: "z", height: HEIGHTS.density };

export default async function clusters({ frame, data, chosen, redraw, renew, view }) {
  const all = await data("clusters"), sheet = flat(frame, redraw, view), upTo = (count) => Array.from({ length: count }, (_, k) => k);
  let method = chosen(), x = Float64Array.from(all.points.flat()), made = [...all.made], starts = all.starts.flat(), groups = 4, { near, enough } = all.density;
  let picked = CHOSEN, touched = false, lit = null, room = null, hand = null, shown = 1, told = "", highest = 0, before = null, changed = 0, version = 0, known = {};
  const count = () => x.length / 2, pair = (n) => [x[2 * n], x[2 * n + 1]], last = () => (method === "density" ? run.events.length : run.frames.length - 1);
  let far = distances(x), run = calculated(), scores = scoresOf(run);

  // ---- The run

  function calculated(other = {}) {
    const now = { groups, near, enough, ...other };
    return method === "density" ? density(x, now.near, now.enough, far) : { means, mixture }[method](x, starts.slice(0, 2 * now.groups));
  }
  /** One number for every step, low when it is good. */
  function scoresOf({ frames, events }) {
    if (method === "means") return frames.map(({ score }) => score);
    if (method === "mixture") return frames.map(({ score }) => -score);
    let left = count();
    return [left, ...events.map(([, , group]) => (left -= group >= 0))];
  }
  function fresh() { run = calculated(); scores = scoresOf(run); highest = 0; version++; }
  /** Calculates it again. The run before stays in the chart until the next change begins. */
  function again() {
    const now = performance.now();
    if (now - changed > SAME) before = scores;
    changed = now;
    fresh();
  }
  const scoreAt = (part) => { const time = part * last(), k = Math.max(Math.min(Math.floor(time), last() - 1), 0); return between(scores[k], scores[k + 1] ?? scores[k], time - k); };
  const mixed = (a, b, rest) => a.map((v, k) => between(v, b[k], rest));
  /** The centres or Gaussians of a moment, and the group of every point, which changes when the centres have arrived. */
  function stateAt(part) {
    const time = part * last(), k = Math.max(Math.min(Math.floor(time), last() - 1), 0), rest = time - k, a = run.frames[k], b = run.frames[k + 1] ?? a;
    const now = { centres: mixed(a.centres, b.centres, rest), labels: (rest < 0.5 ? a : b).labels };
    return method === "means" ? now : { ...now, shares: mixed(a.shares, b.shares, rest), spreads: mixed(a.spreads, b.spreads, rest) };
  }
  /** The groups after so many points, and how many that are. */
  function reachedAt(part) {
    const labels = new Int16Array(count()).fill(-1), done = Math.round(part * last());
    for (let n = 0; n < done; n++) labels[run.events[n][0]] = run.events[n][2];
    return [labels, done, labels.reduce((sum, group) => sum + (group < 0), 0)];
  }
  /** Who holds a centre sees the start of the run with it. */
  const moment = (part) => (hand === "centre" ? 0 : part);

  // ---- What belongs to the chosen point

  /** Its squared distance to every centre, the nearest first. */
  const toCentres = (centres) => { const [a, b] = pair(picked); return upTo(centres.length / 2).map((k) => ({ k, d: (a - centres[2 * k]) ** 2 + (b - centres[2 * k + 1]) ** 2 })).sort((one, other) => one.d - other.d); };
  /** Share times density of every Gaussian at its place, the largest first. */
  const toGaussians = (now) => { const at = pair(picked); return ready(now).map((one, k) => { const d = away(one, ...at); return { k, one, d, much: Math.exp(one.lead - d / 2) }; }).sort((one, other) => other.much - one.much || one.d - other.d); };
  const fromPicked = (n) => far[picked * count() + n];
  /** The nearest core point. It makes a point belong to a group that is no core point itself. */
  const coreBeside = () => upTo(count()).reduce((best, n) => (n !== picked && run.counts[n] >= enough && (best < 0 || fromPicked(n) < fromPicked(best)) ? n : best), -1);

  // ---- Drawing

  const { pen } = sheet;
  const ring = (a, b, radius, color, width = 1.5) => { pen.strokeStyle = color; pen.lineWidth = width; pen.beginPath(); pen.arc(a, b, radius, 0, 7); pen.stroke(); };
  const stroke = (a, b, c, d, color, width) => { pen.strokeStyle = color; pen.lineWidth = width; pen.beginPath(); pen.moveTo(a, b); pen.lineTo(c, d); pen.stroke(); };
  /** A centre with its number, as the calculation calls it. */
  function centre(a, b, k, radius) {
    pen.fillStyle = ink(colorOf(k)); pen.strokeStyle = ink("--stage"); pen.lineWidth = 3;
    pen.beginPath(); pen.arc(a, b, radius, 0, 7); pen.fill(); pen.stroke();
    ring(a, b, radius + 2, ink("--ink"), lit === `c${k}` ? 4 : 2);
    pen.fillStyle = ink("--stage"); pen.font = `600 12px ${getComputedStyle(sheet.canvas).fontFamily}`; pen.textAlign = "center"; pen.textBaseline = "middle";
    pen.fillText(k + 1, a, b + 0.5);
  }
  /** The way of every centre from its start until now. The start is a ring that can be dragged as well. */
  function ways(centres, part) {
    const { px, py } = room, done = Math.floor(part * last());
    for (let k = 0; k < groups; k++) {
      pen.strokeStyle = ink(colorOf(k), 0.85); pen.lineWidth = 1.6; pen.beginPath();
      for (let n = 0; n <= done; n++) { const at = run.frames[n].centres; pen[n ? "lineTo" : "moveTo"](px(at[2 * k]), py(at[2 * k + 1])); }
      pen.lineTo(px(centres[2 * k]), py(centres[2 * k + 1])); pen.stroke();
      if (part > 0) ring(px(starts[2 * k]), py(starts[2 * k + 1]), 5, ink(colorOf(k)), 2);
    }
  }
  function points(labels, sizeOf) {
    const { px, py, bold } = room, lost = lit === "left", own = lit === "mean" ? labels[picked] : -1;
    for (let n = 0; n < count(); n++) {
      const out = labels[n] < 0;
      pen.fillStyle = out ? ink("--soft", lost ? 1 : 0.55) : ink(colorOf(labels[n]), lost || (own >= 0 && labels[n] !== own) ? 0.3 : 1);
      sheet.dot(px(x[2 * n]), py(x[2 * n + 1]), (sizeOf ? sizeOf(n) : out && lost ? 5 : 3.6) * bold);
    }
    if (touched || lit) ring(...here(), 8 * bold, ink("--ink"), 1.8);
  }
  const here = () => { const [a, b] = pair(picked); return [room.px(a), room.py(b)]; };
  /** The same field as hills: as high as `tellOf` says, in the colour of its owner. */
  function risen(tellOf, marks) {
    const stage = rgb("--stage"), tones = upTo(groups).map((k) => rgb(colorOf(k)));
    const dots = upTo(count()).map((n) => {
      const [a, b] = pair(n);
      return { x: a, y: b, draw() { const [owner, height] = tellOf(a, b), [c, d] = room.at(a, b, height); pen.fillStyle = ink(colorOf(owner)); sheet.dot(c, d - 2, 3.4 * room.bold); if (touched && n === picked) ring(c, d - 2, 8 * room.bold, ink("--ink"), 1.8); } };
    });
    hills(sheet, room, sheet.wide > 620 ? [64, 50] : [40, 36], (a, b) => { const [owner, height] = tellOf(a, b); return [height, over(tones[owner], stage, 0.22 + 0.5 * height)]; }, dots.concat(marks));
  }
  const draw = {
    means(part) {
      const { centres, labels } = stateAt(part), { px, py } = room;
      let owner = 0, least = 0; // of the place that was asked for last, so that a field of many places needs no lists
      const ask = (a, b) => { least = Infinity; for (let k = 0; k < centres.length; k += 2) { const u = a - centres[k], v = b - centres[k + 1], d = u * u + v * v; if (d < least) { least = d; owner = k / 2; } } };
      if (!room.flat) return risen((a, b) => { ask(a, b); return [owner, inside(least / FAR)]; }, upTo(groups).map((k) => { const [a, b] = [centres[2 * k], centres[2 * k + 1]]; return { x: a, y: b, draw() { const [c, d] = room.at(a, b, 0); centre(c, d, k, 9); } }; }));
      const tones = upTo(groups).map((k) => rgb(colorOf(k)));
      field(sheet, { middle: room.middle, scale: room.scale, step: 4, soft: true }, (a, b, to, at) => { ask(a, b); const tone = tones[owner]; to[at] = tone[0]; to[at + 1] = tone[1]; to[at + 2] = tone[2]; to[at + 3] = 42; });
      // The distances whose squares are added up
      if (lit === "all") for (let n = 0; n < count(); n++) { const k = labels[n]; stroke(px(x[2 * n]), py(x[2 * n + 1]), px(centres[2 * k]), py(centres[2 * k + 1]), ink(colorOf(k), 0.5), 1); }
      ways(centres, part);
      if (touched || lit) toCentres(centres).forEach(({ k }, place) => {
        const strong = lit ? lit === `c${k}` : !place;
        stroke(...here(), px(centres[2 * k]), py(centres[2 * k + 1]), strong ? ink(colorOf(k)) : ink("--ink", 0.35), strong ? 2.5 : 1);
      });
      points(labels);
      for (let k = 0; k < groups; k++) centre(px(centres[2 * k]), py(centres[2 * k + 1]), k, 10);
    },
    mixture(part) {
      const now = stateAt(part), { centres, spreads, labels } = now, { px, py, scale } = room;
      if (!room.flat) {
        const found = ready(now), tellOf = (a, b, those = found) => { let best = 0, most = -Infinity, sum = 0; those.forEach((one, k) => { const much = one.lead - away(one, a, b) / 2; sum += Math.exp(much); if (much > most) { most = much; best = k; } }); return [best, sum]; };
        // As high as the densest centre of the last step, so that the hills can be seen to grow.
        if (!highest) { const end = ready(run.frames.at(-1)); highest = Math.max(...end.map((one) => tellOf(one.x, one.y, end)[1])); }
        return risen((a, b) => { const [k, much] = tellOf(a, b); return [k, inside(much / highest)]; }, []);
      }
      for (let k = 0; k < groups; k++) {
        const a = spreads[3 * k], b = spreads[3 * k + 1], c = spreads[3 * k + 2], middle = (a + c) / 2, wide = Math.hypot((a - c) / 2, b), angle = Math.atan2(2 * b, a - c) / 2, strong = lit === `c${k}`;
        for (const much of [1, 2]) {
          pen.strokeStyle = ink(colorOf(k), much === 1 || strong ? 0.95 : 0.5); pen.lineWidth = strong ? 3.5 : 2;
          pen.beginPath(); pen.ellipse(px(centres[2 * k]), py(centres[2 * k + 1]), much * scale * Math.sqrt(middle + wide), much * scale * Math.sqrt(Math.max(middle - wide, 0)), -angle, 0, 7);
          pen.fillStyle = ink(colorOf(k), strong ? 0.2 : 0.1); pen.fill(); pen.stroke();
        }
      }
      ways(centres, part);
      if (touched || lit) {
        // A line is as thick as the part of the point that belongs to the Gaussian.
        const found = toGaussians(now), sum = found.reduce((total, { much }) => total + much, 0) || 1;
        for (const { k, much } of found) { const share = much / sum; stroke(...here(), px(centres[2 * k]), py(centres[2 * k + 1]), share > 0.01 ? ink(colorOf(k)) : ink("--ink", 0.3), 0.8 + (lit === "own" ? 7 : 3) * share); }
      }
      // The less likely a point is, the larger it is drawn while the line of the likelihood is pointed at.
      const those = ready(now);
      points(labels, lit === "all" && ((n) => inside(3 - Math.log(those.reduce((sum, one) => sum + Math.exp(one.lead - away(one, ...pair(n)) / 2), 0)) * 1.5, 1.5, 10)));
      for (let k = 0; k < groups; k++) centre(px(centres[2 * k]), py(centres[2 * k + 1]), k, 8);
    },
    density(part) {
      const [labels, done] = reachedAt(part), { px, py, scale, bold } = room, { counts, events } = run, chosenOne = touched || lit;
      if (!room.flat) {
        const most = Math.max(...counts, 1), seen = upTo(count()).map((n) => ({ n, foot: room.at(...pair(n), 0), head: room.at(...pair(n), counts[n] / most) })).sort((a, b) => a.head[2] - b.head[2]);
        for (const { n, foot, head } of seen) {
          const color = (alpha) => (labels[n] < 0 ? ink("--soft", alpha * 0.6) : ink(colorOf(labels[n]), alpha));
          stroke(foot[0], foot[1], head[0], head[1], color(0.35), 1.2);
          pen.fillStyle = color(1); sheet.dot(head[0], head[1], 3.4 * bold);
          if (touched && n === picked) ring(head[0], head[1], 8 * bold, ink("--ink"), 1.8);
        }
        return;
      }
      // Discs of half the radius around the core points: two of them touch as soon as they are neighbours, so the areas melt together when the groups do.
      const wide = (near / 2) * scale;
      for (let group = 0; group < run.groups; group++) {
        pen.beginPath();
        for (let n = 0; n < count(); n++) if (labels[n] === group && counts[n] >= enough) { const a = px(x[2 * n]), b = py(x[2 * n + 1]); pen.moveTo(a + wide, b); pen.arc(a, b, wide, 0, 7); }
        pen.fillStyle = ink(colorOf(group), 0.24); pen.fill();
      }
      if (chosenOne) for (let n = 0; n < count(); n++) if (fromPicked(n) <= near) stroke(...here(), px(x[2 * n]), py(x[2 * n + 1]), ink("--ink", lit === "near" ? 0.9 : 0.45), lit === "near" ? 1.6 : 1);
      points(labels);
      // The circle in which a point looks for its neighbours, for those reached last.
      events.slice(Math.max(done - 14, 0), part === 1 ? 0 : done).forEach(([point, , group], n, list) => ring(px(x[2 * point]), py(x[2 * point + 1]), near * scale, ink(colorOf(Math.max(group, 0)), inside((n + 1) / list.length))));
      if (!chosenOne) return;
      ring(...here(), near * scale, ink("--ink"), lit === "near" || lit === "own" ? 3 : 1.5);
      const from = lit === "from" ? coreBeside() : -1;
      if (from >= 0) { const at = [px(x[2 * from]), py(x[2 * from + 1])]; stroke(...here(), ...at, ink("--ink"), 3); ring(...at, 7 * bold, ink("--ink"), 2); }
    },
  };
  const TALL = {
    means: () => ({ name: "d²", marks: [0, 1, 2].map((v) => [v / FAR, v]) }),
    mixture: () => ({ name: "density", marks: [] }),
    density() { const most = Math.max(...run.counts, 1), wide = [1, 2, 5, 10, 20, 50, 100].find((v) => most / v <= 5) ?? 200; return { name: "points", marks: upTo(Math.floor(most / wide) + 1).map((k) => [(k * wide) / most, k * wide]) }; },
  };

  // ---- What the run has come to, and the calculation of a moment for the chosen point

  const says = {
    means(part) {
      const step = Math.round(part * last()), now = run.frames[step], alone = upTo(groups).find((k) => !now.labels.includes(k));
      if (part < 1 && now.did === "join") return `Step ${step}: ${many(now.changed, "point")} changed to a nearer centre`;
      if (part < 1) return now.did === "move" ? `Step ${step}: every centre at the mean of its points` : "Start: every point to its nearest centre";
      if (groups === 1) return `One group: its inertia ${short(now.score)} is the scatter of all points`;
      if (alone !== undefined) return `Centre ${alone + 1} has lost all points and stays where it is`;
      return run.settled ? `Settled after ${last()} steps: inertia ${short(now.score)}` : `Not settled after ${last()} steps`;
    },
    mixture(part) {
      const step = Math.round(part * last()), { score, spreads } = run.frames[step], worth = `log-likelihood ${short(score)} per point`;
      const narrow = upTo(groups).find((k) => { const [a, b, c] = spreads.slice(3 * k, 3 * k + 3); return (a + c) / 2 - Math.hypot((a - c) / 2, b) <= 1.0001 * NARROWEST ** 2; });
      if (part < 1) return `Step ${step} of ${last()}: ${worth}`;
      if (narrow !== undefined) return `Gaussian ${narrow + 1} has shrunk to the least width of ${NARROWEST}`;
      return `${run.settled ? "Settled" : "Not settled"} after ${last()} steps: ${worth}`;
    },
    density(part) {
      const [, done, left] = reachedAt(part);
      if (part < 1) return `${done} of ${count()} points reached`;
      if (!run.groups) return `Nothing is dense enough: all ${count()} points are noise`;
      if (run.groups === 1 && left < count() / 10) return `One group: the radius reaches across every gap`;
      return `${many(run.groups, "group")} found, ${many(left, "point")} left out`;
    },
  };
  const sums = {
    means(part) {
      const { centres, labels } = stateAt(part), [a, b] = pair(picked), own = labels[picked], own2 = (a - centres[2 * own]) ** 2 + (b - centres[2 * own + 1]) ** 2, score = scoreAt(part);
      let size = 0, sx = 0, sy = 0;
      labels.forEach((k, n) => { if (k === own) { size++; sx += x[2 * n]; sy += x[2 * n + 1]; } });
      return [
        ...toCentres(centres).slice(0, 3).map(({ k, d }, place) => ({
          key: `c${k}`, text: `d${below(k + 1)}² = |x − c${below(k + 1)}|²${place ? "" : ", the smallest"}`, numbers: `(${exact(a)} − ${signed(centres[2 * k], 4)})² + (${exact(b)} − ${signed(centres[2 * k + 1], 4)})²`, value: short(d, 3),
        })),
        { key: "mean", text: `c${below(own + 1)} ← mean of its points`, numbers: `(${exact(sx, 2)}, ${exact(sy, 2)}) / ${size}`, value: `${exact(sx / size)}, ${exact(sy / size)}` },
        { key: "all", text: "J = Σ d² to the own centre", numbers: `${short(own2, 3)} of this point + ${short(score - own2)} of the others`, value: score },
      ];
    },
    mixture(part) {
      const now = stateAt(part), found = toGaussians(now), [{ k, one, d, much }] = found, sum = found.reduce((total, other) => total + other.much, 0), [a, b] = pair(picked), u = a - one.x, v = b - one.y, best = below(k + 1);
      return [
        { key: `c${k}`, text: `D${best} = (x − μ${best})ᵀ Σ${best}⁻¹ (x − μ${best})`, numbers: `${short(one.c, 5)} · ${signed(u, 5)}² ${one.b > 0 ? "−" : "+"} ${short(2 * Math.abs(one.b), 5)} · ${signed(u, 5)} · ${signed(v, 5)} + ${short(one.a, 5)} · ${signed(v, 5)}²`, value: short(d, 3) },
        ...found.slice(0, 2).map((other) => ({
          key: `c${other.k}`, text: `g = π exp(−D / 2) / (2π √|Σ|), Gaussian ${other.k + 1}`, numbers: `${short(other.one.share)} · exp(−${short(other.d, 5)} / 2) / (2π · √${short(other.one.det)})`, value: short(other.much, 3),
        })),
        { key: "own", text: `r${best} = g${best} / Σ g`, numbers: `${short(much)} / ${short(sum)}`, value: short(much / sum, 3) },
        { key: "all", text: "L = mean(log Σ g)", numbers: `log ${short(sum)} = ${short(Math.log(sum), 3)} at this point, over ${count()} points`, value: -scoreAt(part) },
      ];
    },
    density(part) {
      const found = run.counts[picked], core = found >= enough, from = coreBeside(), d = from < 0 ? Infinity : fromPicked(from), [labels, done, left] = reachedAt(part), [a, b] = pair(picked);
      const at = run.events.findLastIndex(([point]) => point === picked), [, by] = run.events[at], reached = at < done;
      return [
        { key: "near", text: "n = points with |x − q| ≤ ε", numbers: `within ${short(near, 3)} of (${exact(a)}, ${exact(b)}), itself included`, value: found },
        { key: "from", text: "d to the nearest core point", ...(from < 0 ? { numbers: "there is none", value: "–" } : { numbers: `√((${exact(a)} − ${signed(x[2 * from])})² + (${exact(b)} − ${signed(x[2 * from + 1])})²)`, value: short(d, 3) }) },
        { key: "own", text: core ? "n ≥ minPts" : d <= near ? "n < minPts, but d ≤ ε" : "n < minPts, and d > ε", numbers: core ? `${found} ≥ ${enough}` : `${found} < ${enough}${from < 0 ? "" : `, ${short(d, 3)} ${d <= near ? "≤" : ">"} ${short(near, 3)}`}`, value: core ? "core" : d <= near ? "border" : "noise" },
        { key: "group", text: "Group", words: true, numbers: !reached ? `not reached before step ${at + 1}` : labels[picked] < 0 ? "left out" : by < 0 ? `the first one of it, in step ${at + 1}` : `reached in step ${at + 1} from ${short(fromPicked(by), 3)} away`, value: reached && labels[picked] >= 0 ? labels[picked] + 1 : "none" },
        { key: "left", text: "Points without a group", words: true, numbers: `${count()} − ${count() - left}`, value: left },
      ];
    },
  };

  // ---- The hand

  const WHAT = { means: ["Inertia", "the inertia, the sum of squared distances to the centres"], mixture: ["−L", "the negative log-likelihood per point"], density: ["Left out", "the number of points without a group"] };
  const within = ([a, b]) => [inside(a, ...room.range.x), inside(b, ...room.range.y)].map((v) => Number(v.toFixed(3)));
  /** What lies under the pointer: a centre, the start of one, or a point. */
  function under(a, b, reach) {
    if (!room?.flat) return {};
    const { px, py } = room, nearest = (at, length, most) => { let best = -1, least = most; for (let k = 0; k < length; k++) { const off = Math.hypot(px(at[2 * k]) - a, py(at[2 * k + 1]) - b); if (off < least) { least = off; best = k; } } return best; };
    if (method !== "density") {
      const { centres } = stateAt(moment(shown)), own = nearest(centres, groups, reach + 2), start = own < 0 && shown > 0 ? nearest(starts, groups, reach) : -1;
      if (own >= 0) return { kind: "centre", k: own, centres };
      if (start >= 0) return { kind: "start", k: start };
    }
    const n = nearest(x, count(), Math.min(reach, 16)); // A finger still has to find places between them, to turn the slide.
    return n < 0 ? {} : { kind: "point", k: n };
  }
  const pick = (n) => { picked = n; touched = true; };
  const moved = () => { far = distances(x); again(); };

  view?.tell(HEIGHTS[method]);
  return {
    get seconds() { return hand ? Infinity : 7; }, // The time stands while something is held.
    hint: "Drag a point or a centre, click to add a point.",
    choose(one) { method = one; before = null; fresh(); view?.tell(HEIGHTS[one]); },
    get steps() { return last(); },
    at(part) {
      shown = part;
      sheet.clear();
      room = axes(sheet, { x: REACH, names: ["x₁", "x₂"], tall: TALL[method]() });
      if (!room.flat) room.frame();
      draw[method](moment(part));
      if (room.flat) room.frame();
      told = says[method](moment(part));
    },
    told: () => told,
    course: () => ({ what: WHAT[method][1], rows: [scoreAt] }),

    get knobs() {
      if (method !== "density") return [{ name: "groups", label: "Groups k", low: 1, high: 8, whole: true, value: groups }];
      return [{ name: "near", label: "Radius ε", low: 0.01, high: 0.7, fine: true, value: near }, { name: "enough", label: "Points of a core, minPts", low: 1, high: 30, whole: true, value: enough }];
    },
    set(name, value) {
      if (name === "groups") groups = value; else if (name === "near") near = value; else enough = value;
      again();
    },
    effects: "1 − adjusted Rand index, how far the groups are from those the points were drawn from,",
    effect(name, value) {
      const key = `${version} ${name} ${value}`;
      if (known.key !== key) {
        const { labels, frames } = calculated({ [name]: value }), same = agreement(made, labels ?? frames.at(-1).labels);
        known = { key, value: same === null ? undefined : 1 - same };
      }
      return known.value;
    },
    sum: (part) => sums[method](moment(part)),
    lit(key) { lit = key; redraw(); },
    chart: () => ({ title: WHAT[method][0], lines: [
      ...(before ? [{ name: "Before", color: "--soft", values: before, before: true }] : []),
      { name: WHAT[method][0], color: "--way-2", values: scores },
    ] }),

    grab(a, b, reach) {
      const { kind, k, centres } = under(a, b, reach);
      return kind ? {
        move(c, d) {
          const to = room.place(c, d);
          if (!to) return;
          hand = kind;
          if (kind === "point") {
            pick(k);
            [x[2 * k], x[2 * k + 1]] = within(to);
            made[k] = -1; // It is no longer where it was drawn.
            moved();
            return renew();
          }
          // From its present place a centre begins again. With its first place in the hand one sees how the end changes.
          if (kind === "centre") starts = [...centres, ...starts.slice(2 * groups)];
          starts.splice(2 * k, 2, ...within(to));
          again();
          renew(kind === "centre" ? { from: 0 } : {});
        },
        drop() { hand = null; renew(kind === "centre" ? { from: 0 } : {}); },
      } : null;
    },
    click(a, b) {
      const { kind, k } = under(a, b, 14), to = room?.place(a, b);
      if (kind === "point") pick(k);
      else if (kind || !to || a < room.left || a > room.right || b < room.top || b > room.bottom) return;
      else {
        x = Float64Array.from([...x, ...within(to)]);
        made.push(-1);
        pick(count() - 1);
        moved();
      }
      renew();
    },
    state: () => ({ x: [...x], made, starts, groups, near, enough, picked, touched }),
    restore(kept) {
      before = scores;
      ({ made, starts, groups, near, enough, picked, touched } = kept);
      x = Float64Array.from(kept.x);
      far = distances(x);
      fresh();
    },
  };
}
