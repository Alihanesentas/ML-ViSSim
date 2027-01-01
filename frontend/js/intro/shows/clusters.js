// The same points for three methods that look for groups, step by step.
import { between, field, flat, ink, inside, rgb } from "../picture.js";

const REACH = 1.72, COLORS = ["--run-1", "--run-2", "--run-3", "--run-4"];
const nearest = (centres, x, y) => { let best = 0, least = Infinity; centres.forEach(([a, b], k) => { const far = (x - a) ** 2 + (y - b) ** 2; if (far < least) [best, least] = [k, far]; }); return best; };
const mixed = (a, b, rest) => (Array.isArray(a) ? a.map((one, k) => mixed(one, b[k], rest)) : between(a, b, rest));

/** The logarithm of share times density of every group at a place. */
function likely({ centres, spreads, shares }) {
  const told = centres.map(([cx, cy], k) => {
    const [[a, b], [, c]] = spreads[k], det = a * c - b * b;
    return { cx, cy, a: a / det, b: b / det, c: c / det, lead: Math.log(shares[k]) - 0.5 * Math.log(det) };
  });
  return (x, y) => { let best = 0, most = -Infinity; told.forEach(({ cx, cy, a, b, c, lead }, k) => { const u = x - cx, v = y - cy, much = lead - 0.5 * (c * u * u - 2 * b * u * v + a * v * v); if (much > most) [best, most] = [k, much]; }); return best; };
}

export default async function clusters({ frame, data, mark, redraw }) {
  const all = await data("clusters"), { points } = all, sheet = flat(frame, redraw);
  const ORDER = ["means", "mixture", "density"];
  let method = null, told = "";
  const spread = (scale, owner) => {
    const tones = COLORS.map(rgb);
    return field(sheet, { scale, step: 4, soft: true }, (x, y, to, at) => { const [r, g, b] = tones[owner(x, y)]; to[at] = r; to[at + 1] = g; to[at + 2] = b; to[at + 3] = 42; });
  };
  const draw = {
    means(part, scale) {
      const frames = all.means, time = part * (frames.length - 1), k = Math.min(Math.floor(time), frames.length - 2), centres = mixed(frames[k].centres, frames[k + 1].centres, time - k);
      const [cx, cy] = spread(scale, (x, y) => nearest(centres, x, y));
      told = `${frames.filter(({ did }, n) => did === "move" && n <= Math.round(time)).length} moves of the four centres`;
      return { cx, cy, groups: points.map(([x, y]) => nearest(centres, x, y)), more(pen, px, py) {
        for (const [n, [x, y]] of centres.entries()) {
          pen.lineWidth = 3; pen.strokeStyle = ink("--stage"); pen.fillStyle = ink(COLORS[n]);
          pen.beginPath(); pen.arc(px(x), py(y), 10, 0, 7); pen.fill(); pen.stroke();
          pen.strokeStyle = ink("--ink"); pen.lineWidth = 2; pen.beginPath(); pen.arc(px(x), py(y), 12, 0, 7); pen.stroke();
        }
      } };
    },
    mixture(part, scale) {
      const frames = all.mixture, time = part * (frames.length - 1), k = Math.min(Math.floor(time), frames.length - 2);
      const now = Object.fromEntries(["centres", "spreads", "shares"].map((name) => [name, mixed(frames[k][name], frames[k + 1][name], time - k)])), owner = likely(now);
      const { wide, high, top } = sheet;
      told = `Four Gaussians, ${Math.round(part * 100)} % of the steps`;
      return { cx: wide / 2, cy: top + (high - top) / 2, groups: points.map(([x, y]) => owner(x, y)), more(pen, px, py) {
        now.centres.forEach(([x, y], n) => {
          const [[a, b], [, c]] = now.spreads[n], middle = (a + c) / 2, far = Math.hypot((a - c) / 2, b), angle = Math.atan2(2 * b, a - c) / 2;
          for (const much of [1, 2]) {
            pen.strokeStyle = ink(COLORS[n], much === 1 ? 0.95 : 0.5); pen.lineWidth = 2;
            pen.beginPath(); pen.ellipse(px(x), py(y), much * scale * Math.sqrt(middle + far), much * scale * Math.sqrt(Math.max(middle - far, 0)), -angle, 0, 7);
            pen.fillStyle = ink(COLORS[n], 0.1); pen.fill(); pen.stroke();
          }
        });
      } };
    },
    density(part, scale) {
      const { events, near, groups: count } = all.density, { wide, high, top } = sheet, done = Math.round(part * events.length), groups = points.map(() => -1);
      for (const [point, group] of events.slice(0, done)) groups[point] = group;
      told = part === 1 ? `${count} groups found, ${groups.filter((one) => one < 0).length} points left out` : `${done} of ${points.length} points reached`;
      return { cx: wide / 2, cy: top + (high - top) / 2, groups, more(pen, px, py) {
        // The circle in which a point looks for its neighbours, for those reached last.
        events.slice(Math.max(done - 14, 0), part === 1 ? 0 : done).forEach(([point, group], n, list) => {
          pen.strokeStyle = ink(COLORS[Math.max(group, 0)], inside((n + 1) / list.length)); pen.lineWidth = 1.5;
          pen.beginPath(); pen.arc(px(points[point][0]), py(points[point][1]), near * scale, 0, 7); pen.stroke();
        });
      } };
    },
  };
  return {
    // Nobody has chosen a method yet: all three play, one after the other.
    get seconds() { return method ? 6 : 14; }, choose(one) { method = one; },
    at(whole) {
      const turn = Math.min(Math.floor(whole * 3), 2), now = method ?? ORDER[turn], part = method ? whole : inside((whole * 3 - turn) * 1.25);
      if (!method) mark(now);
      sheet.clear();
      const { pen, wide, high, top } = sheet, scale = (Math.min(wide, high - top) * 0.5) / REACH, { cx, cy, groups, more } = draw[now](part, scale);
      const px = (x) => cx + x * scale, py = (y) => cy - y * scale;
      if (now === "mixture") more(pen, px, py);
      points.forEach(([x, y], n) => { pen.fillStyle = groups[n] < 0 ? ink("--soft", 0.55) : ink(COLORS[groups[n]]); sheet.dot(px(x), py(y), 3.6); });
      if (now !== "mixture") more(pen, px, py);
    },
    told: () => told,
  };
}
