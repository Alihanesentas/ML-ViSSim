// The same points for three methods that look for groups, step by step.
import { axes, between, field, flat, ink, inside, rgb } from "../picture.js";

const REACH = 1.72, COLORS = ["--run-1", "--run-2", "--run-3", "--run-4"];
const nearest = (centres, x, y) => { let best = 0, least = Infinity; centres.forEach(([a, b], k) => { const far = (x - a) ** 2 + (y - b) ** 2; if (far < least) [best, least] = [k, far]; }); return best; };
const mixed = (a, b, rest) => (Array.isArray(a) ? a.map((one, k) => mixed(one, b[k], rest)) : between(a, b, rest));

/** Says to which group a place belongs, and how much speaks for it: the logarithm of share times density. */
function likely({ centres, spreads, shares }) {
  const told = centres.map(([cx, cy], k) => {
    const [[a, b], [, c]] = spreads[k], det = a * c - b * b;
    return { cx, cy, a: a / det, b: b / det, c: c / det, lead: Math.log(shares[k]) - 0.5 * Math.log(det) };
  });
  return (x, y) => { let best = 0, most = -Infinity, sum = 0; told.forEach(({ cx, cy, a, b, c, lead }, k) => { const u = x - cx, v = y - cy, much = lead - 0.5 * (c * u * u - 2 * b * u * v + a * v * v); sum += Math.exp(much); if (much > most) [best, most] = [k, much]; }); return [best, Math.log(sum)]; };
}

export default async function clusters({ frame, data, chosen, redraw }) {
  const all = await data("clusters"), { points } = all, sheet = flat(frame, redraw);
  let method = chosen(), told = "";
  const frameAt = (part) => { const frames = all[method], time = part * (frames.length - 1), k = Math.min(Math.floor(time), frames.length - 2); return [frames[k], frames[k + 1], time - k, time]; };
  const centresAt = (part) => { const [a, b, rest] = frameAt(part); return mixed(a.centres, b.centres, rest); };
  const gaussiansAt = (part) => { const [a, b, rest] = frameAt(part); return Object.fromEntries(["centres", "spreads", "shares"].map((name) => [name, mixed(a[name], b[name], rest)])); };
  const groupsAt = (part) => { const groups = points.map(() => -1); for (const [point, group] of all.density.events.slice(0, Math.round(part * all.density.events.length))) groups[point] = group; return groups; };
  const spread = ({ middle, scale }, owner) => {
    const tones = COLORS.map(rgb);
    field(sheet, { middle, scale, step: 4, soft: true }, (x, y, to, at) => { const [r, g, b] = tones[owner(x, y)]; to[at] = r; to[at + 1] = g; to[at + 2] = b; to[at + 3] = 42; });
  };
  const draw = {
    means(part, room) {
      const centres = centresAt(part), time = frameAt(part)[3];
      spread(room, (x, y) => nearest(centres, x, y));
      told = `${all.means.filter(({ did }, n) => did === "move" && n <= Math.round(time)).length} moves of the four centres`;
      return { groups: points.map(([x, y]) => nearest(centres, x, y)), more(pen, px, py) {
        for (const [n, [x, y]] of centres.entries()) {
          pen.lineWidth = 3; pen.strokeStyle = ink("--stage"); pen.fillStyle = ink(COLORS[n]);
          pen.beginPath(); pen.arc(px(x), py(y), 10, 0, 7); pen.fill(); pen.stroke();
          pen.strokeStyle = ink("--ink"); pen.lineWidth = 2; pen.beginPath(); pen.arc(px(x), py(y), 12, 0, 7); pen.stroke();
        }
      } };
    },
    mixture(part, room) {
      const now = gaussiansAt(part), owner = likely(now);
      told = `Four Gaussians, ${Math.round(part * 100)} % of the steps`;
      return { groups: points.map(([x, y]) => owner(x, y)[0]), more(pen, px, py) {
        const { scale } = room;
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
    density(part, room) {
      const { events, near, groups: count } = all.density, done = Math.round(part * events.length), groups = groupsAt(part);
      told = part === 1 ? `${count} groups found, ${groups.filter((one) => one < 0).length} points left out` : `${done} of ${points.length} points reached`;
      return { groups, more(pen, px, py) {
        // The circle in which a point looks for its neighbours, for those reached last.
        events.slice(Math.max(done - 14, 0), part === 1 ? 0 : done).forEach(([point, group], n, list) => {
          pen.strokeStyle = ink(COLORS[Math.max(group, 0)], inside((n + 1) / list.length)); pen.lineWidth = 1.5;
          pen.beginPath(); pen.arc(px(points[point][0]), py(points[point][1]), near * room.scale, 0, 7); pen.stroke();
        });
      } };
    },
  };
  const COURSES = {
    means: ["the sum of squared distances to the centres", (part) => { const centres = centresAt(part); return points.reduce((sum, [x, y]) => { const [a, b] = centres[nearest(centres, x, y)]; return sum + (x - a) ** 2 + (y - b) ** 2; }, 0); }],
    mixture: ["the negative log-likelihood", (part) => { const owner = likely(gaussiansAt(part)); return -points.reduce((sum, [x, y]) => sum + owner(x, y)[1], 0); }],
    density: ["the number of points without a group", (part) => groupsAt(part).filter((one) => one < 0).length],
  };
  return {
    seconds: 7, choose(one) { method = one; },
    at(part) {
      sheet.clear();
      const { pen } = sheet, room = axes(sheet, { x: REACH, names: ["x₁", "x₂"] }), { px, py } = room, { groups, more } = draw[method](part, room);
      if (method === "mixture") more(pen, px, py);
      points.forEach(([x, y], n) => { pen.fillStyle = groups[n] < 0 ? ink("--soft", 0.55) : ink(COLORS[groups[n]]); sheet.dot(px(x), py(y), 3.6); });
      if (method !== "mixture") more(pen, px, py);
      room.frame();
    },
    course: () => ({ what: COURSES[method][0], rows: [COURSES[method][1]] }),
    told: () => told,
  };
}
