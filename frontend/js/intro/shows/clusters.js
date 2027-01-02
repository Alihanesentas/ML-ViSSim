// The same points for three methods that look for groups, step by step.
import { axes, between, field, flat, hills, ink, inside, over, rgb } from "../picture.js";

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

const FAR = 2.4; // the squared distance that is as high as the picture goes
const HEIGHTS = { means: "Height: squared distance to the nearest centre", mixture: "Height: density of the mixture", density: "Height: points within the radius" };
export const hold = { up: "z", height: HEIGHTS.density };

export default async function clusters({ frame, data, chosen, redraw, view }) {
  const all = await data("clusters"), { points } = all, sheet = flat(frame, redraw, view);
  // What DBSCAN goes by: how many points lie within the radius of each, itself included.
  const close = points.map(([x, y]) => points.filter(([a, b]) => Math.hypot(a - x, b - y) <= all.density.near).length), most = Math.max(...close);
  let method = chosen(), told = "", highest = 0;
  const tellMoves = (time) => `${all.means.filter(({ did }, n) => did === "move" && n <= Math.round(time)).length} moves of the four centres`;
  const frameAt = (part) => { const frames = all[method], time = part * (frames.length - 1), k = Math.min(Math.floor(time), frames.length - 2); return [frames[k], frames[k + 1], time - k, time]; };
  const centresAt = (part) => { const [a, b, rest] = frameAt(part); return mixed(a.centres, b.centres, rest); };
  const gaussiansAt = (part) => { const [a, b, rest] = frameAt(part); return Object.fromEntries(["centres", "spreads", "shares"].map((name) => [name, mixed(a[name], b[name], rest)])); };
  const groupsAt = (part) => { const groups = points.map(() => -1); for (const [point, group] of all.density.events.slice(0, Math.round(part * all.density.events.length))) groups[point] = group; return groups; };
  const spread = ({ middle, scale }, owner) => {
    const tones = COLORS.map(rgb);
    field(sheet, { middle, scale, step: 4, soft: true }, (x, y, to, at) => { const [r, g, b] = tones[owner(x, y)]; to[at] = r; to[at + 1] = g; to[at + 2] = b; to[at + 3] = 42; });
  };
  /** The same field as hills: as high as `heightOf` says, in the colour of its owner. */
  const risen = (room, tellOf, marks) => {
    const tones = COLORS.map(rgb), stage = rgb("--stage");
    hills(sheet, room, sheet.wide > 620 ? [64, 50] : [40, 36], (x, y) => { const [owner, height] = tellOf(x, y); return [height, over(tones[owner], stage, 0.22 + 0.5 * height)]; },
      points.map(([x, y]) => ({ x, y, draw() { const [owner, height] = tellOf(x, y), [a, b] = room.at(x, y, height); sheet.pen.fillStyle = ink(COLORS[owner]); sheet.dot(a, b - 2, 3.4 * room.bold); } })).concat(marks));
  };
  const draw = {
    means(part, room) {
      const centres = centresAt(part), time = frameAt(part)[3];
      if (!room.flat) {
        told = tellMoves(time);
        return risen(room, (x, y) => { const k = nearest(centres, x, y), [a, b] = centres[k]; return [k, inside(((x - a) ** 2 + (y - b) ** 2) / FAR)]; },
          centres.map(([x, y], n) => ({ x, y, draw() { const [a, b] = room.at(x, y, 0), { pen } = sheet; pen.fillStyle = ink(COLORS[n]); pen.strokeStyle = ink("--ink"); pen.lineWidth = 2; pen.beginPath(); pen.arc(a, b, 9, 0, 7); pen.fill(); pen.stroke(); } })));
      }
      spread(room, (x, y) => nearest(centres, x, y));
      told = tellMoves(time);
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
      if (!room.flat) {
        // As high as the densest place of the last step, so that the hills can be seen to grow.
        highest ||= Math.max(...all.mixture.at(-1).centres.map(([x, y]) => Math.exp(likely(all.mixture.at(-1))(x, y)[1])));
        return risen(room, (x, y) => { const [k, much] = owner(x, y); return [k, inside(Math.exp(much) / highest)]; }, []);
      }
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
      if (!room.flat) {
        const { pen } = sheet, seen = points.map(([x, y], n) => ({ n, foot: room.at(x, y, 0), head: room.at(x, y, close[n] / most) })).sort((a, b) => a.head[2] - b.head[2]);
        for (const { n, foot, head } of seen) {
          const color = (alpha) => (groups[n] < 0 ? ink("--soft", alpha * 0.6) : ink(COLORS[groups[n]], alpha));
          pen.strokeStyle = color(0.35); pen.lineWidth = 1.2; pen.beginPath(); pen.moveTo(foot[0], foot[1]); pen.lineTo(head[0], head[1]); pen.stroke();
          pen.fillStyle = color(1); sheet.dot(head[0], head[1], 3.4 * room.bold);
        }
        return null;
      }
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
  const TALL = {
    means: { name: "d²", marks: [0, 1, 2].map((v) => [v / FAR, v]) },
    mixture: { name: "density", marks: [] },
    density: { name: "points", marks: [0, 10, 20, 30, 40].filter((v) => v <= most).map((v) => [v / most, v]) },
  };
  view?.tell(HEIGHTS[method]);
  return {
    seconds: 7, choose(one) { method = one; if (view) view.tell(HEIGHTS[one]); },
    at(part) {
      sheet.clear();
      const { pen } = sheet, room = axes(sheet, { x: REACH, names: ["x₁", "x₂"], tall: TALL[method] }), { px, py } = room;
      if (!room.flat) { room.frame(); return void draw[method](part, room); }
      const { groups, more } = draw[method](part, room);
      if (method === "mixture") more(pen, px, py);
      points.forEach(([x, y], n) => { pen.fillStyle = groups[n] < 0 ? ink("--soft", 0.55) : ink(COLORS[groups[n]]); sheet.dot(px(x), py(y), 3.6 * room.bold); });
      if (method !== "mixture") more(pen, px, py);
      room.frame();
    },
    course: () => ({ what: COURSES[method][0], rows: [COURSES[method][1]] }),
    told: () => told,
  };
}
