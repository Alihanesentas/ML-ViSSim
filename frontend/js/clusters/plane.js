// Draws the plane with its points, groups and centres. Everything stands at a calculated place.
import { Paper, readColor, rgba } from "../core/paper.js";

export { rgba };

const COLOURS = 8;

/** The colours of the groups as [red, green, blue], and those of the page around them. */
export function palette(host) {
  const read = (name) => readColor(host, name);
  return {
    groups: Array.from({ length: COLOURS }, (_, k) => read(`--group-${k + 1}`)),
    soft: read("--soft"), ink: read("--ink"), net: read("--net"),
  };
}

/** Dark letters on light colours, white ones on the others. */
const letters = ([r, g, b]) => (0.3 * r + 0.59 * g + 0.11 * b > 165 ? "#26202c" : "#fff");

/** The colour of every point in one frame. Points of several groups get a mixture of colours. */
export function pointColors(run, k, colors) {
  const count = run.points.length, of = (group) => colors.groups[group % COLOURS];
  if (run.method === "mixture") {
    const groups = run.frames[k].shares.length, from = k * count * groups;
    return Array.from({ length: count }, (_, i) => mixed(run.parts.subarray(from + i * groups, from + (i + 1) * groups), of));
  }
  const labels = run.labelsAt(k);
  return Array.from(labels, (group) => (group < 0 ? null : of(group)));
}

/** Light adds up by its strength, which is about the square of the number for the screen. */
export function mixed(parts, of) {
  const sum = [0, 0, 0];
  parts.forEach((part, group) => of(group).forEach((c, i) => { sum[i] += part * c * c; }));
  return sum.map(Math.sqrt);
}

export class Plane extends Paper {
  /** more: { only: the one group to show strongly, cross: a place, near: the reach of DBSCAN } */
  draw(run, k, more = {}) {
    this.reach = run.reach;
    if (!this.prepare()) return;
    const { pen } = this, colors = palette(this.canvas.parentElement);
    pen.lineCap = pen.lineJoin = "round";
    this.rules(colors);
    const frame = run.frames?.[k];
    if (run.method === "means" && frame) this.#areas(frame.centres, colors, more.only);
    if (run.method === "mixture" && frame) {
      this.clouds(frame.centres.map((centre, g) => ({ centre, spread: frame.spreads[g], color: colors.groups[g], strong: frame.shares[g] < 1e-6 ? 0 : more.only === undefined || more.only === g ? 1 : 0.25 })));
    }
    if (run.method === "density") this.#reached(run, k, more.near, colors, more.only);
    this.#points(run, k, colors, more.only);
    if (frame) this.#centres(run, k, colors, more.only);
    if (more.cross) this.cross(more.cross, colors);
  }

  /** The area of a centre: every place that is nearer to it than to all others. */
  #areas(centres, colors, only) {
    const { pen, width, height } = this;
    const corners = [[-2, -2], [width + 2, -2], [width + 2, height + 2], [-2, height + 2]].map(([x, y]) => this.place(x, y));
    centres.forEach((centre, g) => {
      let area = corners;
      centres.forEach((other, o) => { if (o !== g) area = nearer(area, centre, other, o < g); });
      if (area.length < 3) return;
      pen.beginPath();
      area.forEach((p, i) => pen[i ? "lineTo" : "moveTo"](...this.at(p)));
      pen.closePath();
      const [x, y] = this.at(centre), color = colors.groups[g], strong = only === undefined || only === g ? 1 : 0.35;
      const glow = pen.createRadialGradient(x, y, 0, x, y, Math.max(this.unit * 2.2, 60));
      glow.addColorStop(0, rgba(color, 0.24 * strong));
      glow.addColorStop(1, rgba(color, 0.08 * strong));
      pen.fillStyle = glow;
      pen.fill();
      pen.strokeStyle = "rgba(255, 255, 255, .1)";
      pen.lineWidth = 1;
      pen.stroke();
    });
  }

  /** What DBSCAN has reached so far: the surroundings of all core points, and the way it went. */
  #reached(run, k, near, colors, only) {
    const { pen, width, height, sharp } = this, { events, points, counts, enough } = run;
    if (!events) return;
    const done = events.slice(0, k), radius = near * this.unit;
    const cover = new OffscreenCanvas(Math.max(Math.round(width * sharp), 1), Math.max(Math.round(height * sharp), 1)), brush = cover.getContext("2d");
    brush.scale(sharp, sharp);
    for (const [point, , group] of done) {
      if (group < 0 || counts[point] < enough || (only !== undefined && only !== group)) continue;
      brush.fillStyle = rgba(colors.groups[group % COLOURS]);
      brush.beginPath();
      brush.arc(...this.at(points[point]), radius, 0, 7);
      brush.fill();
    }
    pen.globalAlpha = 0.15;
    pen.drawImage(cover, 0, 0, width, height);
    pen.globalAlpha = 1;
    pen.lineWidth = 1;
    done.forEach(([point, from, group], i) => {
      if (from < 0) return;
      // The newest steps are the clearest. Older ones fade, but the way stays visible.
      const age = Math.exp(-(k - i) / 18), strong = only === undefined || only === group ? 1 : 0.2;
      pen.strokeStyle = rgba(colors.groups[group % COLOURS], (0.26 + 0.6 * age) * strong);
      pen.beginPath();
      pen.moveTo(...this.at(points[from]));
      pen.lineTo(...this.at(points[point]));
      pen.stroke();
    });
    const last = done.at(-1);
    if (!last || k === events.length) return;
    pen.beginPath();
    pen.arc(...this.at(points[last[0]]), radius, 0, 7);
    pen.strokeStyle = rgba(last[2] < 0 ? colors.soft : colors.groups[last[2] % COLOURS], 0.8);
    pen.stroke();
  }

  #points(run, k, colors, only) {
    const { pen } = this, { points } = run, radius = points.length > 400 ? 2.7 : 3.3;
    const tones = run.frames || run.events ? pointColors(run, k, colors) : points.map(() => null);
    const labels = only === undefined ? null : run.labelsAt(k);
    const circle = (x, y, r, fill) => { pen.beginPath(); pen.arc(x, y, r, 0, 7); pen.fillStyle = fill; pen.fill(); };
    const all = points.map((point, i) => ({ at: this.at(point), tone: tones[i], strong: !labels || labels[i] === only ? 1 : 0.22 }));
    for (const { at, tone, strong } of all) if (tone) circle(...at, radius * 2.3, rgba(tone, 0.13 * strong));
    pen.lineWidth = 0.9;
    for (const { at, tone, strong } of all) {
      circle(...at, tone ? radius : radius * 0.8, rgba(tone ?? colors.soft, (tone ? 1 : 0.65) * strong));
      pen.strokeStyle = `rgba(255, 255, 255, ${(tone ? 0.9 : 0.4) * strong})`;
      pen.stroke();
    }
  }

  /** The centres with the way they came. Every small dot on it is a calculated place. */
  #centres(run, k, colors, only) {
    const { pen } = this, now = run.frames[k];
    now.centres.forEach((_, g) => {
      const color = colors.groups[g], strong = only === undefined || only === g ? 1 : 0.25;
      const way = [];
      for (let i = 0; i <= k; i++) {
        const at = this.at(run.frames[i].centres[g]), before = way.at(-1);
        if (!before || Math.hypot(at[0] - before[0], at[1] - before[1]) > 0.5) way.push(at);
      }
      const fade = (i) => (0.12 + 0.78 * ((i + 1) / way.length) ** 1.5) * strong;
      pen.lineWidth = 1.5;
      for (let i = 1; i < way.length; i++) {
        // A smooth curve through all the places, which are never left out or moved.
        const [p, q, r, s] = [way[i - 2] ?? way[i - 1], way[i - 1], way[i], way[i + 1] ?? way[i]];
        pen.beginPath();
        pen.moveTo(...q);
        pen.bezierCurveTo(q[0] + (r[0] - p[0]) / 6, q[1] + (r[1] - p[1]) / 6, r[0] - (s[0] - q[0]) / 6, r[1] - (s[1] - q[1]) / 6, ...r);
        pen.strokeStyle = rgba(color, fade(i));
        pen.stroke();
      }
      way.slice(0, -1).forEach((at, i) => {
        pen.beginPath();
        pen.arc(...at, i ? 1.8 : 3, 0, 7);
        pen.fillStyle = rgba(color, i ? fade(i) : 0.35 * strong);
        pen.fill();
        if (i) return;
        pen.strokeStyle = rgba(color, 0.7 * strong);
        pen.lineWidth = 1.25;
        pen.stroke();
      });
    });
    // All centres lie above all ways.
    now.centres.forEach((centre, g) => this.#marker(this.at(centre), g, colors.groups[g], only === undefined || only === g ? 1 : 0.25));
  }

  #marker([x, y], g, color, strong) {
    const { pen } = this, glow = pen.createRadialGradient(x, y, 6, x, y, 20);
    glow.addColorStop(0, rgba(color, 0.45 * strong));
    glow.addColorStop(1, rgba(color, 0));
    pen.fillStyle = glow;
    pen.beginPath();
    pen.arc(x, y, 20, 0, 7);
    pen.fill();
    pen.globalAlpha = Math.max(strong, 0.4);
    pen.beginPath();
    pen.arc(x, y, 8.5, 0, 7);
    pen.fillStyle = rgba(color);
    pen.fill();
    pen.strokeStyle = "#fff";
    pen.lineWidth = 1.6;
    pen.stroke();
    pen.fillStyle = letters(color);
    pen.font = `600 10.5px ${getComputedStyle(this.canvas).fontFamily}`;
    pen.textAlign = "center";
    pen.fillText(g + 1, x, y + 3.7);
    pen.globalAlpha = 1;
  }

}

/** The part of an area that is nearer to one place than to another. Of two equal places, one gets it all. */
function nearer(area, to, than, taken) {
  const way = [than[0] - to[0], than[1] - to[1]];
  if (!way[0] && !way[1]) return taken ? [] : area;
  const middle = [(to[0] + than[0]) / 2, (to[1] + than[1]) / 2];
  const over = (p) => (p[0] - middle[0]) * way[0] + (p[1] - middle[1]) * way[1];
  return area.flatMap((p, i) => {
    const q = area[(i + 1) % area.length], a = over(p), b = over(q), cut = a / (a - b);
    const crossing = a < 0 !== b < 0 ? [[p[0] + cut * (q[0] - p[0]), p[1] + cut * (q[1] - p[1])]] : [];
    return a < 0 ? [p, ...crossing] : crossing;
  });
}

/** A small picture of one result, for the comparison of many starts. */
export function drawSmall(canvas, points, labels, centres, reach, colors) {
  const { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
  if (!width || !height) return;
  Object.assign(canvas, { width: Math.round(width * sharp), height: Math.round(height * sharp) });
  const pen = canvas.getContext("2d"), unit = Math.min(width, height) / 2 / reach;
  pen.scale(sharp, sharp);
  const circle = ([a, b], r, fill) => { pen.beginPath(); pen.arc(width / 2 + a * unit, height / 2 - b * unit, r, 0, 7); pen.fillStyle = fill; pen.fill(); };
  points.forEach((point, i) => circle(point, 1.3, rgba(colors.groups[labels[i]], 0.75)));
  pen.strokeStyle = "#fff";
  pen.lineWidth = 1;
  centres.forEach((centre, g) => { circle(centre, 3.4, rgba(colors.groups[g])); pen.stroke(); });
}
