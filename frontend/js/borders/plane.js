// Draws two classes of points and the border that a method has learned. Everything is calculated.
import { Paper, glowing, readColor, rgba } from "../core/paper.js";

const palette = (host) => ({
  classes: [readColor(host, "--class-0"), readColor(host, "--class-1")],
  tables: ["--class-0", "--class-1"].map((name) => glowing(readColor(host, name), readColor(host, "--stage"))),
  soft: readColor(host, "--soft"), ink: readColor(host, "--ink"), rim: readColor(host, "--rim"), bad: readColor(host, "--run-5"),
});
/** Methods that cut straight through the plane, or count: their picture has steps, not slopes. */
const STEPPED = ["tree", "forest", "ada", "gradient", "nearest"];

/** The scores of a picture as colours: the class they speak for, the stronger the surer. */
function painted(scores, side, tables, strong = 1) {
  const sheet = new OffscreenCanvas(side, side), pen = sheet.getContext("2d"), image = pen.createImageData(side, side);
  scores.forEach((score, i) => {
    const at = 3 * Math.round(255 * Math.min(strong * (0.16 + 0.3 * Math.abs(score / 32767)), 1));
    image.data.set([...tables[score > 0 ? 1 : 0].subarray(at, at + 3), 255], 4 * i);
  });
  pen.putImageData(image, 0, 0);
  return sheet;
}

/** Puts a picture on its part of the plane. Its outer places lie on the edge, not inside of it. */
function spread(pen, sheet, side, [x, y], unit, reach, smooth) {
  const size = (2 * reach * unit * side) / (side - 1);
  pen.imageSmoothingEnabled = smooth;
  pen.imageSmoothingQuality = "high";
  pen.drawImage(sheet, x - size / 2, y - size / 2, size, size);
}

/** Pieces of the line on which the scores have one value, between the places of the picture. */
export function contour(scores, side, level) {
  const pieces = [], cut = (a, b) => (level - a) / (b - a);
  for (let row = 0; row < side - 1; row++) {
    for (let column = 0; column < side - 1; column++) {
      const i = row * side + column, [a, b, c, d] = [scores[i], scores[i + 1], scores[i + side + 1], scores[i + side]], ends = [];
      if (a > level !== b > level) ends.push([column + cut(a, b), row]);
      if (b > level !== c > level) ends.push([column + 1, row + cut(b, c)]);
      if (d > level !== c > level) ends.push([column + cut(d, c), row + 1]);
      if (a > level !== d > level) ends.push([column, row + cut(a, d)]);
      for (let e = 0; e + 1 < ends.length; e += 2) pieces.push([ends[e], ends[e + 1]]);
    }
  }
  return pieces;
}

export class BorderPlane extends Paper {
  /** more: { cross: a place, asked: the numbers of the points that answer there } */
  draw(run, k, more = {}) {
    this.reach = run.reach;
    if (!this.prepare()) return;
    const { pen } = this, colors = palette(this.canvas.parentElement), frame = run.frames?.[k];
    pen.lineCap = pen.lineJoin = "round";
    if (frame) this.#picture(run, k, colors);
    this.rules(colors);
    if (frame?.spreads) this.clouds(frame.centres.map((centre, c) => ({ centre, spread: frame.spreads[c], color: colors.classes[c], strong: 0.7 })));
    if (frame && run.method === "tree") this.#cuts(run, k, colors);
    if (frame && run.method === "ada") this.#stump(frame.cut, colors);
    if (more.asked) this.#threads(run, more, colors);
    this.#points(run, k, colors);
    this.axes(colors);
    if (more.cross) this.cross(more.cross, colors);
  }

  #picture(run, k, { tables, ink }) {
    const { side, reach } = run, scores = run.field.subarray(k * side * side, (k + 1) * side * side), { pen } = this;
    const smooth = !STEPPED.includes(run.method);
    spread(pen, painted(scores, side, tables), side, this.middle, this.unit, reach, smooth);
    if (!smooth) return;
    const place = ([column, row]) => this.at([-reach + (2 * reach * column) / (side - 1), reach - (2 * reach * row) / (side - 1)]);
    const line = (level, alpha, width, dash) => {
      pen.beginPath();
      for (const [from, to] of contour(scores, side, level)) { pen.moveTo(...place(from)); pen.lineTo(...place(to)); }
      pen.strokeStyle = rgba(ink, alpha);
      pen.lineWidth = width;
      pen.setLineDash(dash);
      pen.stroke();
      pen.setLineDash([]);
    };
    line(0, 0.95, 2, []);
    // The two edges of the street, where the score is 1 and -1.
    if (run.method === "street") for (const edge of [-0.5, 0.5]) line(edge * 32767, 0.55, 1.2, []);
  }

  /** The cuts up to this step. The newest is the strongest. */
  #cuts(run, k, { ink }) {
    const { pen } = this;
    run.frames.slice(1, k + 1).forEach(({ cut: { axis, at, box } }, i) => {
      const [low, high] = box[1 - axis], ends = [low, high].map((v) => this.at(axis ? [v, at] : [at, v])), newest = i === k - 1;
      pen.beginPath();
      pen.moveTo(...ends[0]);
      pen.lineTo(...ends[1]);
      pen.strokeStyle = rgba(ink, newest ? 0.95 : 0.4);
      pen.lineWidth = newest ? 2.4 : 1.2;
      pen.stroke();
    });
  }

  /** The one cut of this step of AdaBoost, over the vote of all of them. */
  #stump({ axis, at }, { ink }) {
    const { pen, reach } = this;
    pen.beginPath();
    pen.moveTo(...this.at(axis ? [-reach, at] : [at, -reach]));
    pen.lineTo(...this.at(axis ? [reach, at] : [at, reach]));
    pen.strokeStyle = rgba(ink, 0.9);
    pen.lineWidth = 2;
    pen.stroke();
  }

  #threads(run, { cross, asked, from = cross }, colors) {
    const { pen } = this;
    pen.lineWidth = 1.4;
    for (const i of asked) {
      pen.beginPath();
      pen.moveTo(...this.at(from));
      pen.lineTo(...this.at(run.points[i]));
      pen.strokeStyle = rgba(colors.classes[run.made[i]], 0.9);
      pen.stroke();
    }
  }

  #points(run, k, colors) {
    const { pen } = this, frame = run.frames?.[k], normal = run.points.length > 250 ? 2.9 : 3.6;
    const busy = new Set(frame?.pair?.map((i) => run.learned[i]) ?? (frame?.point === undefined ? [] : [run.learned[frame.point]]));
    run.points.forEach((point, i) => {
      const [x, y] = this.at(point), color = colors.classes[run.made[i]], unread = frame?.read !== undefined && !run.test[i] && run.turn[i] >= frame.read;
      const size = run.sizeAt ? run.sizeAt(k, i) : 1, radius = normal * size, alpha = unread ? 0.25 : 1;
      if (size > 1.05 || busy.has(i)) {
        pen.beginPath();
        pen.arc(x, y, radius + 4, 0, 7);
        pen.fillStyle = rgba(color, 0.3);
        pen.fill();
      }
      pen.beginPath();
      // Points for the test are squares: nothing is learned from them.
      if (run.test[i]) pen.rect(x - normal, y - normal, 2 * normal, 2 * normal);
      else pen.arc(x, y, radius, 0, 7);
      pen.fillStyle = rgba(color, alpha);
      pen.fill();
      const wrong = frame && !unread && run.wrongAt(k, i);
      pen.strokeStyle = wrong ? rgba(colors.bad) : rgba(colors.rim, 0.85 * alpha);
      pen.lineWidth = wrong ? 2.2 : 1.3;
      pen.stroke();
      if (!busy.has(i)) return;
      pen.beginPath();
      pen.arc(x, y, radius + 6, 0, 7);
      pen.strokeStyle = rgba(colors.ink);
      pen.lineWidth = 1.8;
      pen.stroke();
    });
  }
}

/** A small picture of how one method ends. */
export function drawEnd(canvas, run, { points, made }, method) {
  const { clientWidth: width, clientHeight: height } = canvas, sharp = Math.min(devicePixelRatio, 2);
  if (!width || !height) return;
  Object.assign(canvas, { width: Math.round(width * sharp), height: Math.round(height * sharp) });
  const pen = canvas.getContext("2d"), unit = Math.min(width, height) / 2 / run.reach, { classes, tables } = palette(canvas.parentElement);
  pen.scale(sharp, sharp);
  spread(pen, painted(run.field, run.side, tables, 1.3), run.side, [width / 2, height / 2], unit, run.reach, !STEPPED.includes(method));
  points.forEach(([a, b], i) => {
    pen.beginPath();
    pen.arc(width / 2 + a * unit, height / 2 - b * unit, 1.3, 0, 7);
    pen.fillStyle = rgba(classes[made[i]]);
    pen.fill();
  });
}
