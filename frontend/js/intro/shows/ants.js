// An ant colony on 52 places in Berlin: the pheromone on the ways, and the best tour so far.
import { hands, nearestTo, placeOf } from "../hands.js";
import { colony, strongWays } from "../live.js";
import { cage, flat, ink, inside, spaceOf } from "../picture.js";

// The lab draws a way 0.4 + 6 s^0.8 wide, where s is its pheromone: 0 for the usual way, 1 for the strongest one.
const strengthOf = (width) => Math.max((width - 0.4) / 6, 0) ** 1.25;

export const hold = { up: "z", height: "Height: pheromone on a way", does: "Drag a city, the ants look again", taps: "Hold a city and move it" };

export default async function ants({ frame, data, redraw, replay, view }) {
  const kept = await data("ants"), sheet = flat(frame, redraw, view);
  let { cities, frames } = kept, dots = [], seen = null, unit = 1;
  const sides = [0, 1].map((axis) => [Math.min(...cities.map((one) => one[axis])), Math.max(...cities.map((one) => one[axis]))]), middle = sides.map(([low, high]) => (low + high) / 2), size = sides.map(([low, high]) => high - low);
  let now = frames[0], ants = null; // ants: a colony that works here, on the cities as somebody has laid them
  const lengthOf = (tour) => tour.slice(1).reduce((sum, a, k) => sum + Math.hypot(cities[a][0] - cities[tour[k]][0], cities[a][1] - cities[tour[k]][1]), 0);
  /** The picture at a part of the time. The colony sends its ants as far as that one needs them. */
  const frameAt = (part) => {
    const k = Math.round(part * (kept.frames.length - 1));
    while (ants && frames.length <= k) {
      while (ants.tours < kept.frames[frames.length].tours) ants.round();
      frames.push({ tours: ants.tours, scent: strongWays(ants.scent), tour: [...ants.best, ants.best[0]] });
    }
    return frames[k];
  };
  let moving = false;
  hands(frame, {
    grab: (x, y, far) => nearestTo(dots, x, y, far),
    move(k, x, y) {
      const place = placeOf(seen, x, y);
      if (!place) return;
      moving = true;
      cities = cities.map((one, n) => (n === k ? place.map((v, axis) => inside(v / unit + middle[axis], ...sides[axis])) : one));
      redraw();
    },
    drop() {
      if (!moving) return;
      moving = false;
      ants = colony(cities); frames = [];
      view.changed(() => { ({ cities, frames } = kept); ants = null; replay(); });
      replay();
    },
  });
  return {
    seconds: 7.5,
    at(part) {
      now = moving ? now : frameAt(part);
      const { pen, wide, high, top } = sheet, scale = Math.min((wide - 44) / size[0], (high - top - 44) / size[1]), room = spaceOf(sheet), { bold, flat: front } = room;
      const spots = cities.map(([x, y]) => [(x - middle[0]) * scale, (y - middle[1]) * scale]), places = spots.map(([x, y]) => room.at(x, y));
      dots = places; seen = room.at; unit = scale;
      sheet.clear();
      if (!front) cage(sheet, room, [...size.map((one) => ({ ends: [(-one * scale) / 2 - 14, (one * scale) / 2 + 14], marks: [] })), { ends: [0, 1], marks: [] }]);
      pen.lineCap = "round";
      pen.strokeStyle = ink("--run-3"); pen.lineWidth = 3 * bold; pen.lineJoin = "round";
      const tour = () => { pen.beginPath(); now.tour.forEach((k, n) => pen[n ? "lineTo" : "moveTo"](places[k][0], places[k][1])); pen.stroke(); };
      if (!front) tour();
      for (const [a, b, thick, strong] of now.scent) {
        pen.strokeStyle = ink("--run-5", strong); pen.lineWidth = 1.3 * thick * (front ? bold : 0.7);
        pen.beginPath(); pen.moveTo(places[a][0], places[a][1]);
        // From the side a way is an arch, as high as its pheromone is strong.
        if (!front) for (let n = 1; n < 12; n++) { const part = n / 12, [x, y] = room.at(spots[a][0] + (spots[b][0] - spots[a][0]) * part, spots[a][1] + (spots[b][1] - spots[a][1]) * part, 4 * part * (1 - part) * strengthOf(thick)); pen.lineTo(x, y); }
        pen.lineTo(places[b][0], places[b][1]); pen.stroke();
      }
      if (front) { pen.strokeStyle = ink("--run-3"); pen.lineWidth = 3 * bold; tour(); }
      pen.fillStyle = ink("--ink");
      for (const [x, y] of places) sheet.dot(x, y, 4 * bold);
    },
    course: () => (ants ? { what: "the length of the best tour", upto: Math.max(frames.length - 1, 0) / (kept.frames.length - 1), rows: [(part) => lengthOf(frameAt(part).tour)] } : { what: "how much longer the best tour is than the shortest", rows: [(part) => parseFloat(frames[Math.round(part * (frames.length - 1))].longer)] }),
    told: () => (ants || moving ? `${now.tours} tours, length of the best ${lengthOf(now.tour).toFixed(2)}` : `${now.tours} tours, ${now.longer} above the shortest`),
  };
}
