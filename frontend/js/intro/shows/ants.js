// An ant colony on 52 places in Berlin: the pheromone on the ways, and the best tour so far.
import { flat, ink } from "../picture.js";

export default async function ants({ frame, data, redraw }) {
  const { cities, frames } = await data("ants"), sheet = flat(frame, redraw);
  const sides = [0, 1].map((axis) => [Math.min(...cities.map((one) => one[axis])), Math.max(...cities.map((one) => one[axis]))]), middle = sides.map(([low, high]) => (low + high) / 2), size = sides.map(([low, high]) => high - low);
  let now = frames[0];
  return {
    seconds: 7.5,
    at(part) {
      now = frames[Math.round(part * (frames.length - 1))];
      const { pen, wide, high, top } = sheet, scale = Math.min((wide - 44) / size[0], (high - top - 44) / size[1]), at = ([x, y]) => [wide / 2 + (x - middle[0]) * scale, top + (high - top) / 2 - (y - middle[1]) * scale];
      const places = cities.map(at);
      sheet.clear();
      pen.lineCap = "round";
      for (const [a, b, thick, strong] of now.scent) {
        pen.strokeStyle = ink("--run-5", strong); pen.lineWidth = 1.3 * thick;
        pen.beginPath(); pen.moveTo(...places[a]); pen.lineTo(...places[b]); pen.stroke();
      }
      pen.strokeStyle = ink("--run-3"); pen.lineWidth = 3; pen.lineJoin = "round";
      pen.beginPath(); now.tour.forEach((k, n) => (n ? pen.lineTo(...places[k]) : pen.moveTo(...places[k]))); pen.stroke();
      pen.fillStyle = ink("--ink");
      for (const [x, y] of places) sheet.dot(x, y, 4);
    },
    course: () => ({ what: "how much longer the best tour is than the shortest", rows: [(part) => parseFloat(frames[Math.round(part * (frames.length - 1))].longer)] }),
    told: () => `${now.tours} tours, ${now.longer} above the shortest`,
  };
}
