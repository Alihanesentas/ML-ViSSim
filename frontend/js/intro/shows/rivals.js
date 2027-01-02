// The error of every model on five folds, one fold after the other.
import { drawAxes, withoutAxes } from "../../core/paper.js";
import { element } from "../../core/format.js";
import { flat, gentle, ink, inside, rgb } from "../picture.js";

export default async function rivals({ frame, data, redraw }) {
  const fingers = matchMedia("(hover: none)").matches;
  // It stands there first, because the picture leaves room for it.
  frame.after(element("div", { class: "hold" }, element("span", {}, `${fingers ? "Tap" : "Point at"} a dot to read its error`)));
  const { folds, known } = (await data("sine")).compared, sheet = flat(frame, redraw), count = folds[0].errors.length;
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const all = folds.map(({ name, label, errors }) => ({ own: name === "own", label: label || "a sin(b x)", errors })).sort((a, b) => mean(a.errors) - mean(b.errors));
  const most = Math.max(...all.flatMap(({ errors }) => errors)) * 1.05;
  let fold = 0, pointer = null;
  // Pointing at a dot tells its number.
  const point = (to) => { if (to || pointer) { pointer = to; redraw(); } };
  frame.addEventListener("pointermove", ({ clientX, clientY }) => { const { left, top } = frame.getBoundingClientRect(); point([clientX - left, clientY - top]); });
  frame.addEventListener("pointerleave", () => point(null));
  frame.addEventListener("click", ({ clientX, clientY }) => { const { left, top } = frame.getBoundingClientRect(); point([clientX - left, clientY - top]); });
  return {
    seconds: 6.5,
    at(part) {
      const time = part * count;
      fold = Math.min(Math.ceil(time), count);
      sheet.clear();
      const { pen, wide, high, top } = sheet, narrow = wide < 620, left = narrow ? 158 : 250, right = wide - (narrow ? 50 : 84), begin = top + 6, foot = high - (narrow ? 28 : 36), tall = (foot - begin) / all.length, x = (v) => left + ((right - left) * v) / most;
      // The axis that goes up counts the models, and their names stand there instead of numbers.
      const style = getComputedStyle(sheet.canvas), line = (v) => foot - (foot - begin) * v;
      drawAxes(pen, { left, top: begin, right, bottom: foot, width: wide, height: high, soft: rgb("--soft"), names: ["RMSE", ""], ticks: [true, false], font: style.fontFamily, serif: style.getPropertyValue("--large"), at: ([a, b]) => [x(a), line(b)], place: (a, b) => [((a - left) * most) / (right - left), (foot - b) / (foot - begin)] });
      withoutAxes(sheet.canvas);
      pen.save();
      pen.clearRect(0, 0, left, foot + 2);
      let found = null, least = fingers ? 26 : 14;
      pen.textBaseline = "middle";
      all.forEach(({ own, label, errors }, k) => {
        const y = begin + tall * (k + 0.5), tone = own ? "--way-2" : "--soft", shown = errors.slice(0, fold), size = Math.min(tall * 0.34, 14);
        pen.font = `${own ? 600 : 400} ${narrow ? 14 : 17}px Barlow, sans-serif`;
        pen.textAlign = "left"; pen.fillStyle = ink(own ? "--way-2" : "--ink"); pen.fillText(label, narrow ? 20 : 28, y, left - 34);
        shown.forEach((v, n) => { const near = n < fold - 1 ? 1 : gentle(inside((time - n) * 2)); pen.fillStyle = ink(tone, 0.75 * near); sheet.dot(x(v * near), y, narrow ? 4 : 6);
          const away = pointer && near === 1 ? Math.hypot(pointer[0] - x(v), pointer[1] - y) : Infinity; if (away < least) [least, found] = [away, { at: [x(v), y], said: `${label}, fold ${n + 1}: ${v.toFixed(3)}` }]; });
        if (!shown.length) return;
        const middle = mean(shown);
        pen.fillStyle = ink("--ink"); pen.fillRect(x(middle) - 1.5, y - size, 3, 2 * size);
        pen.textAlign = "right"; pen.fillText(middle.toFixed(2), wide - (narrow ? 12 : 30), y);
      });
      if (found) {
        const [a, b] = found.at, size = narrow ? 4 : 6;
        pen.strokeStyle = ink("--ink"); pen.lineWidth = 2; pen.beginPath(); pen.arc(a, b, size + 2.5, 0, 7); pen.stroke();
        pen.font = "500 14px Barlow, sans-serif"; pen.textAlign = "left";
        const wideOf = pen.measureText(found.said).width + 16, at = Math.min(Math.max(a - wideOf / 2, left), right - wideOf), over = b - 42 < begin ? b + 16 : b - 42;
        pen.fillStyle = ink("--field"); pen.fillRect(at, over, wideOf, 26); pen.fillStyle = ink("--ink"); pen.fillText(found.said, at + 8, over + 13.5);
      }
      pen.restore();
    },
    told: () => (fold ? `Fold ${fold} of ${count}, ${known} rows` : ""),
  };
}
