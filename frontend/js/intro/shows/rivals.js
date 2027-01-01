// The error of every model on five folds, one fold after the other.
import { flat, gentle, ink, inside } from "../picture.js";

export default async function rivals({ frame, data, redraw }) {
  const { folds, known } = (await data("sine")).compared, sheet = flat(frame, redraw), count = folds[0].errors.length;
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const all = folds.map(({ name, label, errors }) => ({ own: name === "own", label: label || "a sin(b x)", errors })).sort((a, b) => mean(a.errors) - mean(b.errors));
  const most = Math.max(...all.flatMap(({ errors }) => errors)) * 1.05;
  let fold = 0;
  return {
    seconds: 6.5,
    at(part) {
      const time = part * count;
      fold = Math.min(Math.ceil(time), count);
      sheet.clear();
      const { pen, wide, high, top } = sheet, narrow = wide < 620, left = narrow ? 158 : 250, right = wide - (narrow ? 52 : 96), begin = top + 14, foot = high - 34, tall = (foot - begin) / all.length, x = (v) => left + ((right - left) * v) / most;
      pen.textBaseline = "middle"; pen.lineWidth = 1; pen.font = "12px Barlow, sans-serif"; pen.textAlign = "center";
      for (const v of [0, 0.5, 1, 1.5]) {
        pen.strokeStyle = ink("--grid"); pen.beginPath(); pen.moveTo(x(v), begin); pen.lineTo(x(v), foot); pen.stroke();
        pen.fillStyle = ink("--soft"); pen.fillText(String(v), x(v), foot + 14);
      }
      pen.textAlign = "right"; pen.fillText("RMSE", wide - 16, foot + 14);
      all.forEach(({ own, label, errors }, k) => {
        const y = begin + tall * (k + 0.5), tone = own ? "--way-2" : "--soft", shown = errors.slice(0, fold), size = Math.min(tall * 0.34, 14);
        pen.font = `${own ? 600 : 400} ${narrow ? 14 : 17}px Barlow, sans-serif`;
        pen.textAlign = "left"; pen.fillStyle = ink(own ? "--way-2" : "--ink"); pen.fillText(label, narrow ? 20 : 48, y, left - 34);
        shown.forEach((v, n) => { const near = n < fold - 1 ? 1 : gentle(inside((time - n) * 2)); pen.fillStyle = ink(tone, 0.75 * near); sheet.dot(x(v * near), y, narrow ? 4 : 6); });
        if (!shown.length) return;
        const middle = mean(shown);
        pen.fillStyle = ink("--ink"); pen.fillRect(x(middle) - 1.5, y - size, 3, 2 * size);
        pen.textAlign = "right"; pen.fillText(middle.toFixed(2), wide - (narrow ? 14 : 40), y);
      });
    },
    told: () => (fold ? `Fold ${fold} of ${count}, ${known} rows` : ""),
  };
}
