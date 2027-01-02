// A slider with a number next to it. Dragging changes the picture at once, typing gives every digit.
import { element } from "./format.js";

/** Colour the part of a slider up to its handle. */
export function fill(range) {
  const { min, max, valueAsNumber } = range;
  range.style.setProperty("--fill", `${(100 * (valueAsNumber - min)) / (max - min || 1)}%`);
}

/** Where a value stands on the slider, from 0 to 1, and back. `fine` gives small values more room. */
export function scale({ low, high, whole, fine }) {
  const curve = !fine ? [(p) => low + (high - low) * p, (v) => (v - low) / (high - low)]
    : low > 0 ? [(p) => low * (high / low) ** p, (v) => Math.log(v / low) / Math.log(high / low)]
      : [(p) => high * p ** 3, (v) => Math.cbrt(v / high)];
  const round = whole ? Math.round : (v) => Number(v.toPrecision(3));
  return { value: (part) => Math.min(Math.max(round(curve[0](part)), low), high), part: curve[1] };
}

/** The smallest and the largest value that can be typed in. They go further than the slider where the calculation does. */
export const ends = ({ low, high, least, most }) => [least ?? low, most ?? high];

/** `onset(value, live)` gets every value; `live` while the handle is being dragged. */
export function slider(setting, value, onset) {
  const { low, high, whole, label, why } = setting, [least, most] = ends(setting), { value: valueAt, part } = scale(setting);
  // A value beyond the slider leaves its handle at the end.
  const place = (v) => part(Math.min(Math.max(v, low), high));
  const drag = element("input", { type: "range", min: 0, max: 1, step: whole ? 1 / (high - low) : 0.001, value: place(value), "aria-label": `${label}, slider`, "aria-valuetext": value });
  const exact = element("input", { type: "number", min: least, max: most, step: whole ? 1 : "any", required: true, value, "aria-label": label });
  const row = element("div", { class: "setting", "data-name": setting.name }, element("span", {}, label), exact, drag);
  let last = value;
  const beyond = () => row.classList.toggle("beyond", last < low || last > high);
  const set = (next, live) => {
    if (next === last && live) return;
    last = next;
    beyond();
    drag.setAttribute("aria-valuetext", next);
    onset(next, live);
  };
  drag.addEventListener("input", () => {
    fill(drag);
    exact.setCustomValidity("");
    exact.value = valueAt(drag.valueAsNumber);
    set(exact.valueAsNumber, true);
  });
  exact.addEventListener("input", () => exact.setCustomValidity(""));
  exact.addEventListener("change", () => {
    const { rangeUnderflow, rangeOverflow } = exact.validity;
    if (rangeUnderflow || rangeOverflow) exact.setCustomValidity(`${rangeOverflow ? `At most ${most}` : `At least ${least}`}${why ? `: ${why}` : ""}.`);
    if (!exact.reportValidity()) return;
    drag.value = place(exact.valueAsNumber);
    fill(drag);
    set(exact.valueAsNumber, false);
  });
  fill(drag);
  beyond();
  return row;
}
