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

/** `onset(value, live)` gets every value; `live` while the handle is being dragged. */
export function slider(setting, value, onset) {
  const { low, high, whole, label } = setting, { value: valueAt, part } = scale(setting);
  const drag = element("input", { type: "range", min: 0, max: 1, step: whole ? 1 / (high - low) : 0.001, value: part(value), "aria-label": `${label}, slider`, "aria-valuetext": value });
  const exact = element("input", { type: "number", min: low, max: high, step: whole ? 1 : "any", required: true, value, "aria-label": label });
  const row = element("div", { class: "setting", "data-name": setting.name }, element("span", {}, label), exact, drag);
  let last = value, committed = value;
  function record(next) {
    if (committed === next) return;
    row.dispatchEvent(new CustomEvent("lab-edit", { bubbles:true,
      detail:{ id:setting.name, label, before:committed, after:next } }));
    committed = next;
  }
  drag.addEventListener("change", e => { if (e.isTrusted) record(exact.valueAsNumber); });
  exact.ondblclick = () => exact.select();
  exact.onpointerdown = event => {
    if (event.button !== 0) return;
    if (event.pointerType === "touch" && document.activeElement === exact) return;
    const x = event.clientX, start = part(last);
    let moved = false;
    exact.setPointerCapture(event.pointerId);
    exact.onpointermove = e => {
      if (!moved && Math.abs(e.clientX-x) < 4) return;
      moved = true;
      drag.value = start + (e.clientX-x)/(e.shiftKey ? 1600 : 240);
      drag.dispatchEvent(new Event("input"));
    };
    exact.onlostpointercapture = () => {
      exact.onpointermove = null;
      if (moved) record(last);
    };
  };
  const set = (next, live) => {
    if (next === last && live) return;
    last = next;
    drag.setAttribute("aria-valuetext", next);
    onset(next, live);
  };
  drag.addEventListener("input", () => {
    fill(drag);
    exact.value = valueAt(drag.valueAsNumber);
    set(exact.valueAsNumber, true);
  });
  exact.addEventListener("change", event => {
    if (!exact.reportValidity()) return;
    if (event.isTrusted) record(exact.valueAsNumber);
    else committed = exact.valueAsNumber;
    drag.value = part(exact.valueAsNumber);
    fill(drag);
    set(exact.valueAsNumber, false);
  });
  fill(drag);
  return row;
}
