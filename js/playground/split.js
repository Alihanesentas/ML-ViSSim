// How the rows are shared out: one bar whose borders can be moved, with the share and the rows of every part below it.
// The share of the training rows is what the others leave.
import { element } from "../core/format.js";

const NAMES = { train: "Train", validation: "Validation", test: "Test" };
// In percent: what is left to learn from at least, how much each of the others may take, and the smallest test.
const TRAIN = 20, MOST = 50, TEST = 5;
/** Fewer rows than this say nothing. The backend refuses such a part. */
const FEWEST = 5;
/** How near a border has to be to be taken, in pixels: with a finger, and with a mouse. */
const NEAR = { touch: 28, mouse: 14 };

const within = (v, low, high) => Math.min(Math.max(v, low), high);
/** A half goes to the even number, as in Python, so that the page counts the rows as the backend does. */
const round = (v) => { const up = Math.round(v); return v % 1 === 0.5 && up % 2 ? up - 1 : up; };

/** How many rows every part has. */
export function counted(rows, { validation, test }, held) {
  const tested = held ? Math.max(1, round((test / 100) * rows)) : 0, checked = round((validation / 100) * rows);
  return { train: rows - checked - tested, validation: checked, test: tested };
}

/** Moves the border before a part to a place from 0 to 100. `from` are the shares when somebody took hold of it. */
export function moved(from, part, place) {
  if (part === "validation") return { ...from, validation: within(100 - from.test - place, 0, Math.min(MOST, 100 - TRAIN - from.test)) };
  const test = within(100 - place, TEST, MOST), rest = 100 - test;
  // Without validation rows the training ones make room. With them these do, and the training ones only when none are left.
  if (!from.validation) return { validation: 0, test };
  return { validation: Math.min(MOST, rest - within(100 - from.validation - from.test, TRAIN, rest)), test };
}

/**
 * parts: which of "validation" and "test" can be set. shares: { validation, test } in percent. note: a line below, if there is one
 * onset(shares): somebody has let go of a border or typed a number. curves(): shows what the validation rows say
 */
export function splitOf({ rows, parts, shares, note, onset, curves }) {
  const names = ["train", ...parts], held = parts.includes("test"), able = (name) => parts.includes(name);
  let now = { validation: able("validation") ? shares.validation : 0, test: held ? shares.test : 0 }, told = JSON.stringify(now);
  const share = (name) => (name === "train" ? 100 - now.validation - now.test : now[name]), places = () => ({ validation: share("train"), test: 100 - now.test });
  const pieces = names.map((name) => element("i", { class: name })), borders = parts.map((part, k) => element("b", { role: "slider", tabindex: 0, "data-part": part, "aria-label": `Border between ${NAMES[names[k]].toLowerCase()} and ${part}`, "aria-valuemin": 0, "aria-valuemax": 100 }));
  const bar = element("div", { class: "split-bar" }, ...pieces, ...borders), counts = {}, boxes = {};
  const cells = names.map((name) => {
    counts[name] = element("small", {});
    boxes[name] = name === "train" ? element("output", {}) : element("input", { type: "number", step: 1, required: true, "aria-label": `${NAMES[name]} share in percent` });
    if (name !== "train") boxes[name].addEventListener("change", ({ target }) => { if (target.reportValidity()) { now = { ...now, [name]: target.valueAsNumber }; done(); } });
    return element("div", { class: name }, element("span", {}, NAMES[name]), element("span", { class: "share" }, boxes[name], " %"), counts[name]);
  });
  const more = curves ? element("button", { type: "button", class: "text", title: "Opens the screen Loss with both curves", onclick: curves }, "Show the train and validation cost") : null;
  const all = element("div", { class: "split", "data-name": "split", role: "group", "aria-label": "Split of the rows" }, element("span", {}, "Split of the rows"), bar, element("div", { class: "split-parts" }, ...cells), ...(note ? [element("p", { class: "hint" }, note)] : []), ...(more ? [more] : []));

  function draw() {
    const count = counted(rows, now, held), at = places();
    names.forEach((name, k) => {
      const some = count[name], few = some < FEWEST && (name !== "validation" || now.validation > 0) && now.validation > 0;
      pieces[k].style.width = `${share(name)}%`;
      boxes[name].value = share(name);
      counts[name].textContent = `${some.toLocaleString("en")} ${some === 1 ? "row" : "rows"}${few ? ", too few" : ""}`;
      counts[name].classList.toggle("few", few);
    });
    if (boxes.validation) Object.assign(boxes.validation, { min: 0, max: Math.min(MOST, 100 - TRAIN - now.test) });
    if (boxes.test) Object.assign(boxes.test, { min: TEST, max: Math.min(MOST, 100 - TRAIN - now.validation) });
    for (const border of borders) {
      const { part } = border.dataset;
      border.style.left = `${at[part]}%`;
      border.setAttribute("aria-valuenow", at[part]);
      border.setAttribute("aria-valuetext", names.map((name) => `${NAMES[name]} ${share(name)} %`).join(", "));
    }
    if (more) more.hidden = !now.validation;
  }
  function done() {
    draw();
    const next = JSON.stringify(now);
    if (next === told) return;
    told = next;
    onset({ ...now });
  }

  bar.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    const { left, width } = bar.getBoundingClientRect(), from = { ...now }, begun = event.clientX, at = places();
    const near = borders.map(({ dataset: { part } }) => ({ part, off: Math.abs(left + (at[part] / 100) * width - begun) })).sort((a, b) => a.off - b.off), [first] = near;
    if (first.off > (NEAR[event.pointerType] ?? NEAR.mouse)) return;
    // Without validation rows both borders lie on each other. Then the way that somebody draws says which one is meant.
    let part = near.length > 1 && at.validation === at.test ? null : first.part;
    if (part) borders.find((one) => one.dataset.part === part).focus({ preventScroll: true });
    bar.setPointerCapture(event.pointerId);
    const move = ({ clientX }) => {
      const way = clientX - begun;
      if (!part && Math.abs(way) < 3) return;
      part ??= way < 0 ? "validation" : "test";
      now = moved(from, part, Math.round(at[part] + (100 * way) / width));
      draw();
    };
    const end = ({ type }) => {
      bar.removeEventListener("pointermove", move);
      for (const what of ["pointerup", "pointercancel"]) bar.removeEventListener(what, end);
      // A finger that began to scroll the page did not mean the border.
      if (type === "pointercancel") now = from;
      done();
    };
    bar.addEventListener("pointermove", move);
    for (const what of ["pointerup", "pointercancel"]) bar.addEventListener(what, end);
  });
  bar.addEventListener("keydown", (event) => {
    const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -10, PageUp: 10 }[event.key], part = event.target.dataset?.part;
    if (!by || !part) return;
    event.preventDefault();
    event.stopPropagation();
    now = moved(now, part, places()[part] + by);
    done();
  });
  draw();
  return all;
}
