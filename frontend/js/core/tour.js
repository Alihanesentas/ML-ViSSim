// A short tour of a page: one card after the other, each next to the part it speaks of.
import { element } from "./format.js";
import { reading } from "./guide.js";
import { onTheWay } from "./way.js";

/** Whether somebody has seen the tour of a page. A browser may refuse to remember that. */
const seen = (name) => { try { return localStorage.getItem(`tour-${name}`) !== null; } catch { return true; } };
const remember = (name) => { try { localStorage.setItem(`tour-${name}`, "seen"); } catch { /* It is offered again next time. */ } };

/**
 * steps: [selector, title, text, what to do when it is shown]
 * unasked: whether a first visit is told that there is a tour. The button in the title opens it at any time.
 * Who comes along the way or from the guide is told one thing already, so there it waits to be asked.
 */
export function offerTour(name, steps, unasked) {
  const button = document.getElementById("tour");
  button.addEventListener("click", () => show(name, steps));
  if (unasked && !onTheWay() && !reading && !seen(name) && !seen("note")) tell(button);
}

/** Says once, on the first page somebody opens, that every page has a tour. It takes no focus and covers nothing. */
function tell(button) {
  remember("note");
  const note = element("aside", { id: "tour-note", "aria-label": "Tour of this page" },
    element("p", {}, "There is a tour of this page."),
    element("button", { type: "button", onclick: () => button.click() }, "Start tour"),
    element("button", { type: "button", "aria-label": "Close this note", onclick: () => note.remove() }, "×"));
  button.addEventListener("click", () => note.remove(), { once: true });
  button.closest("header").after(note);
}

let close = () => {};
function show(name, steps) {
  close();
  remember(name);
  const before = document.activeElement;
  let at = -1;
  const ring = element("div", { id: "ring" });
  const title = element("h2", { id: "card-title" }), text = element("p"), count = element("span");
  const back = element("button", { type: "button", onclick: () => go(at - 1) }, "Back");
  const next = element("button", { type: "button", class: "next", onclick: () => (at === steps.length - 1 ? close() : go(at + 1)) });
  const skip = element("button", { type: "button", onclick: () => close() }, "Skip");
  const card = element("section", { id: "card", role: "dialog", "aria-labelledby": "card-title" }, title, element("div", { style: "display:block", "aria-live": "polite" }, text), element("div", {}, count, skip, back, next));

  /** Where a part can be folded, the step names both forms, and the one that is there counts. */
  const partOf = (step) => { const all = [...document.querySelectorAll(steps[step][0])]; return all.find((one) => one.offsetWidth) ?? all[0]; };
  const place = () => {
    const box = partOf(at).getBoundingClientRect(), { offsetWidth: width, offsetHeight: height } = card, gap = 12;
    Object.assign(ring.style, { left: `${box.left}px`, top: `${box.top}px`, width: `${box.width}px`, height: `${box.height}px` });
    const middle = (from, size, room) => Math.min(Math.max(from, gap), room - size - gap);
    const x = middle(box.left, width, innerWidth), y = middle(box.top, height, innerHeight);
    const places = [[box.right + gap, y], [box.left - gap - width, y], [x, box.bottom + gap], [x, box.top - gap - height]];
    // A part that fills the window leaves no room beside it. Then the card lies on its lower corner.
    const [left, top] = places.find(([a, b]) => a >= gap && b >= gap && a + width <= innerWidth - gap && b + height <= innerHeight - gap) ?? [middle(box.right - width - gap, width, innerWidth), middle(box.bottom - height - gap, height, innerHeight)];
    Object.assign(card.style, { left: `${left}px`, top: `${top}px` });
  };
  let later = [];
  const watcher = new ResizeObserver(() => place());
  /** Bring the part into sight. On a phone the card covers the lower end of the window. */
  const look = () => {
    const target = partOf(at), { top, bottom } = target.getBoundingClientRect(), covered = card.offsetWidth > innerWidth - 40 ? card.offsetHeight + 20 : 0;
    if (top < 0 || bottom > innerHeight - covered) target.scrollIntoView({ block: "start" });
  };
  const go = (to) => {
    at = to;
    const [, heading, words, act] = steps[at];
    title.textContent = heading;
    text.textContent = words;
    count.textContent = `${at + 1} of ${steps.length}`;
    back.hidden = at === 0;
    skip.hidden = at === steps.length - 1;
    next.textContent = at === steps.length - 1 ? "Done" : "Next";
    act?.();
    // Its numbers go on changing, and so may its height.
    watcher.disconnect();
    watcher.observe(partOf(at));
    look();
    place();
    later.forEach(clearTimeout);
    // The page may still move while its pictures and numbers arrive, longer on a slow computer.
    later = [250, 1000].map((wait) => setTimeout(() => { look(); place(); }, wait));
    next.focus({ preventScroll: true });
  };
  const key = (event) => { if (event.key === "Escape") close(); };
  close = () => {
    close = () => {};
    later.forEach(clearTimeout);
    watcher.disconnect();
    ring.remove();
    card.remove();
    removeEventListener("scroll", place, true);
    removeEventListener("resize", place);
    removeEventListener("keydown", key);
    before?.focus?.({ preventScroll: true });
  };
  addEventListener("scroll", place, true);
  addEventListener("resize", place);
  addEventListener("keydown", key);
  document.body.append(ring, card);
  go(0);
}
