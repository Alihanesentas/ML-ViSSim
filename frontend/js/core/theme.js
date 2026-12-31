// Dark or light. All colours stand in the style sheets as variables; what is drawn on a canvas reads them from there.
import { drawing, element } from "./format.js";

const root = document.documentElement, listeners = [];

export const isLight = () => root.dataset.theme === "light";

/** Called whenever the look has changed: whoever keeps a colour reads it again, and draws. */
export function onTheme(change) { listeners.push(change); }

/** A colour of the page as [red, green, blue], each up to 255. Variables that stand for others are followed. */
export function cssColor(name) {
  const digits = getComputedStyle(root).getPropertyValue(name).trim().replace(/^#(.)(.)(.)$/, "#$1$1$2$2$3$3");
  return [1, 3, 5].map((k) => parseInt(digits.slice(k, k + 2), 16));
}

const button = element("button", { type: "button", id: "theme", "aria-label": "Light theme", title: "Dark or light", onclick: () => setTheme(!isLight()) },
  drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18" }), drawing("path", { class: "half", d: "M12 3a9 9 0 0 1 0 18z" })));

function show() {
  button.setAttribute("aria-pressed", String(isLight()));
  document.querySelector("meta[name=theme-color]")?.setAttribute("content", getComputedStyle(root).getPropertyValue("--page").trim());
}

export function setTheme(light) {
  if (light) root.dataset.theme = "light";
  else delete root.dataset.theme;
  try { localStorage.setItem("theme", light ? "light" : "dark"); } catch { /* Then the next visit begins dark. */ }
  show();
  for (const change of listeners) change();
}

const tour = document.getElementById("tour");
if (tour) tour.before(button);
else document.querySelector(".top")?.append(button);
show();
