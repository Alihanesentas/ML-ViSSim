import { element as el } from "./format.js";

export function learn(guide, tour, start) {
  const menu = el("details", {class:"learn-menu"}, el("summary", {}, "Learn"),
    el("div", {}, el("a",{href:"intro.html"},"Intro"),
      start ?? el("a",{href:"index.html?way=1"},"Start learning path"),
      el("a",{href:"simulations.html#way"},"Learning path overview"),
      el("a",{href:guide},"Guide")));
  if (tour) menu.lastChild.append(tour);
  document.addEventListener("click", e => {
    if (!menu.contains(e.target) || e.target.closest("button,a")) menu.open = false;
  });
  menu.onkeydown = e => {
    if (e.key === "Escape") { menu.open = false; menu.firstChild.focus(); e.stopPropagation(); }
  };
  return menu;
}
