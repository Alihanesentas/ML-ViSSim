// The simulations of the web client. A new one is one more line here.
import { element } from "./format.js";

const PAGES = [
  ["index.html", "Two numbers"],
  ["race.html", "All algorithms"],
  ["network.html", "Whole network"],
  ["maze.html", "Learning agent"],
  ["compare-surfaces.html", "Side by side"],
  ["borders.html", "Drawing borders"],
  ["clusters.html", "Finding groups"],
  ["diffusion.html", "Diffusion"],
  ["gan.html", "Two rivals"],
  ["attention.html", "Attention"],
];

/** Fills the navigation of the page, with the open page marked. */
export function showPages() {
  const open = location.pathname.split("/").at(-1) || "index.html";
  document.querySelector(".pages").replaceChildren(
    ...PAGES.map(([href, name]) => element("a", { href, "aria-current": href === open ? "page" : false }, element("span", {}, name))),
  );
}
