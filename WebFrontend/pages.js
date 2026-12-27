// The simulations of the web client. A new one is one more line here.
import { element } from "./format.js";

const PAGES = {
  "Going downhill": [["index.html", "Two numbers"], ["race.html", "All algorithms"], ["compare-surfaces.html", "Side by side"]],
  "Learning from examples": [["borders.html", "Drawing borders"], ["lab.html?page=curves", "Curves and doubt"]],
  "Finding order": [["clusters.html", "Finding groups"], ["lab.html?page=nearness", "Groups by nearness"], ["lab.html?page=dimensions", "Many directions to two"]],
  "Neural networks": [["network.html", "Whole network"], ["attention.html", "Attention"]],
  "Making something new": [["diffusion.html", "Diffusion"], ["gan.html", "Two rivals"]],
  "Learning by trying": [["maze.html", "Learning agent"]],
};

/** Fills the navigation: the open page, and a list of all of them below it. */
export function showPages() {
  const here = location.pathname.split("/").at(-1) || "index.html", page = new URLSearchParams(location.search).get("page");
  const open = here === "lab.html" ? `${here}?page=${page ?? "curves"}` : here;
  const all = Object.values(PAGES).flat(), [, title] = all.find(([href]) => href === open) ?? [null, "Pages"];
  const menu = element("details", {},
    element("summary", {}, element("span", {}, title), element("small", {}, `all ${all.length}`)),
    element("div", {}, ...Object.entries(PAGES).map(([name, pages]) => element("section", {}, element("h2", {}, name),
      ...pages.map(([href, label]) => element("a", { href, "aria-current": href === open ? "page" : false }, label))))));
  document.querySelector(".pages").replaceChildren(menu);
  document.addEventListener("click", ({ target }) => { if (!menu.contains(target)) menu.open = false; });
  menu.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    event.stopPropagation();
    menu.open = false;
    menu.firstChild.focus();
  });
}
