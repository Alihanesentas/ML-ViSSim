// The simulations of the web client. A new one is one more line here.
import { element } from "./format.js";

const PAGES = {
  "Going downhill": [["index.html", "Two numbers"], ["race.html", "All algorithms"], ["compare-surfaces.html", "Side by side"]],
  "Learning from examples": [["borders.html", "Drawing borders"], ["lab.html?page=curves", "Curves and doubt"], ["lab.html?page=tables", "Filling the holes"]],
  "Finding order": [["clusters.html", "Finding groups"], ["lab.html?page=nearness", "Groups by nearness"], ["lab.html?page=dimensions", "Many directions to two"], ["lab.html?page=ties", "Known by their friends"]],
  "Neural networks": [["network.html", "Whole network"], ["lab.html?page=digits", "Reading digits"], ["lab.html?page=memory", "Networks with a memory"], ["attention.html", "Attention"], ["lab.html?page=patterns", "Remembering pictures"]],
  "Making something new": [["diffusion.html", "Diffusion"], ["gan.html", "Two rivals"], ["lab.html?page=making", "Where points come from"]],
  "Learning by trying": [["maze.html", "Learning agent"], ["lab.html?page=world", "Seven ways to act"], ["lab.html?page=bandits", "Try or stay"]],
  "Following in time": [["lab.html?page=tracking", "Following the unseen"]],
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
