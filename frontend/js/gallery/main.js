// All simulations in pictures. It needs no backend, so it is there at once.
import { isLight, onTheme } from "../core/theme.js";
import { element } from "../core/format.js";
import { PAGES, slug } from "../core/pages.js";
import { AFTER, WAY, reached, wayTo } from "../core/way.js";

// Every picture is there twice, once for each look.
const sourceOf = (picture) => `assets/gallery/${picture}${isLight() ? "-light" : ""}.webp`;
onTheme(() => { for (const image of document.querySelectorAll("[data-picture]")) image.src = sourceOf(image.dataset.picture); });

const card = ([href, name, picture, text]) => element("a", { class: "card", href },
  element("img", { src: sourceOf(picture), "data-picture": picture, alt: "", width: 640, height: 400, loading: "lazy" }), element("h2", {}, name), element("p", {}, text));
const groups = Object.entries(PAGES), total = groups.reduce((sum, [, pages]) => sum + pages.length, 0);
document.querySelector("#simulations").replaceChildren(...groups.map(([group, pages]) => element("section", { class: "topic", "data-category": slug(group) },
  element("header", {}, element("h3", {}, group), ...(AFTER[group] ? [element("small", {}, `After step ${AFTER[group]} of the introduction`)] : [])), element("div", {}, ...pages.map(card)))));

// The chosen category stands in the address, so that a link leads to it and the button Back works.
const link = (category, name, count) => element("a", { href: category ? `?category=${category}` : location.pathname, "data-category": category }, name, " ", element("small", {}, count));
document.querySelector("#categories").replaceChildren(link("", "All", total), ...groups.map(([group, pages]) => link(slug(group), group, pages.length)));
function choose() {
  const asked = new URLSearchParams(location.search).get("category"), category = groups.some(([group]) => slug(group) === asked) ? asked : "";
  for (const topic of document.querySelectorAll(".topic")) topic.hidden = !!category && topic.dataset.category !== category;
  for (const one of document.querySelectorAll("#categories a")) {
    if (one.dataset.category !== category) one.removeAttribute("aria-current");
    else one.setAttribute("aria-current", "true");
  }
  // The introduction and the title of the list belong to the view of everything.
  document.querySelector("#way").hidden = document.querySelector("#all").hidden = !!category;
  // On a phone the categories are one long line.
  document.querySelector("#categories [aria-current]").scrollIntoView({ block: "nearest", inline: "nearest" });
}
document.querySelector("#categories").addEventListener("click", (event) => {
  const to = event.target.closest("a");
  // A click that asks for a new tab gets one.
  if (!to || event.ctrlKey || event.metaKey || event.shiftKey || event.button) return;
  event.preventDefault();
  if (!to.hasAttribute("aria-current")) history.pushState(null, "", to.href);
  choose();
  const list = document.querySelector("#simulations");
  if (list.getBoundingClientRect().top < 0) list.scrollIntoView();
});
addEventListener("popstate", choose);
choose();

const names = Object.fromEntries(Object.values(PAGES).flat().map(([href, name]) => [href, name])), seen = reached(), on = document.querySelector("#go-on");
document.querySelector("#way ol").replaceChildren(...WAY.map(([href, , idea], i) => element("li", {},
  element("a", { href: wayTo(i + 1), class: i < seen ? "seen" : "" }, element("b", {}, idea), element("small", {}, i < seen ? `${names[href]} · opened` : names[href])))));
if (seen > 0 && seen < WAY.length) {
  on.href = wayTo(seen + 1);
  on.textContent = `Continue with step ${seen + 1}`;
}
// The cards came after the page, so a link to a part of it has to look again.
if (location.hash === "#simulations") document.querySelector("#simulations").scrollIntoView();
