import { learn } from "../core/learn.js";
import { matchesExperiment } from "../core/search.js";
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

// The same pages as names alone, all of them in one window, and the picture of the one that is pointed at.
const shown = document.querySelector("#shown"), described = Object.fromEntries(Object.values(PAGES).flat().map((page) => [page[0], page]));
function show([href, name, picture, text]) {
  if (shown.getAttribute("href") === href && shown.firstChild) return;
  shown.href = href;
  shown.replaceChildren(element("img", { src: sourceOf(picture), "data-picture": picture, alt: "", width: 640, height: 400 }), element("span", {}, element("b", {}, name), text));
}
show(groups[0][1][0]);
document.querySelector("#index").replaceChildren(...groups.map(([group, pages]) => element("section", {}, element("h3", {}, element("a", { href: `?category=${slug(group)}` }, group, " ", element("small", {}, pages.length))), ...pages.map(([href, name]) => element("a", { href }, name)))));
for (const kind of ["pointerover", "focusin"]) document.querySelector("#index").addEventListener(kind, ({ target }) => { const page = described[target.getAttribute?.("href")]; if (page) show(page); });

// The chosen category stands in the address, so that a link leads to it and the button Back works.
const link = (category, name, count) => element("a", { href: category ? `?category=${category}` : location.pathname, "data-category": category }, name, " ", element("small", {}, count));
document.querySelector("#categories").replaceChildren(link("", "All", total), ...groups.map(([group, pages]) => link(slug(group), group, pages.length)),
  element("span", { class: "view", role: "group", "aria-label": "Show as" }, element("a", { href: location.pathname, "data-view": "names" }, "Names"), element("a", { href: "?view=pictures", "data-view": "pictures" }, "Pictures")));
function choose() {
  const asked = new URLSearchParams(location.search).get("category"), category = groups.some(([group]) => slug(group) === asked) ? asked : "";
  const pictures = !!category || new URLSearchParams(location.search).get("view") === "pictures";
  document.querySelector("#index").hidden = shown.hidden = pictures;
  document.body.classList.toggle("in-pictures", pictures);
  for (const one of document.querySelectorAll("#categories .view a")) one.toggleAttribute("data-on", (one.dataset.view === "pictures") === pictures);
  for (const topic of document.querySelectorAll(".topic")) topic.hidden = !!category && topic.dataset.category !== category;
  for (const one of document.querySelectorAll("#categories > a")) {
    if (one.dataset.category !== category) one.removeAttribute("aria-current");
    else one.setAttribute("aria-current", "true");
  }
  // The introduction and the title of the list belong to the view of everything.
  document.querySelector("#way").hidden = !!category;
  document.querySelector("#all").hidden = !!category || !pictures;
  document.querySelector("#simulations").hidden = !pictures;
  // On a phone the categories are one long line.
  document.querySelector("#categories [aria-current]").scrollIntoView({ block: "nearest", inline: "nearest" });
}
for (const list of document.querySelectorAll("#categories, #index h3")) list.addEventListener("click", (event) => {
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


document.querySelector(".actions").prepend(learn("guide.html", null, on));
const search = document.querySelector("#find-lab"), results = document.querySelector("#matches");
function searchLibrary() {
  const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  results.hidden = !terms.length;
  results.replaceChildren();
  if (!terms.length) { show(groups[0][1][0]); return; }
  const found = groups.flatMap(([topic, pages]) => pages.filter(page => matchesExperiment(search.value,page,topic))
    .map(page => [topic,page]));
  results.append(element("p",{role:"status"},found.length ? `${found.length} results` : "No matches. Try a broader topic or clear the search."));
  for (const [topic,page] of found) {
    const preview = () => show(page);
    results.append(element("a",{href:page[0],onfocus:preview,onpointerenter:preview},page[1],element("small",{},topic)));
  }
  if (found.length) show(found[0][1]);
}
search.oninput = searchLibrary;
search.onkeydown = e => {
  if (e.key === "Enter") results.querySelector("a")?.click();
  if (e.key === "ArrowDown" && results.querySelector("a")) {
    e.preventDefault();
    results.querySelector("a").focus();
  }
};
results.onkeydown = e => {
  if (e.key === "Escape") { search.focus(); search.select(); }
  if (!["ArrowDown","ArrowUp"].includes(e.key)) return;
  e.preventDefault();
  const next = e.key === "ArrowDown" ? e.target.nextElementSibling : e.target.previousElementSibling;
  if (next?.matches("a")) next.focus();
  else search.focus();
};
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); search.select(); search.focus(); }
});
