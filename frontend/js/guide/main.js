// The guide as one page: its contents, the pictures beside its parts, and the list of words at its end.
import { element } from "../core/format.js";
import { beside, lastRead, pageOf, partsOf } from "../core/guide.js";
import { PAGES } from "../core/pages.js";
import { isLight, onTheme } from "../core/theme.js";

const pages = new Map(Object.values(PAGES).flat().map(([href, name, picture]) => [href, { name, picture }]));
const parts = partsOf(document), chapters = [...document.querySelectorAll("main > article")];

// ---- Every link to an example takes its part of the guide along, and says to which page it leads.

// Every picture is there twice, as in the gallery.
const sourceOf = (picture) => `assets/gallery/${picture}${isLight() ? "-light" : ""}.webp`;
onTheme(() => { for (const image of document.querySelectorAll("figure img")) image.src = sourceOf(image.dataset.picture); });

let before = null;
for (const part of parts) {
  let named = null;
  for (const link of part.querySelectorAll(".open a")) {
    const page = pageOf(link.href), { name, picture } = pages.get(page);
    if (page !== named) link.before(element("small", {}, name));
    named = page;
    // The picture of a page stands where the page comes up for the first time in a row.
    if (page !== before && !part.querySelector("figure")) part.querySelector("h3").after(element("figure", {}, element("a", { href: beside(link, part.id), tabindex: -1, "aria-hidden": "true" }, element("img", { src: sourceOf(picture), "data-picture": picture, alt: "", width: 640, height: 400, loading: "lazy" }))));
    before = page;
  }
  for (const link of part.querySelectorAll(".open a")) link.href = beside(link, part.id);
}

// ---- Where a word is explained

const found = [...document.querySelectorAll("dfn")].map((word) => ({ word: word.textContent, part: word.closest("section, article") })).sort((a, b) => a.word.localeCompare(b.word, "en", { sensitivity: "base" }));
if (parts.length) document.querySelector("main").append(element("article", { id: "words" }, element("h2", {}, "Where a word is explained"),
  element("ul", { class: "words" }, ...found.map(({ word, part }) => element("li", {}, element("a", { href: `#${part.id}` }, word[0].toUpperCase() + word.slice(1)))))));

// ---- The contents, with the parts of the chapter one is in

const title = (one) => one.querySelector("h2, h3").textContent;
const entries = [...chapters, document.getElementById("words")].map((chapter) => ({ chapter, item: element("li", {}, element("a", { href: `#${chapter.id}` }, title(chapter)), element("ol", {}, ...partsOf(document).filter((part) => part.parentElement === chapter).map((part) => element("li", {}, element("a", { href: `#${part.id}` }, title(part)))))) }));
const wide = matchMedia("(min-width: 901px)"), box = element("details", { open: wide.matches }, element("summary", {}, "Contents"), element("ol", {}, ...entries.map(({ item }) => item)));
document.getElementById("contents").replaceChildren(box);
wide.addEventListener("change", () => { box.open = wide.matches; });
box.addEventListener("click", ({ target }) => { if (target.closest("a") && !wide.matches) box.open = false; });

/** Marks the last heading above the upper third of the window. */
function mark() {
  const headings = [...chapters, ...parts, document.getElementById("words")], line = innerHeight / 3;
  let now = headings[0];
  for (const one of headings) { const { top } = one.getBoundingClientRect(); if (top <= line && one.compareDocumentPosition(now) & Node.DOCUMENT_POSITION_PRECEDING) now = one; }
  for (const link of box.querySelectorAll("a")) {
    const here = link.hash === `#${now.id}`;
    if (here) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
  }
  for (const { chapter, item } of entries) item.classList.toggle("now", chapter === now.closest("article"));
}
let waiting = false;
addEventListener("scroll", () => {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(() => { waiting = false; mark(); });
}, { passive: true });

// ---- Back to where one was

const kept = parts.find((part) => part.id === lastRead());
if (kept) document.querySelector(".lead").after(element("p", { class: "kept" }, "Last opened: ", element("a", { href: `#${kept.id}` }, title(kept))));

// The list of pages asks for the part about a page. A link to a part has to look again, since the pictures came after it.
const wanted = new URLSearchParams(location.search).get("for");
const goal = wanted ? parts.find((part) => [...part.querySelectorAll(".open a")].some((link) => pageOf(link.href) === wanted)) : location.hash.length > 1 && document.getElementById(location.hash.slice(1));
// The typeface comes later and moves everything below it. Whoever has begun to scroll by then stays where they are.
let moved = false;
for (const what of ["wheel", "touchstart", "keydown", "pointerdown"]) addEventListener(what, () => { moved = true; }, { once: true, passive: true });
const go = () => { if (!moved) goal?.scrollIntoView?.(); mark(); };
go();
Promise.all([document.fonts.ready, new Promise((done) => { if (document.readyState === "complete") done(); else addEventListener("load", done, { once: true }); })]).then(go);
