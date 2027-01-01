// A part of the guide beside its simulation: guide.html?… leads here with ?guide=<part>&open=<example>.
// The words stand once, in guide.html. This file shows them again next to what they speak of.
import { element } from "./format.js";

const asked = new URLSearchParams(location.search);
/** The part somebody reads, or null. */
export const reading = asked.get("guide");
// A page writes its settings into the address. If they are there already, this is a reload or a copied link.
const fresh = location.hash.length < 2;

/** The address of a page without what changes on it: lab.html?page=curves, playground.html?goal=solve. */
export function pageOf(href) {
  const { pathname, searchParams } = new URL(href, document.baseURI), name = pathname.split("/").at(-1) || "index.html";
  const [key] = ["page", "goal"].filter((one) => searchParams.has(one));
  return key ? `${name}?${key}=${searchParams.get(key)}` : name;
}

/** Where a link to an example leads, so that the words come along. */
export const beside = (link, part) => {
  const href = link.getAttribute("href");
  return `${href}${href.includes("?") ? "&" : "?"}guide=${part}&open=${encodeURIComponent(link.textContent)}`;
};

export const partsOf = (page) => [...page.querySelectorAll("article > section[id]")];

const remember = (part) => { try { localStorage.setItem("guide", part); } catch { /* Then the guide begins at the top. */ } };
export const lastRead = () => { try { return localStorage.getItem("guide"); } catch { return null; } };

function openExample(name) {
  const list = document.getElementById("example"), one = [...list.options].find((option) => option.textContent === name);
  if (!one) return;
  list.value = one.value;
  list.dispatchEvent(new Event("change", { bubbles: true }));
}

/** Marks the example that is open, as long as nobody has changed a setting. The pages empty the list then. */
function markOpen(links) {
  const list = document.getElementById("example"), show = () => {
    const name = list.selectedIndex < 0 ? "" : list.options[list.selectedIndex].textContent;
    for (const link of links) {
      if (link.dataset.here && link.textContent === name) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
    }
  };
  list.addEventListener("change", () => queueMicrotask(show));
  // A page that empties the list tells nobody, so it is looked at after everything one does.
  for (const what of ["input", "click", "keyup"]) document.addEventListener(what, () => setTimeout(show));
}

/** Opens an example as soon as the page has shown something, unless somebody has begun to do something else. */
function openWhenReady(name) {
  let busy = false;
  const setup = document.getElementById("setup"), theirs = () => { busy = true; };
  for (const what of ["pointerdown", "keydown"]) setup.addEventListener(what, theirs, { once: true });
  const look = () => {
    if (busy) return;
    const there = [...document.getElementById("example").options].some((option) => option.textContent === name);
    if (!there || document.body.hasAttribute("aria-busy") || document.querySelector("#stage[inert]")) return setTimeout(look, 100);
    openExample(name);
  };
  look();
}

/** The part that was asked for, below the list of pages. */
export async function showGuide(pages) {
  if (!reading) return;
  const answer = await fetch("guide.html").catch(() => null);
  if (!answer?.ok) return;
  const page = new DOMParser().parseFromString(await answer.text(), "text/html"), parts = partsOf(page);
  const at = parts.findIndex((one) => one.id === reading), part = parts[at];
  if (!part) return;
  remember(reading);
  document.head.append(element("link", { rel: "stylesheet", href: "css/beside.css" }));

  const lead = (to, label, more) => (to ? element("a", { href: beside(to.querySelector(".open a"), to.id), ...more }, label) : "");
  const words = [...document.importNode(part, true).children].filter((one) => one.localName !== "h3");
  const panel = element("section", { class: "way beside", "aria-label": "The guide" },
    element("small", {}, `Guide: ${part.closest("article").querySelector("h2").textContent}`),
    element("h2", {}, part.querySelector("h3").textContent), ...words,
    element("p", { class: "steps" }, lead(parts[at - 1], "Back"), element("a", { href: `guide.html#${part.id}` }, "Whole guide"), lead(parts[at + 1], "Next", { class: "next" })));

  const here = pageOf(location.href), links = [...panel.querySelectorAll(".open a")];
  for (const link of links) {
    const name = link.textContent, same = pageOf(link.getAttribute("href")) === here;
    link.href = beside(link, part.id);
    if (same) link.dataset.here = "yes";
    if (same) link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      openExample(name);
    });
  }
  for (const link of panel.querySelectorAll("a[href^='#']")) link.href = `guide.html${link.getAttribute("href")}`;
  pages.after(panel);
  markOpen(links);
  if (fresh && links.some((link) => link.textContent === asked.get("open"))) openWhenReady(asked.get("open"));
}
