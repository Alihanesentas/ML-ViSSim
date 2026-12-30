// All simulations in pictures. It needs no backend, so it is there at once.
import { isLight, onTheme } from "../core/theme.js";
import { element } from "../core/format.js";
import { PAGES } from "../core/pages.js";
import { AFTER, WAY, reached, wayTo } from "../core/way.js";

// Every picture is there twice, once for each look.
const sourceOf = (picture) => `assets/gallery/${picture}${isLight() ? "-light" : ""}.webp`;
onTheme(() => { for (const image of document.querySelectorAll("[data-picture]")) image.src = sourceOf(image.dataset.picture); });

const card = ([href, name, picture, text]) => element("a", { class: "card", href },
  element("img", { src: sourceOf(picture), "data-picture": picture, alt: "", width: 640, height: 400, loading: "lazy" }), element("h2", {}, name), element("p", {}, text));
document.querySelector("#simulations").replaceChildren(...Object.entries(PAGES).map(([group, pages]) => element("section", { class: "topic" },
  element("header", {}, element("h3", {}, group), ...(AFTER[group] ? [element("small", {}, `easy after step ${AFTER[group]}`)] : [])), element("div", {}, ...pages.map(card)))));

const names = Object.fromEntries(Object.values(PAGES).flat().map(([href, name]) => [href, name])), seen = reached(), on = document.querySelector("#go-on");
document.querySelector("#way ol").replaceChildren(...WAY.map(([href, , idea], i) => element("li", {},
  element("a", { href: wayTo(i + 1), class: i < seen ? "seen" : "" }, element("b", {}, idea), element("small", {}, i < seen ? `${names[href]} · opened` : names[href])))));
if (seen > 0 && seen < WAY.length) {
  on.href = wayTo(seen + 1);
  on.textContent = `Go on with step ${seen + 1}`;
}
// The cards came after the page, so a link to a part of it has to look again.
if (location.hash === "#simulations") document.querySelector("#simulations").scrollIntoView();
