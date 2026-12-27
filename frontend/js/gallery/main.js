// All simulations in pictures. It needs no backend, so it is there at once.
import { element } from "../core/format.js";
import { PAGES } from "../core/pages.js";

document.querySelector("#simulations").replaceChildren(...Object.entries(PAGES).flatMap(([group, pages]) => pages.map(([href, name, picture, text]) => element("a", { class: "card", href },
  element("img", { src: `assets/gallery/${picture}.webp`, alt: "", width: 640, height: 400, loading: "lazy" }),
  element("div", {}, element("small", {}, group), element("h2", {}, name), element("p", {}, text))))));
