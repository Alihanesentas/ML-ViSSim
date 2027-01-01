// A page that stands by itself has no desk and so no screen Math. The equations of its step are folded up below its results, drawn by
// that same screen. They bring their own style, and nothing of it reaches the page.
import { maths } from "../screens/maths.js";
import { element } from "./format.js";

/** told(): what the page shows now, as core/told.js has it */
export function mathBeside(host, told) {
  const root = element("div", { class: "math-beside" }), room = element("div", { class: "screen" }), said = element("p", {});
  const fold = element("details", { id: "math-beside" }, element("summary", {}, "Equations of this step"), root), { title } = document;
  const inside = root.attachShadow({ mode: "open" });
  inside.append(...["playground", "workspace", "look"].map((name) => element("link", { rel: "stylesheet", href: new URL(`../../css/${name}.css`, import.meta.url).href })), element("style", {}, ":host { display: block; } .screen { position: static; display: block; background: none; border: 0; } .maths { position: static; height: auto; overflow: visible; padding: 8px 0 0; }"), room);
  const screen = maths.open(room, { told: () => { const now = told(); return now && { id: 1, title, ...now }; }, say: (text) => { said.textContent = text; }, put() {}, settings: {} });
  const show = () => { if (fold.open) screen.show({}, { changed: ["step"] }); };
  fold.addEventListener("toggle", show);
  addEventListener("told", show);
  host.append(fold);
}
