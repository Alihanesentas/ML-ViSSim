// A page that stands by itself has no desk and so no screen Math. The equations of its step are drawn by that same screen: folded up below
// its results, or beside the picture where a window has room for them. They bring their own style, and nothing of it reaches the page.
import { maths } from "../screens/maths.js";
import { element } from "./format.js";
import { onPointed, point, pointed } from "./linked.js";

/** What a line with its numbers and its value needs. */
const WIDE = 400;
const KEPT = "equations beside", ROOM = matchMedia("(min-width: 1180px) and (min-height: 481px)");
const keep = (on) => { try { localStorage.setItem(KEPT, on ? "open" : ""); } catch { /* A visitor who keeps nothing. */ } };
const wanted = () => { try { return localStorage.getItem(KEPT) === "open"; } catch { return false; } };

/** told(): what the page shows now, as core/told.js has it */
export function mathBeside(host, told) {
  const root = element("div", { class: "math-beside" }), room = element("div", { class: "screen" }), said = element("span", {}), main = host.closest("main");
  const fold = element("details", { id: "math-beside" }, element("summary", {}, "Equations of this step", said), root), { title } = document;
  const inside = root.attachShadow({ mode: "open" });
  inside.append(...["playground", "workspace", "look"].map((name) => element("link", { rel: "stylesheet", href: new URL(`../../css/${name}.css`, import.meta.url).href })), element("style", {}, ":host { display: block; container-type: inline-size; } .screen { position: static; display: block; background: none; border: 0; } .maths { position: static; height: auto; overflow: visible; padding: 8px 0 0; }"), room);
  const now = () => { const one = told(); return one && { id: 1, title, ...one }; };
  const screen = maths.open(room, { told: now, say: (text) => { said.textContent = text.match(/, ([^,]+)$/)?.[1] ?? ""; }, put: ({ marked }) => point(marked, "equations"), settings: {} });
  const show = (changed = "step", marked = null) => { if (fold.open) screen.show({ marked }, { changed: [changed] }); };
  const key = element("button", { type: "button", id: "math-key", "aria-controls": "math-beside", "aria-pressed": "false", title: "The equations of this step with their numbers, beside the picture", onclick: () => {
    fold.open = !fold.open;
    if (fold.open && !ROOM.matches) fold.scrollIntoView({ block: "nearest" });
  } }, "Equations");
  /** Results that stand beside the picture already get a wider column, and others one more column of the page. */
  const lay = () => {
    const large = fold.open && ROOM.matches, stage = document.getElementById("stage");
    main?.classList.remove("with-math");
    main?.style.removeProperty("grid-template-columns");
    const beside = large && stage && host.getBoundingClientRect().top < stage.getBoundingClientRect().top + 40;
    if (beside) main.style.gridTemplateColumns = `${getComputedStyle(main).gridTemplateColumns.split(" ")[0]} minmax(0, 1fr) ${WIDE}px`;
    main?.classList.toggle("with-math", large && !beside);
    const place = large && !beside ? main : host;
    if (place && fold.parentElement !== place) place.append(fold);
  };
  fold.addEventListener("toggle", () => {
    key.setAttribute("aria-pressed", String(fold.open));
    keep(fold.open);
    lay();
    show();
  });
  ROOM.addEventListener("change", lay);
  let held = null;
  onPointed((marked, from) => { held = from === "equations" ? marked : null; show("marked", marked); });
  addEventListener("told", () => {
    show();
    // The step has changed under the pointer: the line may speak of another place now.
    const same = held && told()?.equations.flatMap(({ rows }) => rows).find(({ key: one }) => one === held.row);
    if (held) point(same?.mark ?? null, "equations");
    else if (pointed()) show("marked", pointed());
  });
  host.append(fold);
  document.getElementById("player")?.append(key);
  if (wanted()) fold.open = true;
}
