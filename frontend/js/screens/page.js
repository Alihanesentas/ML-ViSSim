import { element } from "../core/format.js";
import { PAGES } from "../core/pages.js";
import { isLight, onTheme } from "../core/theme.js";
import { phone } from "./phone.js";
import { ABOUT, columnsOf, exampleFor, shareOf, useOf } from "./uses.js";

// Large, a simulation is shown with everything it has. Small, only its picture is, and beside it the settings if somebody wants them:
// its own bar of steps stays there unseen, and the desk moves it.
const INSIDE = `
  .pages, #setup > header h1, #theme, #tour-note { display: none !important; }
  .small main { display: flex !important; height: 100vh !important; min-height: 0 !important; padding: 0 !important; gap: 0 !important; }
  .small main > :not(#stage), .small :is(#player, #view, #company, #places, #ring, #card) { display: none !important; }
  .small #stage { flex: 1; min-width: 0; min-height: 0 !important; margin: 0 !important; border-radius: 0 !important; }
  .small.settings main > #setup { display: block !important; flex: none; width: 280px; max-height: none !important; overflow-y: auto; position: static !important; padding: 0 14px 14px !important; box-sizing: border-box; }
  .small #setup > header { display: none; }
  @media (max-width: 640px) { #setup > header { display: none !important; } html { touch-action: pan-x pan-y; overscroll-behavior: none; } }
  .given :is(#example, #example-text, #data-controls, #shape-controls, #clicks, #own-table, #own-points, #clear), .given fieldset:has(> :is(#data-controls, #shape-controls)), .given fieldset:has(#pad) { display: none !important; }
  .small, .small body { height: 100%; min-height: 0 !important; overflow: hidden; }`;
// The pages leave fixed room for their own words. In a smaller screen they are drawn at this size and shown smaller.
const LEAST = { width: 620, height: 400 }, WIDER = 280;
// On a phone they have a form of their own for that width, and need nothing smaller.
const HELD = { width: 320, height: 300 };

const fileOf = ({ pathname }) => pathname.split("/").at(-1) || "index.html";

/** The screen that shows an address of the site, and what else the address says, or null. */
export function screenAt(address) {
  const url = new URL(address, document.baseURI), one = pages.find((other) => { const own = new URL(other.address, document.baseURI); return fileOf(own) === fileOf(url) && own.searchParams.get("page") === (url.searchParams.get("page") ?? (fileOf(url) === "lab.html" ? "curves" : null)); });
  if (!one) return null;
  const at = `${url.search}${url.hash}`;
  return { name: one.name, uses: one.uses, settings: at === new URL(one.address, document.baseURI).search ? {} : { at } };
}

/** Any page of the site as a screen. It takes the data from the desk if it can use some: uses.js. Model and cost stay those of its method. `at` among its settings is the rest of its address, with what somebody has set there. */
export const page = (name, title, address, group = "With their own example", about = "", use = useOf(name)) => ({
  name, title, group, about: use ? `${ABOUT[name] ?? about} Needs ${use.words}.` : about, address, whole: true, takes: use ? ["table", "rows"] : [], time: true, free: true, counts: true, uses: use ? "data" : "nothing",
  lacks: use ? (board) => use.lacks(board) : undefined, example: use ? exampleFor(name) : undefined,
  settings: [...(use ? [{ name: "columns", label: "Columns", options: (board) => columnsOf(use, board) }] : []), { name: "beside", label: "Settings", usual: false, sign: "M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5" }],
  open(host, desk) {
    let bar, shown, last, usual, own = null, sign = "", said = "";
    /** The data for the page. It calculates again only if they are others than before. */
    const give = (board) => {
      const choices = columnsOf(use, board), chosen = choices[desk.settings.columns] ? desk.settings.columns : Object.keys(choices)[0], names = chosen.split(" "), next = use.give(board, names), now = JSON.stringify(next);
      if (now === sign) return false;
      Object.assign(desk.settings, { columns: chosen });
            [own, sign, said] = [next, now, `your data: ${use.says(names)}${shareOf(name, next.rows.length, board.table.y.length)}`];
      return true;
    };
    const full = () => host.closest(".screen").classList.contains("full"), { at } = desk.settings;
    const says = () => { const now = frame.contentDocument?.getElementById("now")?.textContent.trim(); desk.say([said, now].filter(Boolean).join(" · ") || "its own example"); };
    const frame = element("iframe", { src: typeof at === "string" && /^[?#]/.test(at) ? `${address.split("?")[0]}${at}` : address, title, onload: () => {
      const inside = frame.contentDocument;
      if (!inside?.getElementById("time")) return;
      inside.documentElement.classList.toggle("given", !!own);
      inside.head.append(Object.assign(inside.createElement("style"), { textContent: INSIDE }));
      follow(frame.contentWindow);
      bar = inside.getElementById("time");
      // Some pages write the same number again after every step, which is no news.
      const count = () => { if (Number(bar.max) > 1 && bar.max !== last) { last = bar.max; shown = null; desk.steps(Number(bar.max)); desk.again(); } };
      new MutationObserver(count).observe(bar, { attributes: true, attributeFilter: ["max"] });
      const now = inside.getElementById("now");
      if (now) new MutationObserver(says).observe(now, { childList: true, characterData: true, subtree: true });
      // The page says the equations of its step itself: core/told.js. Whoever touches it wants to read them.
      frame.contentWindow.addEventListener("told", () => desk.again());
      inside.addEventListener("pointerdown", () => host.dispatchEvent(new Event("pointerdown", { bubbles: true })));
      if (navigator.userActivation?.isActive) host.dispatchEvent(new Event("focusin", { bubbles: true }));
      lay();
      count();
    } });
    /** What is set inside is kept with the layout, and a link that leads out of the simulations opens in the whole window. */
    const follow = (view) => {
      const { history, document: inside } = view, write = history.replaceState.bind(history), { title: named } = pages.find((one) => one.name === screenAt(view.location.href)?.name) ?? {};
      if (named) host.closest(".screen").querySelector("h2").textContent = named;
      const now = () => `${view.location.search}${view.location.hash}`;
      // What a page writes by itself after it has opened is where it always begins, and not worth keeping.
      if (at) usual = ""; else if (view.location.hash) usual = now();
      history.replaceState = (...all) => {
        write(...all);
        if (fileOf(view.location) !== address.split("?")[0]) return;
        usual ??= now();
        if (now() === usual) delete desk.settings.at; else desk.settings.at = now();
        desk.keep();
      };
      inside.addEventListener("click", ({ target }) => { const link = target.closest?.("a[href]"); if (link && !link.target && !link.download && link.origin === location.origin && fileOf(link) + link.search !== fileOf(view.location) + view.location.search) link.target = "_top"; }, true);
    };
    const lay = () => {
      const { clientWidth: width, clientHeight: height } = host, beside = !!desk.settings.beside;
      if (!width || !height) return;
      const large = full(), least = phone.matches ? HELD : LEAST, { classList } = frame.contentDocument?.documentElement ?? {};
      classList?.toggle("settings", beside && !phone.matches);
      classList?.toggle("small", !large);
      const scale = large ? 1 : Math.min(1, width / (least.width + (beside && !phone.matches ? WIDER : 0)), height / least.height);
      Object.assign(frame.style, { width: `${width / scale}px`, height: `${height / scale}px`, transform: `scale(${scale})` });
    };
    onTheme(() => { const inside = frame.contentDocument; if (inside && (inside.documentElement.dataset.theme === "light") !== isLight()) inside.getElementById("theme")?.click(); });
    host.classList.add("page");
    frame.given = () => own;
    // With data of the desk the page begins once they are there.
    if (!use) host.append(frame);
    new ResizeObserver(lay).observe(host);
    desk.say("loading");
    const told = () => frame.contentWindow?.told?.() ?? null;
    return { math: () => told()?.equations ?? null, step: () => told()?.step ?? null, show(board) {
      const { step } = board;
      if (use && give(board)) { shown = null; if (!frame.parentElement) host.append(frame); else frame.contentWindow?.dispatchEvent(new Event("given")); says(); }
      lay();
      if (!bar || step === shown) return;
      shown = step;
      bar.value = step;
      bar.dispatchEvent(new frame.contentWindow.Event("input", { bubbles: true }));
      says();
    } };
  },
});

/** All simulations of the site. Only the page we are on is not one of them. */
export const pages = Object.entries(PAGES).flatMap(([group, list]) => list.filter(([address]) => !address.startsWith("playground.html")).map(([address, title, name, about]) => page(name, title, address, group, about)));
