import { element } from "../core/format.js";
import { PAGES } from "../core/pages.js";
import { isLight, onTheme } from "../core/theme.js";

// Of the page its picture is shown, and beside it the settings if somebody wants them. Its own bar of steps stays there unseen, and the desk moves it.
const ONLY = `
  main { display: flex !important; height: 100vh !important; min-height: 0 !important; padding: 0 !important; gap: 0 !important; }
  main > :not(#stage), #player, #view, #company, #places, #ring, #card { display: none !important; }
  #stage { flex: 1; min-width: 0; min-height: 0 !important; margin: 0 !important; border-radius: 0 !important; }
  .settings main > #setup { display: block !important; flex: none; width: 280px; max-height: none !important; overflow-y: auto; position: static !important; padding: 0 14px 14px !important; box-sizing: border-box; }
  .settings #setup > :is(.brand, .pages, h1, header) { display: none; }
  html, body { height: 100%; min-height: 0 !important; overflow: hidden; }`;
// The pages leave fixed room for their own words. In a smaller screen they are drawn at this size and shown smaller.
const LEAST = { width: 620, height: 400 }, WIDER = 280;

/** Any page of the site as a screen. It takes nothing from the desk but the step. */
export const page = (name, title, address, group = "With their own example", about = "") => ({
  name, title, group, about, takes: [], time: true, free: true, size: [2, 1],
  settings: [{ name: "beside", label: "Its settings", usual: false, sign: "M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5" }],
  open(host, desk) {
    let bar, shown, last;
    const says = () => { desk.say(frame.contentDocument.getElementById("now")?.textContent.trim() || "its own example"); };
    const frame = element("iframe", { src: address, title, onload: () => {
      const inside = frame.contentDocument;
      inside.head.append(Object.assign(inside.createElement("style"), { textContent: ONLY }));
      bar = inside.getElementById("time");
      // Some pages write the same number again after every step, which is no news.
      const count = () => { if (Number(bar.max) > 1 && bar.max !== last) { last = bar.max; shown = null; desk.steps(Number(bar.max)); desk.again(); } };
      new MutationObserver(count).observe(bar, { attributes: true, attributeFilter: ["max"] });
      const now = inside.getElementById("now");
      if (now) new MutationObserver(says).observe(now, { childList: true, characterData: true, subtree: true });
      lay();
      count();
    } });
    const lay = () => {
      const { clientWidth: width, clientHeight: height } = host, beside = !!desk.settings.beside;
      if (!width || !height) return;
      frame.contentDocument?.documentElement?.classList.toggle("settings", beside);
      const scale = Math.min(1, width / (LEAST.width + (beside ? WIDER : 0)), height / LEAST.height);
      Object.assign(frame.style, { width: `${width / scale}px`, height: `${height / scale}px`, transform: `scale(${scale})` });
    };
    onTheme(() => { const inside = frame.contentDocument; if (inside && (inside.documentElement.dataset.theme === "light") !== isLight()) inside.getElementById("theme")?.click(); });
    host.classList.add("page");
    host.append(frame);
    new ResizeObserver(lay).observe(host);
    desk.say("loading");
    return { show({ step }) {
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
