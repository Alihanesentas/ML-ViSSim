// What there is to see, as a row of slides, each with a simulation that plays.
// The browser itself does the swiping: the slides are a row that snaps into place. Nothing moves on by itself.
import { drawing, element } from "../core/format.js";
import { calm } from "../core/page.js";
import { onTheme } from "../core/theme.js";
import { SLIDES } from "./slides.js";

const icon = (d) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, drawing("path", { d }));
const PLAY = "M7 4v16l13-8z", PAUSE = "M7 5h3v14H7zM14 5h3v14h-3z";
const SOON = 700; // milliseconds after which the next slide is made ready

/** What the list of all pages says. It is not needed for the first picture, so nothing waits for it. */
const pages = import("../core/pages.js").then(({ PAGES }) => PAGES);

// ---- One slide

/** The place a picture is drawn in, as the picture sees it. */
function hostOf(stage, player, changed) {
  const put = (node) => { stage.prepend(node); return node; };
  return {
    changed, player,
    canvas: () => put(element("canvas", { "aria-hidden": "true" })),
    labels: () => { const labels = element("div", { class: "labels", "aria-hidden": "true" }); stage.firstElementChild.after(labels); return labels; },
    chart: (label) => put(drawing("svg", { id: `slide-chart-${stage.parentElement.id}`, role: "img", "aria-label": label })),
    data: async (name) => {
      const answer = await fetch(`assets/slides/${name}.json`);
      if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
      return answer.json();
    },
    /** A click, and not the end of a turn or a swipe. */
    onclick(then) {
      let down = null;
      stage.onpointerdown = (event) => { down = event; };
      stage.onclick = (event) => {
        if (down && !event.target.closest("button, input") && Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) < 6) then(event);
      };
    },
  };
}

function formulaOf(lines) {
  const row = (parts) => element("span", {}, ...parts.map((part) => (Array.isArray(part) ? element("sub", {}, ...part) : part)));
  return element("p", { class: "mathematics" }, ...lines.map(row));
}

/** The link to the page of a slide, and the names of its neighbours. */
async function linksOf({ page }, host) {
  const [category, all] = Object.entries(await pages).find(([, some]) => some.some(([href]) => href === page));
  const others = all.filter(([href]) => href !== page), [, name] = all.find(([href]) => href === page);
  host.append(
    element("a", { class: "open", href: page }, `Open ${name}`),
    element("p", { class: "others" }, element("span", {}, `Also in ${category}: `), ...others.flatMap(([href, other], i) => [i ? ", " : "", element("a", { href }, other)])),
  );
}

async function listOf(host) {
  const all = await pages, count = Object.values(all).flat().length;
  host.append(
    element("p", { class: "ways" }, element("a", { class: "open", href: "simulations.html" }, `All ${count} in pictures`), element("a", { href: "guide.html" }, "Guide"), element("a", { href: "playground.html" }, "Playground")),
    element("div", { class: "categories" }, ...Object.entries(all).map(([category, some]) => element("section", {}, element("h3", {}, category), ...some.map(([href, name]) => element("a", { href }, name))))),
  );
}

function slideOf(slide, k) {
  const heading = element("h2", { id: `slide-title-${k}` }, slide.title), node = element("section", { id: `slide-${k}`, class: slide.list ? "slide all" : "slide", "aria-labelledby": heading.id, "aria-roledescription": "slide" });
  if (slide.list) {
    node.append(heading);
    listOf(node);
    return { node, prepare() {}, enter() {}, leave() {}, toggle() {}, remake() {} };
  }

  const facts = element("dl", { class: "readout" }), links = element("div", { class: "links" });
  const telling = element("div", { class: "telling" }, heading, element("p", {}, slide.text), ...(slide.formula ? [formulaOf(slide.formula)] : []), facts, links);
  const sign = icon(PLAY), button = element("button", { type: "button", class: "play", "aria-label": "Play", onclick: () => toggle() }, sign);
  const bar = element("input", { type: "range", min: 0, max: 1, value: 0, step: "any", "aria-label": "Step" }), now = element("output");
  const player = element("div", { class: "player", hidden: true }, button, bar, now), stage = element("div", { class: "stage" }, player);
  node.append(telling, stage);
  linksOf(slide, links);

  let picture, asked, frame = 0, shown = null, playing = null, here = false;
  const show = (to) => {
    frame = Math.min(Math.max(to, 0), picture.last);
    const whole = Math.floor(frame + 1e-6);
    if (!picture.whole || whole !== shown) picture.show(picture.whole ? whole : frame);
    bar.value = frame;
    bar.style.setProperty("--fill", `${(100 * frame) / picture.last}%`);
    if (whole === shown) return;
    shown = whole;
    now.textContent = picture.now(whole);
    bar.setAttribute("aria-valuetext", now.textContent);
    const rows = picture.facts(whole).map(([color, name, value, more]) => [
      element("dt", {}, ...(color ? [element("i", { class: "dot", style: `--run:var(${color})` })] : []), name), element("dd", {}, element("b", {}, value), ...(more ? [element("small", {}, more)] : [])),
    ]);
    facts.replaceChildren(...(picture.unit ? [element("dt", { class: "unit" }), element("dd", { class: "unit" }, picture.unit)] : []), ...rows.flat());
  };
  const play = (on) => {
    cancelAnimationFrame(playing);
    playing = null;
    sign.firstChild.setAttribute("d", on ? PAUSE : PLAY);
    button.setAttribute("aria-label", on ? "Pause" : "Play");
    if (!on) return;
    if (frame >= picture.last) show(0);
    let last = performance.now();
    const next = (time) => {
      show(frame + Math.min(Math.max(time - last, 0), 100) / picture.pace);
      last = time;
      if (frame >= picture.last) play(false);
      else playing = requestAnimationFrame(next);
    };
    playing = requestAnimationFrame(next);
  };
  const toggle = () => { if (picture) play(playing === null); };
  bar.addEventListener("input", () => { play(false); show(bar.valueAsNumber); });

  const again = () => { shown = null; show(0); play(true); };
  const begin = async () => {
    const { default: make } = await slide.picture();
    picture = await make(hostOf(stage, player, again));
    bar.max = picture.last;
    player.hidden = false;
    // Who wants no movement sees how it ends, and can still play it.
    show(calm() ? picture.last : 0);
    if (here && !calm()) play(true);
  };
  const prepare = () => (asked ??= begin().catch((error) => { console.warn(error); stage.append(element("p", { class: "missing" }, "This picture could not be loaded.")); }));
  return {
    node, prepare, toggle,
    enter() {
      here = true;
      if (!picture) prepare();
      else if (!calm() && (frame === 0 || frame >= picture.last)) again();
    },
    leave() { here = false; if (picture) play(false); },
    /** The page has another look: the picture is made anew, and stands where it was. */
    async remake() {
      if (!picture) return;
      const at = frame;
      play(false);
      giveBack(picture);
      stage.replaceChildren(player);
      [picture, shown] = [null, null];
      picture = await (await slide.picture()).default(hostOf(stage, player, again));
      show(at);
    },
  };
}

/** A browser has room for only a few 3D pictures. */
function giveBack(picture) {
  const renderer = picture.stop();
  renderer?.dispose();
  renderer?.forceContextLoss();
}

// ---- The row of slides

const track = document.getElementById("slides"), nav = document.querySelector("footer nav"), count = document.querySelector(".count"), back = document.querySelector(".back"), next = document.querySelector(".next");
const slides = SLIDES.map(slideOf), last = slides.length - 1;
let at = -1, soon;

function go(k, smooth = !calm()) {
  track.scrollTo({ left: Math.min(Math.max(k, 0), last) * track.clientWidth, behavior: smooth ? "smooth" : "instant" });
}

/** The slide that is seen most is the present one. */
function look() {
  const k = Math.min(Math.max(Math.round(track.scrollLeft / Math.max(track.clientWidth, 1)), 0), last);
  if (k === at) return;
  slides[at]?.leave();
  at = k;
  slides.forEach(({ node }, i) => { node.inert = i !== k; });
  [...nav.children].forEach((tab, i) => { if (i === k) tab.setAttribute("aria-current", "true"); else tab.removeAttribute("aria-current"); });
  count.textContent = `${k + 1} of ${last + 1}`;
  back.disabled = k === 0;
  next.disabled = k === last;
  clearTimeout(soon);
  // On the way to a slide further on, those between are not begun.
  soon = setTimeout(() => {
    slides[k].enter();
    soon = setTimeout(() => slides[k + 1]?.prepare(), SOON);
  }, k === 0 ? 0 : 160);
}

track.append(...slides.map(({ node }) => node));
nav.append(...SLIDES.map(({ tab }, k) => element("button", { type: "button", onclick: () => go(k) }, tab)));
back.addEventListener("click", () => go(at - 1));
next.addEventListener("click", () => go(at + 1));
document.addEventListener("keydown", (event) => {
  const { target, key } = event, on = (what) => !!target.closest?.(what);
  if (event.metaKey || event.ctrlKey || event.altKey || on("input")) return;
  const act = { ArrowRight: () => go(at + 1), ArrowLeft: () => go(at - 1), PageDown: () => go(at + 1), PageUp: () => go(at - 1), Home: () => go(0), End: () => go(last), ...(!on("button, a") && { " ": () => slides[at].toggle() }) }[key];
  if (!act) return;
  event.preventDefault();
  act();
});
// Two fingers on a touch pad push the row, also over a picture that would take them for a zoom.
track.addEventListener("wheel", (event) => event.stopPropagation(), { capture: true, passive: true });
track.addEventListener("scroll", look, { passive: true });
new ResizeObserver(() => { if (at >= 0) go(at, false); }).observe(track);
onTheme(() => { for (const slide of slides) slide.remake(); });
look();
