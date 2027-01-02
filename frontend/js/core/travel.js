// What the player can do besides going on: play backwards, repeat a part of the run, and go to the moments that are
// worth it. All of it stands behind one key of the player, and the earlier runs of `past.js` stand there as well.
import { onMoments } from "./course.js";
import { drawing, element } from "./format.js";
import { $, connectSteps, goTo, showPlaying } from "./page.js";

const icon = (...lines) => drawing("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, ...lines.map((d) => drawing("path", { d })));
const capital = (text) => text[0].toUpperCase() + text.slice(1);
/** Brackets, dot and comma need other keys beside them on some keyboards, so those are no reason to ignore them. */
const SIGNS = "[].,";

/**
 * The keys for one step back and one step on, and everything else of this file.
 * go: moves by so many steps
 * what: what one of them is called
 * rate: how many of them one second shows at the chosen speed
 * begun: whether it stands at the very start, if the left end of the bar is not enough for that
 * place: where it is on the bar, if its handle does not say it exactly
 */
export function connectTime(go, { what = "step", rate = () => 10, begun, place = () => $("time").valueAsNumber } = {}) {
  connectSteps(go, what);
  const bar = $("time"), low = () => Number(bar.min), high = () => Number(bar.max), at = () => Math.floor(bar.valueAsNumber + 1e-9);
  const playing = () => $("play").getAttribute("aria-label") === "Pause";
  let part = null, back = false, ticking = 0, was = false, since = 0, found = { moments: [], last: 1, unit: "step" };

  // ---- Backwards

  /** It goes through the same calculated steps as Play, the other way round. */
  function backwards(on) {
    if (!on && !back) return;
    cancelAnimationFrame(ticking);
    if (on && playing()) $("play").click();
    back = on;
    reverse.setAttribute("aria-pressed", on);
    showPlaying(on);
    if (!on) return;
    const start = () => part?.from ?? low(), there = () => (part || !begun ? at() <= start() : begun());
    if (there()) goTo(part?.to ?? high());
    showPlaying(true);
    let before = performance.now(), due = 0;
    const next = (now) => {
      // Somebody has taken another step, or there is another run.
      if (!back || !playing()) return backwards(false);
      due += (Math.max(now - before, 0) * rate()) / 1000;
      before = now;
      const by = Math.floor(due);
      due -= by;
      if (by && there()) {
        if (!part) return backwards(false);
        goTo(part.to);
      } else if (by) go(begun ? -by : -Math.min(by, at() - start()));
      showPlaying(true);
      ticking = requestAnimationFrame(next);
    };
    ticking = requestAnimationFrame(next);
  }
  const reverse = element("button", { type: "button", id: "backwards", "aria-pressed": "false", title: "Plays the same steps the other way round (B)", onclick: () => backwards(!back) }, "Backwards");
  /** Pause, while the page itself does not play: backwards, or at the end of a part. */
  function halt() {
    backwards(false);
    [since, was] = [0, false];
    showPlaying(false);
  }
  $("player").addEventListener("click", (event) => {
    if (!(back || since) || !event.target.closest("#play")) return;
    event.stopImmediatePropagation();
    halt();
  }, true);

  // ---- A part of the run, again and again

  const first = element("button", { type: "button", id: "part-from", title: "The part begins at this step ([)", onclick: () => edge("from") }, "Start here");
  const final = element("button", { type: "button", id: "part-to", title: "The part ends at this step (])", onclick: () => edge("to") }, "End here");
  const whole = element("button", { type: "button", id: "part-all", "aria-pressed": "false", title: "Repeats the run, or the part of it that is chosen (L)", onclick: () => repeat(part ? null : { from: low(), to: high() }) }, "Repeat");
  const said = element("output", { id: "part-said" }), range = element("div", { class: "part", hidden: true });

  function repeat(next) {
    const had = part;
    part = next && next.to > next.from ? next : null;
    whole.setAttribute("aria-pressed", !!part);
    draw();
    if (part && !had) { was = playing(); requestAnimationFrame(watch); }
  }
  function edge(side) {
    const now = at(), { from, to } = part ?? { from: low(), to: high() };
    repeat(side === "from" ? { from: now, to: to > now ? to : high() } : { from: from < now ? from : low(), to: now });
  }
  /** Plays on from the start of the part when its end has been seen for as long as any other step. */
  function watch() {
    if (!part) return;
    // At the end of the run the page stops by itself.
    const now = place(), on = playing() && !back, over = now >= part.to && (on || (was && now >= high()));
    if (over && !since) {
      // The clock of the page rests meanwhile, so that no step behind the part is shown.
      since = performance.now();
      goTo(part.to);
      showPlaying(true);
    } else if (over ? performance.now() - since >= Math.min(1000 / rate(), 900) : on && Math.ceil(now) < part.from) {
      since = 0;
      goTo(part.from);
      showPlaying(false);
      $("play").click();
    } else if (!over) [since, was] = [0, on];
    requestAnimationFrame(watch);
  }
  // A video shows the run once.
  $("film")?.addEventListener("click", () => { backwards(false); repeat(null); }, true);
  bar.addEventListener("pointerdown", (event) => {
    if (!event.shiftKey || event.button) return;
    event.preventDefault();
    const box = bar.getBoundingClientRect(), under = ({ clientX }) => Math.round(low() + Math.min(Math.max((clientX - box.left) / box.width, 0), 1) * (high() - low())), from = under(event);
    const move = (now) => { const to = under(now); repeat({ from: Math.min(from, to), to: Math.max(from, to) }); };
    bar.setPointerCapture(event.pointerId);
    bar.addEventListener("pointermove", move);
    bar.addEventListener("lostpointercapture", () => bar.removeEventListener("pointermove", move), { once: true });
  });

  // ---- The moments of the run

  const marks = element("div", { id: "marks" }, range), list = element("ol", { id: "moments" });
  const valueOf = (k) => Math.round(low() + (k / found.last) * (high() - low()));
  const named = (k) => `${capital(found.unit)} ${(found.steps?.[k] ?? valueOf(k)).toLocaleString("en")}`;
  /** To the next moment, or to the one before. */
  function leap(way) {
    const places = found.moments.map((one) => valueOf(one.at)), now = at(), to = way > 0 ? places.find((one) => one > now) : places.findLast((one) => one < now);
    if (to !== undefined) goTo(to);
  }
  onMoments((of, moments, more) => {
    if (of !== bar) return;
    found = { moments, ...more };
    const hint = element("li", { class: "hint" }, "Nothing stands out in this run.");
    list.replaceChildren(...(moments.length ? moments.map((one) => element("li", {}, element("button", { type: "button", onclick: () => goTo(valueOf(one.at)) }, element("b", {}, named(one.at)), element("span", {}, one.words)))) : [hint]));
    draw();
  });

  /** The marks lie over the bar, wherever the page puts it. */
  function draw() {
    const room = high() - low() || 1, share = (value) => `${(100 * (value - low())) / room}%`;
    Object.assign(marks.style, { left: `${bar.offsetLeft}px`, top: `${bar.offsetTop}px`, width: `${bar.offsetWidth}px`, height: `${bar.offsetHeight}px` });
    marks.replaceChildren(range, ...found.moments.map((one) => element("button", {
      type: "button", tabindex: -1, class: `moment ${one.kind}`, style: `left:${share(valueOf(one.at))}`, title: `${named(one.at)}: ${one.words}`, "aria-label": `${named(one.at)}: ${one.words}`, onclick: () => goTo(valueOf(one.at)),
    })));
    range.hidden = !part;
    said.textContent = part ? `${part.from} to ${part.to}` : "";
    if (part) Object.assign(range.style, { left: share(part.from), right: `${100 - (100 * (part.to - low())) / room}%` });
  }
  const watcher = new ResizeObserver(draw);
  for (const one of [bar, $("player")]) watcher.observe(one);
  $("player").append(marks);

  // ---- The key and what stands behind it

  const panel = element("div", { id: "time-panel", popover: "auto", role: "group", "aria-label": "Time" },
    element("section", {}, element("h2", {}, "Playback"), element("div", { class: "row-of" }, reverse, whole, first, final, said)),
    element("section", {}, element("h2", {}, "Moments of this run"), list));
  const more = element("button", { type: "button", id: "more-time", popovertarget: "time-panel", title: "Backwards, a part again and again, moments and earlier runs", "aria-label": "More about time" }, icon("M5 12h.01M12 12h.01M19 12h.01"));
  ($("speed") ?? $("now")).after(more);
  document.body.append(panel);
  panel.addEventListener("beforetoggle", ({ newState }) => {
    if (newState !== "open") return;
    // It stands above the player, or below it where there is more room, as on a phone that has been scrolled.
    const key = more.getBoundingClientRect(), row = $("player").getBoundingClientRect(), { clientWidth: wide } = document.documentElement;
    const above = row.top - 12, below = innerHeight - row.bottom - 12, up = above >= 260 || above >= below;
    Object.assign(panel.style, {
      right: `${Math.max(Math.min(wide - key.right, wide - 380), 0)}px`, top: up ? "auto" : `${row.bottom + 2}px`, bottom: up ? `${innerHeight - row.top + 2}px` : "auto", maxHeight: `${Math.max(up ? above : below, 160)}px`,
    });
  });

  const acts = { b: () => backwards(!back), l: () => whole.click(), "[": () => edge("from"), "]": () => edge("to"), ".": () => leap(1), ",": () => leap(-1) };
  document.addEventListener("keydown", (event) => {
    const { key, target } = event, act = Object.hasOwn(acts, key) ? acts[key] : (back || since) && key === " " ? halt : null;
    if (!act || event.defaultPrevented || event.metaKey || (!SIGNS.includes(key) && (event.ctrlKey || event.altKey))) return;
    if (target.closest("input:not([type=range], [type=radio], [type=checkbox]), textarea, select") || (key === " " && target.closest("button, summary, input"))) return;
    if ($("player").closest("[inert]")) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    act();
  });
}
