// A small sign beside everything that can be set. Over it, a box says what this is and what it does.
//
// The words are in frontend/help, one file for every page. A key there is the `data-name` of a control or
// a selector. The control itself needs nothing: it gets its sign here, also when it is built anew.
import { drawing, element } from "./format.js";

const ROOT = new URL("../../help/", import.meta.url);
const CONTROLS = "input, select, textarea, button, [role=textbox]";
/** What says itself what it does, or says it already in its title. */
const PLAIN = "#tour, #theme, #no-table, .words *, .pages *, .way *, #company *, .remove, .leave, #time, #play, #reset, #back, #step, #more-time, #marks *, #time-panel *, #cancel, .info, #asked *, #ends *, #log *, #maps *, #plan *, #strip *, #tiles *";
/** The desk of the lab has more controls than signs could stand beside. There every one has to say it by its words or its title. */
const DESK = "#screens, #shelf, #below, #timeline, .rail, .edge, .fold, #plus, #bring-back";
const told = (control) => !!(control.title || control.getAttribute("aria-label") || control.closest("label")?.textContent.trim() || (control.matches("button") && control.textContent.trim()));
const MARGIN = 10, GAP = 8, SOON = 140, MANY = 8, TALLEST = 460;

const box = element("div", { id: "info", role: "tooltip", hidden: true });
let said = {}, shown = null, held = false, closing;

// ---- The words

/** The files of this page. Later ones know better than earlier ones. */
const files = () => {
  const lab = new URLSearchParams(location.search).get("page"), name = location.pathname.split("/").pop().replace(/\.html$/, "") || "index";
  return name === "lab" ? ["common", "lab", `labs/${lab ?? "curves"}`] : [name];
};
const file = async (name) => {
  // Without these words a page still works, for example when the connection is lost.
  try {
    const answer = await fetch(new URL(`${name}.json`, ROOT));
    return answer.ok ? await answer.json() : {};
  } catch { return {}; }
};
async function read(name) {
  const { use = [], ...own } = await file(name);
  return Object.assign({}, ...await Promise.all(use.map(read)), own);
}

const isName = (key) => /^[\w.*-]+$/.test(key) && !key.startsWith(".");
/** The method or the algorithm a control belongs to, whose own words come before those for all. */
const OWNERS = { "#method-controls, #data-controls": "method", "#model-controls, #pane-settings": "model" };
const owner = (control) => control.closest("[data-of-kind]")?.dataset.ofKind ?? document.getElementById(Object.entries(OWNERS).find(([where]) => control.closest(where))?.[1])?.value;

function wordsOf(control) {
  const { name } = control.dataset, about = said[`${owner(control)}.${name}`] ?? said[name] ?? said[`${owner(control)}.*`];
  return typeof about === "string" ? { text: about } : about;
}

/** Every place that gets a sign: [element, { text, options }]. */
function places() {
  const named = [...document.querySelectorAll("main [data-name]")].map((control) => [control, wordsOf(control)]);
  const chosen = Object.entries(said).filter(([key]) => !isName(key)).flatMap(([key, about]) => [...document.querySelectorAll(key)].map((one) => [one, typeof about === "string" ? { text: about } : about]));
  return [...named, ...chosen].filter(([, about]) => about);
}

// ---- The signs

const BOXES = ".setting, .row, .check, .toggle, .wide, .range, .file, .parameter";
const boxOf = (one) => (one.matches("select, input, textarea") ? one.closest(BOXES) ?? one : one);
const alone = (host) => host.matches("select, input, textarea, button, canvas");

/** Where the sign of something stands, or would stand. */
const signOf = (host) => (host.matches("fieldset") ? host.querySelector(":scope > legend") : host).querySelector(":scope > .info");

function mark(one, about) {
  const host = boxOf(one), old = alone(host) ? host.nextElementSibling?.matches(".info") && host.nextElementSibling : signOf(host);
  if (old) return;
  const sign = element("button", { type: "button", class: "info", "aria-label": "What is this?", title: "", "aria-describedby": "info" },
    drawing("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" }, drawing("circle", { cx: 8, cy: 8, r: 6.4 }), drawing("path", { d: "M8 7.3v3.6M8 5v.1" })));
  // A label is read out with everything in it, and the sign is no part of a name.
  const control = host.matches("label") && host.querySelector("input, select, textarea");
  if (control && !control.hasAttribute("aria-label") && !control.hasAttribute("aria-labelledby")) control.setAttribute("aria-label", nameOf(host));
  connect(sign, { one, host, about });
  // The player may need several rows. What is said of it belongs into the first one.
  const last = host.id === "player" && host.querySelector(":scope > #speed, :scope > #now:not(:has(~ #speed))");
  if (alone(host)) {
    sign.classList.add("after");
    host.after(sign);
  }
  else if (last) last.after(sign);
  else (host.matches("fieldset") ? host.querySelector(":scope > legend") : host).append(sign);
}

const nameOf = (host) => {
  const from = host.matches("fieldset") ? host.querySelector("legend") : host;
  const own = [...from.childNodes].filter((node) => node.nodeType === Node.TEXT_NODE || node.matches?.("span, strong, b") && !node.querySelector("input")).map((node) => node.textContent.trim()).filter(Boolean)[0];
  return own ?? "";
};

const menuIn = (one) => (one.matches("select") ? one : one.matches(".row") ? one.querySelector("select") : null);

/** What there is to choose from: [name, words, whether it is chosen]. */
function choices(one, { options = {}, plain }) {
  const menu = menuIn(one);
  if (menu) return [...menu.options].filter((o) => o.value && !o.disabled).map((o) => [o.textContent, options[o.value] ?? options[o.textContent] ?? o.dataset.about, o.selected]);
  const radios = [...one.querySelectorAll("input[type=radio]")];
  if (radios.length) return radios.filter((r) => !r.closest("label").hidden).map((r) => [r.closest("label").textContent.trim(), options[r.value] ?? r.closest("label").title, r.checked]);
  return [...one.querySelectorAll("button:not(.info), label")].filter((b) => !b.hidden && (options[keyOf(b)] || !plain && b.title) && !b.matches(PLAIN)).map((b) => [b.textContent.trim() || b.getAttribute("aria-label"), options[keyOf(b)] ?? b.title, b.matches("[aria-pressed=true], [aria-selected=true]") || !!b.querySelector(":checked")]);
}
const keyOf = (button) => button.id || button.dataset.place || button.dataset.name || button.querySelector?.("input")?.id;

function fill({ one, host, about }) {
  // Another method may have been chosen since, and with it something else may be true.
  if (one.dataset.name) about = wordsOf(one) ?? about;
  const name = about.name ?? (one.getAttribute("aria-label")?.replace(/, slider$/, "") || nameOf(host));
  let list = [...choices(one, about).filter(([, words]) => words), ...Object.entries(about.also ?? {})];
  // In a long list the chosen one comes first, or nobody would find it.
  if (list.length > MANY) list = [...list.filter(([, , on]) => on), ...list.filter(([, , on]) => !on)];
  box.classList.toggle("long", list.length > 4);
  box.replaceChildren(...(name ? [element("strong", {}, name)] : []), ...(about.text ? [element("p", {}, about.text)] : []),
    ...(list.length ? [element("dl", {}, ...list.map(([label, words, on]) => element("div", { class: on ? "on" : null }, element("dt", {}, label), element("dd", {}, words))))] : []));
}

// ---- The box

/** Beside the settings, or below or above a control: where there is room, and never over what it speaks of. */
function lay(sign, host) {
  box.style.cssText = "";
  const at = sign.getBoundingClientRect(), around = host.getBoundingClientRect(), { clientWidth: wide, clientHeight: high } = document.documentElement;
  const width = box.offsetWidth, tall = box.scrollHeight + 2, fits = (value, room, size) => Math.min(Math.max(value, MARGIN), Math.max(room - size - MARGIN, MARGIN));
  const edge = sign.closest("#setup")?.getBoundingClientRect().right;
  let most = Math.min(high - 2 * MARGIN, TALLEST), left, top;
  if (edge && edge + GAP + width + MARGIN <= wide) {
    left = edge + GAP;
    top = fits(at.top - 12, high, Math.min(tall, most));
  } else {
    const below = high - around.bottom - GAP - MARGIN, above = around.top - GAP - MARGIN, down = below >= Math.min(tall, most) || below >= above;
    most = Math.min(most, Math.max(down ? below : above, 96));
    left = fits(at.left + at.width / 2 - width / 2, wide, width);
    top = down ? around.bottom + GAP : around.top - GAP - Math.min(tall, most);
  }
  Object.assign(box.style, { left: `${left}px`, top: `${top}px`, maxHeight: `${most}px` });
}

function open(sign, place, keep = false) {
  clearTimeout(closing);
  held = keep || (held && shown === sign);
  if (shown === sign) return;
  close();
  held = keep;
  shown = sign;
  fill(place);
  box.hidden = false;
  sign.setAttribute("aria-expanded", "true");
  lay(sign, place.host);
}

function close() {
  clearTimeout(closing);
  shown?.removeAttribute("aria-expanded");
  shown = null;
  held = false;
  box.hidden = true;
}
/** The pointer may go over into the box. */
const leave = () => { clearTimeout(closing); if (!held) closing = setTimeout(close, SOON); };

function connect(sign, place) {
  // Only a pointer that moves asks. The page can also change under one that rests.
  let entered = false;
  sign.addEventListener("pointerenter", ({ pointerType }) => { entered = pointerType !== "touch"; if (shown === sign) clearTimeout(closing); });
  sign.addEventListener("pointermove", () => { if (entered) open(sign, place); entered = false; });
  sign.addEventListener("pointerleave", ({ pointerType }) => { entered = false; if (pointerType !== "touch") leave(); });
  sign.addEventListener("focus", () => { if (sign.matches(":focus-visible")) open(sign, place); });
  sign.addEventListener("blur", close);
  sign.addEventListener("click", (event) => {
    // It may stand in a label, which would pass the click on.
    event.preventDefault();
    event.stopPropagation();
    if (shown === sign && held) close();
    else open(sign, place, true);
  });
}

// ---- For the tests: what can be set and is not explained

const known = (control, about) => {
  if (about.plain) return [];
  const menu = menuIn(control);
  // What somebody typed in is a choice too, and only that person knows what it is.
  if (menu) return [...menu.options].filter((o) => /^[\w-]+$/.test(o.value) && !(about.options?.[o.value] ?? about.options?.[o.textContent] ?? o.dataset.about)).map((o) => o.textContent);
  return [...control.querySelectorAll("input[type=radio]")].filter((r) => !(about.options?.[r.value] ?? r.closest("label").title)).map((r) => r.closest("label").textContent.trim());
};

/** Whether the words at `host` speak of a control in it: of a button only if they name it. */
function speaksOf(control, host, about) {
  if (control === host) return true;
  if (host.matches("fieldset")) return false;
  return !control.matches("button") || !!(about.options?.[keyOf(control)] || control.title);
}

/** Controls without a sign, and choices without a word. */
export function missing() {
  const all = places(), covered = new Set();
  for (const [one, about] of all) {
    const host = boxOf(one);
    for (const control of [host, ...host.querySelectorAll(CONTROLS)]) if (speaksOf(control, host, about)) covered.add(control);
    // Its words may also be about controls that stand beside it.
    if (about.covers) for (const control of document.querySelectorAll(about.covers)) covered.add(control);
  }
  const what = (control) => (control.id ? `#${control.id}` : control.dataset.name || control.getAttribute("aria-label") || control.name || control.outerHTML.slice(0, 80));
  return [
    ...[...document.querySelectorAll("main :is(input, select, textarea, button, [role=textbox])")].filter((control) => !control.matches(PLAIN) && !covered.has(control) && !(control.closest(DESK) && told(control))).map(what),
    ...all.flatMap(([one, about]) => known(one, about).map((option) => `${what(one)}: ${option}`)),
  ];
}

// ---- The page

let soon;
function signs() {
  soon = null;
  for (const [one, about] of places()) mark(one, about);
  if (shown && !shown.isConnected) close();
}

async function begin() {
  const main = document.querySelector("main");
  if (!main?.querySelector("#setup")) return;
  said = Object.assign({}, ...await Promise.all(files().map(read)));
  document.body.append(box);
  box.addEventListener("pointerenter", () => clearTimeout(closing));
  box.addEventListener("pointerleave", leave);
  document.addEventListener("pointerdown", ({ target }) => { if (shown && !box.contains(target) && !shown.contains(target)) close(); }, true);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape" && shown) close(); });
  document.addEventListener("scroll", ({ target }) => { if (shown && target !== box) close(); }, true);
  addEventListener("resize", close);
  signs();
  // Controls are built anew whenever a choice changes what there is to set.
  new MutationObserver((changes) => {
    const some = changes.some(({ addedNodes, removedNodes }) => [...addedNodes].some((node) => node.nodeType === 1 && !node.matches(".info") && (node.matches(CONTROLS) || node.querySelector(CONTROLS))) || [...removedNodes].some((node) => node.nodeType === 1 && node.matches(".info")));
    if (some) soon ??= requestAnimationFrame(signs);
  }).observe(main, { childList: true, subtree: true });
}
begin();
