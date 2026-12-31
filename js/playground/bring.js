// The ways by which data comes into the lab: dropped anywhere, pasted, chosen, drawn, or from a formula. An empty desk offers them first.
import { drawing, element } from "../core/format.js";
import { $ } from "../core/page.js";
import { PATTERNS, pattern } from "./sheet.js";

const TABLE = "M4 5h16v14H4zM4 10h16M10 5v14", PASTE = "M9 5H6v15h12V5h-3M9 3h6v4H9zM9 12h6M9 16h4", PEN = "m5 19 1-4L16 5l3 3L9 18zM14 7l3 3", RULE = "M5 6h6M5 6l4 6-4 6h6M14 9l5 7M19 9l-5 7";
const sign = (d) => drawing("svg", { viewBox: "0 0 24 24", class: "sign", "aria-hidden": "true" }, drawing("path", { d }));

/** A pattern as a small picture. */
function dots(name) {
  const { kind } = PATTERNS[name];
  return drawing("svg", { viewBox: "-3.6 -3.4 7.2 4.5", class: "dots", preserveAspectRatio: "xMidYMid meet", "aria-hidden": "true" }, ...pattern(name, { rows: 90, noise: kind === "curve" ? 0.22 : 0.12 }).map(([x, y, c = 0]) => drawing("circle", { cx: x, cy: -y * 0.62 - 1.15, r: 0.075, class: kind === "curve" ? "" : `class-${c}` })));
}

/** desk: where screens go. takeFile, takeText, nameColumns: what the page does with what comes */
export function bringing(desk, { takeFile, takeText, nameColumns }, { open, taken }) {
  const choose = () => $("file").click();
  const paste = async () => {
    let text = "";
    try { text = await navigator.clipboard.readText(); } catch { /* The browser asks first, or never lets a page read it. */ }
    if (text.trim()) takeText(text); else hint.textContent = `Copy cells in Excel or Sheets, then press ${/Mac/.test(navigator.platform) ? "⌘" : "Ctrl"} V here.`;
  };
  const draw = (settings) => (place) => { const old = desk.open.find(({ kind }) => kind.name === "draw"); if (old) desk.close(old); desk.point(desk.add("draw", { place, settings }).id); };
  const formula = () => { nameColumns(); open("data-part"); };
  const ways = [
    { title: "Open a table", about: "CSV, TSV or Excel. It stays on this computer.", d: TABLE, act: choose },
    { title: "Paste cells", about: "From Excel, Sheets or any page.", d: PASTE, act: paste },
    { title: "Draw points", about: "One feature, or two classes.", d: PEN, act: draw({}) },
    { title: "Columns and a formula", about: "Columns with ranges, and y from them.", d: RULE, act: formula },
  ];

  // ---- Dropped or pasted, wherever that is

  const over = element("div", { id: "drop-here", hidden: true }, element("p", {}, "Drop the table here"));
  document.body.append(over);
  const files = (event) => [...(event.dataTransfer?.types ?? [])].includes("Files");
  const show = (on) => { over.hidden = !on; document.body.classList.toggle("carrying", on); };
  addEventListener("dragenter", (event) => { if (files(event)) { event.preventDefault(); show(true); } });
  addEventListener("dragover", (event) => { if (files(event)) { event.preventDefault(); event.dataTransfer.dropEffect = "copy"; } });
  addEventListener("dragleave", (event) => { if (!event.relatedTarget) show(false); });
  addEventListener("drop", (event) => { if (!files(event)) return; event.preventDefault(); show(false); takeFile(event.dataTransfer.files[0]); });
  addEventListener("paste", (event) => {
    if (event.target.closest?.("input, textarea, select, .editor, [contenteditable]")) return;
    const [file] = event.clipboardData?.files ?? [], text = event.clipboardData?.getData("text/plain") ?? "";
    if (/\S[\t,;]\S*[^\n]*\n\s*\S/.test(text)) { event.preventDefault(); takeText(text); } else if (file && !file.type.startsWith("image/")) { event.preventDefault(); takeFile(file); }
  });

  // ---- What an empty desk offers

  const hint = element("p", { class: "start-hint", role: "status" }, "Or drop a file anywhere.");
  const start = element("div", { id: "start", hidden: true }, element("h2", {}, "Begin with data"), element("div", { class: "ways" }, ...ways.map(({ title, about, d, act }) => element("button", { type: "button", onclick: () => act() }, sign(d), element("b", {}, title), element("small", {}, about)))),
    hint, element("div", { class: "more-ways" }, element("button", { type: "button", onclick: () => taken("examples") }, "Open an example"), element("button", { type: "button", onclick: () => taken("screens") }, "Choose a screen")));
  $("screens").append(start);

  return {
    /** Goes and comes with the first screen. */
    empty: (on) => { start.hidden = !on; },
    goods: [...ways.map(({ title, about, d, act }) => ({ title, about, picture: element("i", { class: "source" }, sign(d)), drop: (place) => act(place) })),
      ...Object.entries(PATTERNS).map(([name, { title, kind }]) => ({ title, about: kind === "curve" ? "One feature." : "Two classes.", words: "pattern data", picture: element("i", { class: "source" }, dots(name)), drop: draw({ pattern: name }) }))],
  };
}
