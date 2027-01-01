// What is drawn in a chart as a file: its numbers as a table, or the picture with the colours and letters it has on the page.
import { drawing, element } from "./format.js";

const LOOKS = ["fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linejoin", "stroke-linecap", "opacity", "font-family", "font-size", "font-style", "font-weight", "paint-order"];
const quoted = (text) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text);

/** The name of the file, from what the chart shows. */
const named = (spec) => `ml-vissim-${spec.y.title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "chart"}`;

function save(text, type, name) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  element("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** One row for every point: which line it belongs to, and both of its numbers in full. */
export function tableOf({ x, y, lines = [], dots = [], table }) {
  const named = lines.map(({ name, points }) => [name, points]), clouds = named.length ? [] : dots.map(({ points }, k) => [dots.length > 1 ? `points ${k + 1}` : "points", points]);
  // What lies beyond the frame is drawn at its edge, so such a chart brings its own numbers.
  const rows = (table ? [["points", table]] : [...named, ...clouds]).flatMap(([name, points]) => points.map(([a, b]) => [quoted(name ?? ""), a, b ?? ""].join(",")));
  return `${["series", quoted(x.title || "x"), quoted(y.title || "y")].join(",")}\n${rows.join("\n")}\n`;
}

/** The chart as it is seen, with nothing that only a hand needs. */
function pictureOf(svg) {
  const copy = svg.cloneNode(true), from = svg.querySelectorAll("*"), { clientWidth: width, clientHeight: height } = svg;
  copy.querySelectorAll("*").forEach((node, k) => {
    const style = getComputedStyle(from[k]);
    for (const look of LOOKS) node.setAttribute(look, style.getPropertyValue(look));
    node.removeAttribute("style");
    node.removeAttribute("class");
  });
  copy.querySelectorAll("[data-tool]").forEach((node) => node.remove());
  for (const name of ["class", "id", "role", "aria-label", "style"]) copy.removeAttribute(name);
  Object.entries({ xmlns: "http://www.w3.org/2000/svg", width, height }).forEach(([name, value]) => copy.setAttribute(name, value));
  let host = svg;
  while (host.parentElement && getComputedStyle(host).backgroundColor === "rgba(0, 0, 0, 0)") host = host.parentElement;
  copy.prepend(drawing("rect", { width, height, fill: getComputedStyle(host).backgroundColor }));
  return new XMLSerializer().serializeToString(copy);
}

/** Two words in the corner of a chart that is pointed at. Each saves it as a file. */
export function saveTools(svg, spec, right, top) {
  const tool = (word, x, what, act) => drawing("a", { role: "button", tabindex: "0", "aria-label": what, onclick: act, onkeydown: (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.stopPropagation(); act(); } } },
    drawing("title", {}, what), drawing("rect", { x, y: top, width: 36, height: 20 }), drawing("text", { x: x + 18, y: top + 14, "text-anchor": "middle" }, word));
  return drawing("g", { class: "tools", "data-tool": "" },
    tool("CSV", right - 73, "Save the numbers of this chart as CSV", () => save(tableOf(spec), "text/csv", `${named(spec)}.csv`)),
    tool("SVG", right - 36, "Save this chart as SVG", () => save(pictureOf(svg), "image/svg+xml", `${named(spec)}.svg`)));
}
