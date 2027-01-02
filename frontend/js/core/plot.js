// One small line and scatter chart, drawn as SVG at the size of its element.
import { saveTools } from "./figure.js";
import { drawing, short } from "./format.js";

const EDGE = { top: 26, right: 14, bottom: 34, left: 58 };
/** How wide a letter is on average, to know what fits before it is drawn. */
const LETTER = 6.4, LINE = 15;

/** What stands in every chart. When its place grows or shrinks later, it is drawn again at that size. */
const drawn = new WeakMap(), resized = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    const { spec, size } = drawn.get(target);
    // An empty one was emptied by its page.
    if (target.childElementCount && `${target.clientWidth} ${target.clientHeight}` !== size) plot(target, spec);
  }
});

/** Words on as many lines as they need. */
function folded(text, width) {
  const lines = [""];
  for (const word of text.split(" ")) {
    const longer = lines.at(-1) ? `${lines.at(-1)} ${word}` : word;
    if (lines.at(-1) && longer.length * LETTER > width) lines.push(word);
    else lines[lines.length - 1] = longer;
  }
  return lines;
}

/**
 * spec: {
 *   x, y: { title, log, range? },
 *   lines: [{ name, color, points: [[x, y], ...], faded: true or how much is left of the colour, dashed: also without its name in the legend }],
 *   dots: [{ points: [[x, y, note?, hollow?], ...], color, radius, above?, onpick? }],
 *   bars: [[x, low, high], ...],
 *   table: [[x, y], ...], what is saved in place of the points that are drawn
 *   references: [{ axis: "x" | "y", at, name, top? }],
 *   legend: whether the names of the lines stand above them
 *   cursor, tooltip: whether hovering reads the lines out
 * }
 */
export function plot(svg, spec) {
  if (!drawn.has(svg)) resized.observe(svg);
  drawn.set(svg, { spec, size: `${svg.clientWidth} ${svg.clientHeight}` });
  const width = svg.clientWidth, height = svg.clientHeight;
  svg.classList.add("plot");
  svg.replaceChildren();
  if (width < 80 || height < 60) return;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const lines = spec.lines ?? [], dots = spec.dots ?? [], references = spec.references ?? [];
  const all = [...lines, ...dots].flatMap((series) => series.points);
  // A title and the names of the lines share a line where there is room, and stand below each other where there is none.
  const title = folded(spec.y.title, width - 8), titled = lines.filter(({ dashed }) => !dashed), named = spec.legend ? titled.reduce((sum, { name }) => sum + name.length * LETTER + 12, 0) : 0;
  const own = named && (title.length > 1 || spec.y.title.length * LETTER + named > width - 10), rows = title.length + (own ? 1 : 0);
  const edge = { ...EDGE, top: EDGE.top + (rows - 1) * LINE };
  const bars = spec.bars ?? [];
  const extra = (axis) => [...references.filter((r) => r.axis === axis).map((r) => r.at), ...(axis === "y" ? bars.flatMap((b) => [b[1], b[2]]) : [])];
  const x = scale(spec.x, [...all.map((p) => p[0]), ...extra("x")], edge.left, width - edge.right);
  const y = scale(spec.y, [...all.map((p) => p[1]), ...extra("y")], height - edge.bottom, edge.top, ROOM);

  const ups = y.ticks(Math.max(3, Math.floor(height / 45))), acrosses = x.ticks(Math.max(4, Math.floor(width / 90)));
  for (const tick of ups) {
    svg.append(
      drawing("line", { class: "rule", x1: edge.left, x2: width - edge.right, y1: y(tick), y2: y(tick) }),
      drawing("text", { x: edge.left - 8, y: y(tick) + 4, "text-anchor": "end" }, short(tick, 3)),
    );
  }
  svg.append(frameOf(x, y, acrosses, ups, edge.left, edge.top, width - edge.right, height - edge.bottom));
  for (const tick of acrosses) {
    // The last number would reach over the edge.
    const text = short(tick, 3), most = width - (text.length * LETTER) / 2 - 1;
    svg.append(drawing("text", { x: Math.min(x(tick), most), y: height - edge.bottom + 16, "text-anchor": "middle" }, text));
  }
  svg.append(
    drawing("text", { class: "title", x: width - edge.right, y: height - 3, "text-anchor": "end" }, spec.x.title),
    ...title.map((text, i) => drawing("text", { class: "title", x: 4, y: 12 + i * LINE }, text)),
  );

  if (spec.legend) {
    svg.append(drawing("text", { x: own ? 4 : width - edge.right, y: 12 + (rows - 1) * LINE, "text-anchor": own ? "start" : "end" }, ...titled.map(({ name, color }, i) => drawing("tspan", { style: `fill:${color}`, dx: i ? 12 : 0 }, name))));
  }

  const id = `${svg.id}-clip`;
  svg.append(drawing("clipPath", { id }, drawing("rect", {
    x: edge.left - 6, y: edge.top - 6, width: width - edge.left - edge.right + 12, height: height - edge.top - edge.bottom + 12,
  })));
  // A dot at the edge is seen as a whole, a line ends at the frame.
  const frame = { x: edge.left, y: edge.top, height: height - edge.top - edge.bottom };
  svg.append(drawing("clipPath", { id: `${id}-frame` }, drawing("rect", { ...frame, width: width - edge.left - edge.right })));
  const inside = drawing("g", { "clip-path": `url(#${id})` });
  svg.append(inside);
  for (const { axis, at, name, top } of references) {
    const place = axis === "x" ? { x1: x(at), x2: x(at), y1: edge.top, y2: height - edge.bottom } : { x1: edge.left, x2: width - edge.right, y1: y(at), y2: y(at) };
    inside.append(drawing("line", { class: "reference", ...place }));
    const left = axis === "x" && x(at) > width * 0.6;
    svg.append(drawing("text", axis === "x"
      ? { x: x(at) + (left ? -6 : 6), y: top ? edge.top + 20 : height - edge.bottom - 8, "text-anchor": left ? "end" : "start" }
      : { x: width - edge.right - 10, y: y(at) - 6 < edge.top + 12 ? y(at) + 16 : y(at) - 6, "text-anchor": "end" }, `${name} ${short(at, 3)}`));
  }
  const dotGroups = dots.map(({ points, color, radius = 2, opacity = 1, onpick }) => drawing("g", { opacity }, ...points.map(([px, py, note, hollow]) => {
    const dot = drawing("circle", {
      cx: x(px), cy: y(py), r: radius, style: hollow ? `fill:var(--panel);stroke:${color};stroke-width:2` : `fill:${color}`,
    }, ...(note ? [drawing("title", {}, note)] : []));
    if (!onpick) return dot;
    const hit = drawing("circle", { cx: x(px), cy: y(py), r: 12, fill: "transparent", style: "cursor:pointer", onclick: () => onpick(px) }, drawing("title", {}, note ?? ""));
    return drawing("g", {}, dot, hit);
  })));
  inside.append(...bars.map(([at, low, high]) => drawing("line", { class: "bar", x1: x(at), x2: x(at), y1: y(low), y2: y(high) })));
  const above = dots.some((group) => group.onpick || group.above);
  if (!above) inside.append(...dotGroups);
  // What is still to come is faint. The present step has a dot on every line.
  const now = spec.cursor === undefined ? null : x(spec.cursor), past = `${id}-past`;
  if (now !== null) svg.append(drawing("clipPath", { id: past }, drawing("rect", { ...frame, width: Math.max(now - edge.left, 0) })));
  for (const { points, color, faded, dashed } of lines) {
    const line = { d: path(points, x, y), style: `stroke:${color}${dashed ? ";stroke-dasharray:5 4" : ""}` }, much = faded === true ? 0.3 : faded ?? 1;
    const whole = (opacity) => drawing("g", { "clip-path": `url(#${id}-frame)` }, drawing("path", { ...line, opacity }));
    if (now === null) inside.append(whole(much));
    else inside.append(whole(0.25 * much), drawing("g", { "clip-path": `url(#${past})` }, drawing("path", { ...line, opacity: much })));
  }
  // Points to click lie on top of the lines, a cloud of data below them.
  if (above) inside.append(...dotGroups);
  if (spec.cursor !== undefined) {
    inside.append(drawing("line", { class: "cursor", x1: x(spec.cursor), x2: x(spec.cursor), y1: edge.top, y2: height - edge.bottom }));
    for (const { points, color, faded } of lines.length <= 6 ? lines : []) {
      const here = faded ? null : points.findLast((p) => p[0] <= spec.cursor);
      if (here && Number.isFinite(y(here[1]))) inside.append(drawing("circle", { cx: x(here[0]), cy: y(here[1]), r: 4, style: `fill:${color};stroke:var(--page);stroke-width:2` }));
    }
  }
  if (spec.tooltip) addTooltip(svg, spec, lines, x, y, width, height, edge);
  if (all.length > 1 && width > 220) svg.append(saveTools(svg, spec, width - edge.right - 8, edge.top + 8));
}

/** The axes of a figure in a journal: a closed frame, with ticks that point inwards on all four sides and shorter ones between them. */
function frameOf(x, y, acrosses, ups, left, top, right, bottom) {
  const marks = [], on = (at, low, high) => at > low + 1 && at < high - 1;
  const mark = (ticks, place, low, high, draw) => { for (const tick of ticks) if (on(place(tick), low, high)) marks.push(...draw(Number(place(tick).toFixed(1)))); };
  const line = (x1, y1, x2, y2) => drawing("line", { x1, y1, x2, y2 });
  const across = (long) => (at) => [line(at, bottom, at, bottom - long), line(at, top, at, top + long)], up = (long) => (at) => [line(left, at, left + long, at), line(right, at, right - long, at)];
  mark(acrosses, x, left, right, across(6));
  mark(between(acrosses, x), x, left, right, across(3));
  mark(ups, y, top, bottom, up(6));
  mark(between(ups, y), y, top, bottom, up(3));
  return drawing("g", { class: "frame" }, drawing("rect", { x: left, y: top, width: right - left, height: bottom - top }), ...marks);
}

/** The places of the short ticks: 2 to 9 in every power of ten, or a round part of the distance between two long ones. */
function between(ticks, { log, low, high }) {
  if (ticks.length < 2) return [];
  const inside = (v) => v >= low && v <= high;
  if (log) {
    if (ticks[1] / ticks[0] > 10.5) return Array.from({ length: Math.round(Math.log10(ticks.at(-1) / ticks[0])) + 1 }, (_, k) => ticks[0] * 10 ** k).filter(inside);
    const found = [];
    for (let power = Math.floor(Math.log10(low)); power <= Math.log10(high); power++) for (let n = 2; n < 10; n++) found.push(n * 10 ** power);
    return found.filter(inside);
  }
  const step = ticks[1] - ticks[0], first = Math.round(step / 10 ** Math.floor(Math.log10(step) + 1e-9)), parts = first === 2 ? 4 : 5, found = [];
  for (let k = -parts; k < parts * ticks.length; k++) if (k % parts) found.push(ticks[0] + (k * step) / parts);
  return found.filter(inside);
}

/** How much room is left between the outermost value and the frame. */
const ROOM = 0.05;

function scale({ log, range }, values, from, to, room = 0) {
  const usable = values.filter((v) => Number.isFinite(v) && (!log || v > 0));
  let low = range?.[0] ?? usable.reduce((a, b) => Math.min(a, b), Infinity);
  let high = range?.[1] ?? usable.reduce((a, b) => Math.max(a, b), -Infinity);
  if (!usable.length && !range) [low, high] = log ? [1, 10] : [0, 1];
  if (low === high) [low, high] = log ? [low / 2, high * 2] : [low - 0.5, high + 0.5];
  const f = log ? Math.log10 : (v) => v;
  let [a, b] = [f(low), f(high)];
  // A curve does not touch its frame. Where nothing is below zero, the axis still begins there.
  const spare = room * (b - a);
  if (range?.[1] === undefined) b += spare;
  if (range?.[0] === undefined && (log || low !== 0)) a -= spare;
  [low, high] = log ? [10 ** a, 10 ** b] : [a, b];
  const place = (v) => from + ((f(v) - a) / (b - a)) * (to - from);
  place.log = log;
  place.low = low;
  place.high = high;
  place.back = (pixel) => a + ((pixel - from) / (to - from)) * (b - a);
  place.ticks = (count) => {
    if (log && b - a >= 1.5) {
      let every = Math.ceil((b - a) / count);
      const found = [], many = (each) => Math.floor(b / each + 1e-9) - Math.ceil(a / each) + 1;
      while (every > 1 && many(every) < 2) every--;
      for (let power = Math.ceil(a / every) * every; power <= b + 1e-9; power += every) found.push(10 ** power);
      return found;
    }
    if (log) {
      const found = [];
      for (let power = Math.floor(a); power <= b; power++) for (const n of [1, 2, 5]) found.push(n * 10 ** power);
      return found.filter((tick) => tick >= low && tick <= high);
    }
    const rough = (high - low) / count, unit = 10 ** Math.floor(Math.log10(rough));
    const steps = [0.2, 0.5, 1, 2, 5, 10].map((n) => n * unit), at = (step) => {
      const found = [];
      for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i++) found.push(i * step);
      return found;
    };
    // One number alone says nothing about the distances.
    let k = steps.findIndex((n) => n >= rough);
    while (k > 0 && at(steps[k]).length < 2) k--;
    return at(steps[k]);
  };
  return place;
}

/** Lines with thousands of points are thinned to the lowest and highest one per pixel. */
function path(points, x, y) {
  const drawn = [];
  let column = null, low, high, last;
  const flush = () => {
    if (column === null) return;
    drawn.push(...[low, high].sort((p, q) => p[0] - q[0]));
    if (last !== low && last !== high) drawn.push(last);
  };
  for (const point of points) {
    const pixel = Math.round(x(point[0]));
    if (pixel !== column) {
      flush();
      [column, low, high] = [pixel, point, point];
    }
    if (point[1] < low[1]) low = point;
    if (point[1] > high[1]) high = point;
    last = point;
  }
  flush();
  let pen = "M";
  return drawn.map(([px, py]) => {
    // A diverged walk predicts numbers so large that SVG cannot read them. Far outside is enough.
    const at = Math.min(Math.max(y(py), -1e6), 1e6);
    if (!Number.isFinite(at)) { pen = "M"; return ""; }
    const command = `${pen}${x(px).toFixed(1)} ${at.toFixed(1)}`;
    pen = "L";
    return command;
  }).join("");
}

function addTooltip(svg, spec, lines, x, y, width, height, edge) {
  const layer = drawing("g", { class: "tip", visibility: "hidden" });
  const hit = drawing("rect", { x: edge.left, y: edge.top, width: width - edge.left - edge.right, height: height - edge.top - edge.bottom, fill: "transparent" });
  svg.append(layer, hit);
  hit.addEventListener("pointerleave", () => layer.setAttribute("visibility", "hidden"));
  hit.addEventListener("pointermove", (event) => {
    const at = Math.round(x.back(event.clientX - svg.getBoundingClientRect().left));
    const rows = lines.map(({ name, color, points }) => ({ name, color, point: points.find((p) => p[0] === at) })).filter((r) => r.point);
    if (!rows.length) return;
    const texts = [`${spec.x.title} ${at}`, ...rows.map((r) => `${r.name}: ${r.point[1] > 0 || !spec.y.log ? short(r.point[1]) : "0"}`)];
    const boxWidth = Math.max(...texts.map((t) => t.length)) * 6.6 + 34, boxHeight = texts.length * 18 + 10;
    const left = Math.max(x(at) + boxWidth + 14 > width ? x(at) - boxWidth - 10 : x(at) + 10, 1);
    layer.replaceChildren(
      drawing("line", { class: "cursor", x1: x(at), x2: x(at), y1: edge.top, y2: height - edge.bottom }),
      ...rows.filter((r) => Number.isFinite(y(r.point[1]))).map((r) => drawing("circle", { cx: x(at), cy: y(r.point[1]), r: 4, style: `fill:${r.color};stroke:var(--panel);stroke-width:2` })),
      drawing("rect", { x: left, y: edge.top, width: boxWidth, height: boxHeight }),
      ...texts.map((t, i) => drawing("text", { x: left + (i ? 24 : 10), y: edge.top + 19 + i * 18 }, t)),
      ...rows.map((r, i) => drawing("circle", { cx: left + 14, cy: edge.top + 15 + (i + 1) * 18, r: 4, style: `fill:${r.color}` })),
    );
    layer.setAttribute("visibility", "visible");
  });
}
