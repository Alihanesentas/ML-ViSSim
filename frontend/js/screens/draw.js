import { element } from "../core/format.js";
import { TONES, prepare } from "../core/neurons.js";
import { slider } from "../core/slider.js";
import { cssColor } from "../core/theme.js";
import { LEAST, PATTERNS, pattern, pointsOf, sheetOfPoints } from "../playground/sheet.js";

const REACH = 3.4, SPRAY = 14, FINGER = 26, SIDE = 64, FREE = { rows: 120, noise: 0.2, outliers: 0 };
const SLIDERS = [{ name: "rows", label: "Points", low: 20, high: 1000, whole: true, fine: true }, { name: "noise", label: "Noise", low: 0, high: 1.5 }, { name: "outliers", label: "Outliers", low: 0, high: 0.3 }];
const color = (name) => `rgb(${cssColor(name)})`;

/** Points by hand or from a pattern. They are a table like any other, and the model learns them at once. */
export const drawing = {
  name: "draw", title: "Draw data", group: "Data", about: "Click or drag to add points, or begin with a pattern. The model learns them at once.", takes: [], time: true, follows: ["sheet", "model"],
  settings: [
    { name: "kind", label: "What is drawn", options: () => ({ curve: "One feature", classes: "Two classes" }) },
    { name: "tool", label: "What the pointer does", options: () => ({ a: "Add points", b: "Add class 1", erase: "Erase" }) },
  ],
  open(host, desk) {
    const canvas = element("canvas", { class: "drawing", tabindex: 0, role: "img", "aria-label": "Points to learn from. Click to add one" }), patterns = element("div", { class: "patterns", role: "group", "aria-label": "Patterns" }), sliders = element("div", { class: "pattern-sliders" });
    host.append(canvas, element("div", { class: "draw-bar" }, patterns, sliders));
    let points = [], kind, board = {}, from = null, made = { ...FREE }, seed = 0, stroke = null, mine = null;

    const size = () => ({ width: canvas.clientWidth, height: canvas.clientHeight });
    /** Classes lie on a plane whose two sides have the same scale, a curve fills the room. */
    const unit = () => { const { width, height } = size(); return kind === "classes" ? Array(2).fill(Math.min(width, height) / (2 * REACH)) : [width / (2 * REACH), height / (2 * REACH)]; };
    const place = (x, y) => { const { width, height } = size(), [u, v] = unit(); return [width / 2 + x * u, height / 2 - y * v]; };
    const back = (left, top) => { const { width, height } = size(), [u, v] = unit(); return [(left - width / 2) / u, (height / 2 - top) / v]; };

    /** What the model says now, if it has learned from what is drawn here. */
    function answer(pen) {
      const { model, sheet, step } = board, names = kind === "curve" ? ["x"] : ["x1", "x2"];
      if (sheet?.sheet.drawn !== kind || !model || model.used.some((name) => !names.includes(name))) return;
      const [run] = model.at(step), { width, height } = size();
      if (kind === "curve") {
        const [left] = back(0, 0), [right] = back(width, 0), xs = Float64Array.from({ length: 241 }, (_, i) => left + ((right - left) * i) / 240), ys = run.predict({ x: xs }, xs.length);
        pen.beginPath();
        xs.forEach((x, i) => pen.lineTo(...place(x, ys[i])));
        Object.assign(pen, { strokeStyle: color(model.color), lineWidth: 2, lineJoin: "round" });
        pen.stroke();
        return;
      }
      const down = Math.max(2, Math.round((SIDE * height) / width)), x1 = new Float64Array(SIDE * down), x2 = new Float64Array(SIDE * down), image = new ImageData(SIDE, down);
      for (let j = 0; j < down; j++) for (let i = 0; i < SIDE; i++) [x1[j * SIDE + i], x2[j * SIDE + i]] = back(((i + 0.5) * width) / SIDE, ((j + 0.5) * height) / down);
      run.predict({ x1, x2 }, x1.length).forEach((said, k) => { const part = 2 * model.chance(said) - 1, [none, end] = [TONES[1], TONES[part < 0 ? 0 : 2]], much = 0.5 * Math.min(Math.abs(part), 1); for (let c = 0; c < 3; c++) image.data[4 * k + c] = none[c] + (end[c] - none[c]) * much; image.data[4 * k + 3] = 255; });
      const small = new OffscreenCanvas(SIDE, down);
      small.getContext("2d").putImageData(image, 0, 0);
      pen.drawImage(small, 0, 0, width, height);
    }

    function paint() {
      const { pen, width, height } = prepare(canvas);
      if (width < 40 || height < 40) return;
      answer(pen);
      Object.assign(pen, { strokeStyle: color("--line"), lineWidth: 1 });
      const [x0, y0] = place(0, 0);
      pen.beginPath(); pen.moveTo(0, y0); pen.lineTo(width, y0); pen.moveTo(x0, 0); pen.lineTo(x0, height); pen.stroke();
      const tones = kind === "classes" ? ["--run-1", "--run-2"].map(color) : [color("--soft")];
      Object.assign(pen, { strokeStyle: color("--stage"), lineWidth: 1 });
      for (const [x, y, c = 0] of points) { pen.beginPath(); pen.arc(...place(x, y), points.length > 500 ? 2.4 : 3.6, 0, 7); pen.fillStyle = tones[c]; pen.fill(); pen.stroke(); }
      if (!points.length) { Object.assign(pen, { fillStyle: color("--soft"), font: '16px "STIX Two Text", serif', textAlign: "center" }); pen.fillText("Click or drag to add points", width / 2, height / 2 - 14); }
    }

    function hand(label) {
      if (points.length < LEAST) { desk.say(`${points.length} of at least ${LEAST} points`); return; }
      if (kind === "classes" && new Set(points.map(([, , c]) => c)).size < 2) { desk.say("add points of the other class as well"); return; }
      mine = sheetOfPoints(points, kind, label ?? "drawn");
      desk.does.useSheet(mine, label ?? `${points.length} points drawn`);
    }

    function take(name) {
      from = name;
      if (PATTERNS[name].kind !== kind) { kind = desk.settings.kind = PATTERNS[name].kind; desk.again(true); }
      points = pattern(name, { ...made, seed });
      bar();
      paint();
      hand(PATTERNS[name].title);
    }

    function bar() {
      patterns.replaceChildren(...Object.entries(PATTERNS).filter(([, one]) => one.kind === kind).map(([name, { title }]) => element("button", { type: "button", "aria-pressed": String(name === from), onclick: () => { if (name === from) seed++; take(name); } }, title)), element("button", { type: "button", class: "clear", onclick: () => { points = []; from = null; bar(); paint(); desk.say(`0 of at least ${LEAST} points`); } }, "Clear"));
      sliders.replaceChildren(...(from ? SLIDERS.map((one) => slider(one, made[one.name], (value, live) => { made[one.name] = value; points = pattern(from, { ...made, seed }); paint(); clearTimeout(bar.wait); bar.wait = setTimeout(() => hand(PATTERNS[from]?.title), live ? 350 : 0); })) : []));
    }

    const near = (event) => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
    function dab(event) {
      const [left, top] = near(event), erase = desk.settings.tool === "erase" || event.buttons === 2 || event.shiftKey;
      if (erase) { points = points.filter(([x, y]) => { const [a, b] = place(x, y); return Math.hypot(a - left, b - top) > (event.pointerType === "touch" ? FINGER : SPRAY); }); return paint(); }
      if (stroke.last && Math.hypot(left - stroke.last[0], top - stroke.last[1]) < SPRAY) return;
      // Dragged, the points scatter a little, as measured ones do.
      const [x, y] = back(left + (stroke.last ? 14 * (Math.random() - 0.5) : 0), top + (stroke.last ? 14 * (Math.random() - 0.5) : 0));
      stroke.last = [left, top];
      points.push([x, y, ...(kind === "classes" ? [desk.settings.tool === "b" ? 1 : 0] : [])].map((v) => Number(v.toFixed(3))));
      paint();
    }
    canvas.addEventListener("contextmenu", (event) => event.preventDefault());
    canvas.addEventListener("pointerdown", (event) => { if (event.button === 1) return; canvas.setPointerCapture(event.pointerId); stroke = {}; if (from) { from = null; bar(); } dab(event); });
    canvas.addEventListener("pointermove", (event) => { if (stroke) dab(event); });
    canvas.addEventListener("lostpointercapture", () => { if (!stroke) return; stroke = null; hand(); });
    bar();
    // A pattern from the shelf is taken once. After that the points are what counts.
    let { pattern: wanted } = desk.settings;
    delete desk.settings.pattern;

    return { show(now) {
      board = now;
      if (PATTERNS[wanted]) { const name = wanted; wanted = null; kind = desk.settings.kind = PATTERNS[name].kind; desk.again(true); return take(name); }
      const theirs = now.sheet?.sheet, other = theirs?.drawn && theirs !== mine && !stroke;
      if (kind !== desk.settings.kind) { kind = desk.settings.kind; if (theirs?.drawn !== kind) { points = []; } from = null; bar(); }
      if (kind === "curve" && desk.settings.tool === "b") desk.settings.tool = "a";
      if (other) { mine = theirs; if (kind !== theirs.drawn) { kind = desk.settings.kind = theirs.drawn; from = null; bar(); desk.again(true); } points = pointsOf(theirs).filter((one) => one.every(Number.isFinite)); }
      paint();
      if (points.length >= LEAST) desk.say(`${points.length} points`);
    } };
  },
};
