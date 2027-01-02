// Draws the cost surface and the paths over it. World units: w0 runs from -1 to 1 along x,
// w1 from 1 to -1 along z, and the height from 0 to TALL.
import * as THREE from "three";
import { Bowl, bowlOf } from "./bowl.js";
import { Cameras, left } from "../core/camera.js";
import { Company } from "./company.js";
import { clearOf, coversOf, roomOf } from "../core/cover.js";
import { element, printed, short } from "../core/format.js";
import { Ground } from "./ground.js";
import { daylight, polished, relief, seeThrough, shadowOf } from "./relief.js";
import { NEAR, Near } from "./near.js";
import { Note } from "./note.js";
import { Swarm } from "./swarm.js";
import { calm } from "../core/page.js";
import { lightAt, spread } from "../core/spectrum.js";
import { isLight } from "../core/theme.js";

const TALL = 0.95;
const BASE = -0.06;
const AROUND = 10; // pixels that stay free around a surface that fills its picture
const LEVELS = 16;
const PIECES = 6000;
const NET = 26;
const ARROW = 0.2;
const BALL = 0.021;
// The dark rim around a ball, as a part of its size, and the shadow around both.
const RING = 1.12, SHADE = 4.6;
/** From so many radii on, a line joins a ball with its place on the ground. */
const APART = 1.5;
// A ball glides to a step nobody waits for. After this many milliseconds a third of the way is left.
const GLIDE = 55;
// Pictures slower than this, in milliseconds, get fewer points while they move, and the full number at rest.
const SLOW = 26, ROUGH = [1, 0.75, 0.55];
// How much of the colour is left at the oldest end of a path.
const OLDEST = 0.45;
// How far from the center the camera is at first. The ball keeps the size it has from there.
const FAR = 5.7;
// A changed surface moves into its new shape. After this many milliseconds a third of the way is left.
const MORPH = 75;
// How thick the sheet of a see-through surface is at its edge.
const SHEET = 0.003;
// A way of at most so many places has its steps marked.
const FEW = 16;
// How much of the surface is left under the nets that some rows make.
const UNDER = 0.4;

/** Draws on a canvas. Without 3D pictures nothing works here, so the page says why it stays empty. */
export function rendererOf(canvas) {
  try {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    return renderer;
  } catch (error) {
    Object.assign(document.getElementById("message"), { textContent: "3D is not available: WebGL is missing or disabled. Try another browser, or enable hardware acceleration in its settings.", className: "bad" });
    throw error;
  }
}

export class Scene {
  constructor(canvas, labels, { onpick = () => {}, names = ["w₀", "w₁", "cost J"], bold = 1, notes = false, pixelRatioLimit } = {}) {
    // bold: how much thicker the paths and larger the balls are, for a small picture
    // notes: whether a click on a step shows its numbers
    Object.assign(this, { names, bold });
    this.note = notes ? new Note(labels) : null;
    this.near = notes ? new Near(this.note.host) : null;
    this.canvas = canvas;
    this.labels = labels;
    this.renderer = rendererOf(canvas);
    this.pixelRatioLimit = pixelRatioLimit;
    this.pixelRatioCap = 2;
    this.updatePixelRatio();
    this.scene = new THREE.Scene();
    lit(this.scene);
    this.world = new THREE.Group();
    this.scene.add(this.world);

    this.cameras = new Cameras(canvas, { ondraw: () => this.draw(), under: (event) => this.#hit(event) });
    this.view = "3d";
    this.look = "clear";
    this.depth = true;
    this.thin = { value: 1 }; // how much thinner the paths are, seen from close up
    this.fine = 1; // the same, when it was last decided which dots stand far enough apart
    this.log = false;
    this.runs = [];
    this.spent = [];
    this.time = 0;

    const pick = (event) => {
      const at = this.#pointAt(event);
      if (at) onpick(at);
    };
    // Not every phone turns two taps into a double-click, so they are counted here.
    let finger = false;
    canvas.addEventListener("dblclick", (event) => { if (!finger) pick(event); });
    const near = (a, b, far, long) => a && b && Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) < far && b.timeStamp - a.timeStamp < long;
    let down = null, tap = null;
    canvas.addEventListener("pointerdown", (event) => {
      finger = event.pointerType === "touch";
      down = event.isPrimary ? event : null;
    });
    canvas.addEventListener("pointerup", (event) => {
      if (!finger || !near(down, event, 10, 300)) return void (tap = null);
      if (near(tap, event, 30, 400)) {
        pick(event);
        tap = null;
      } else tap = event;
    });
    if (this.note) this.#connectNote(() => down);
    // What lies over the picture takes room from it, so it counts too.
    const watcher = new ResizeObserver(() => this.#resize());
    for (const part of [canvas, ...(canvas.closest("#stage")?.querySelectorAll("#view, #places, #company, #depth-scale") ?? [])]) watcher.observe(part);
    this.#resize();
  }

  /** A click on a dot opens the numbers of its step, one beside it closes them. To turn the picture is no click. */
  #connectNote(begun) {
    const { canvas, note } = this;
    canvas.addEventListener("pointerup", (event) => {
      const down = begun();
      if (!event.isPrimary || event.button || !down || Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) > 6 || event.timeStamp - down.timeStamp > 600) return;
      const step = this.#stepAt(event);
      if (step) note.open(this.runs[step.i], step.i, step.k, this.runs[step.i].color);
      else note.close();
      note.point(null);
      this.draw();
    });
    const look = (event) => {
      this.pointer = (event.type === "pointermove" || event.type === "wheel") && event.pointerType !== "touch" && !event.buttons ? event : null;
      this.#hover();
    };
    for (const kind of ["pointermove", "pointerleave", "pointerdown", "wheel"]) canvas.addEventListener(kind, look, { passive: true });
    document.addEventListener("keydown", ({ key }) => { if (key === "Escape") note.close(); });
  }

  /** The page has another look, so everything is painted anew. */
  recolour() {
    if (!this.grid) return;
    this.rebuild();
    if (this.swarm) this.setSwarm(...this.crowdOf);
  }

  /** Opens the numbers of a step, as a click on its dot does. */
  openStep(i, k) {
    const run = this.runs[i];
    if (this.note && run && k < run.cost.length) this.note.open(run, i, k, run.color);
    this.draw();
  }

  get camera() { return this.cameras.camera; }

  /** Whether one can look through the surface. A map has nothing behind it. */
  get clear() { return this.look === "clear" && this.view === "3d"; }

  /** look: "clear" for a see-through surface in a coordinate box, "solid" for a block */
  setLook(look) {
    this.look = look;
    this.rebuild();
  }

  setView(view) {
    this.cameras.setFlat(view === "2d", () => {
      const { clear } = this;
      this.view = view;
      if (clear !== this.clear) this.rebuild();
      this.setTime(this.time);
    });
  }

  /** Whether the height is shown in colour as well, from red at the top to violet at the lowest place. */
  setDepth(on) {
    this.depth = on;
    this.rebuild();
  }

  /** Keep the first ball that is still walking in the middle of the picture. */
  follow(on) {
    this.cameras.goal = on ? () => {
      const { walkers = [] } = this, walker = walkers.find((w) => w.ball.visible && this.time < w.steps) ?? walkers.find((w) => w.ball.visible);
      return walker ? walker.ball.position.clone() : this.cameras.turning.target.clone();
    } : null;
    this.draw();
  }

  /**
   * grid: { w0, w1, cost } of the backend, minimum: { places: [w, ...], cost },
   * ring: the region around every minimum that the data cannot tell apart from it, or null
   * range: see setRange
   */
  setSurface(grid, minimum, ring, log, range = this.range) {
    this.ring = ring;
    this.grid = grid;
    this.minimum = minimum;
    this.log = log;
    this.own = { floor: Math.min(minimum.cost, ...grid.cost.map((row) => Math.min(...row))), top: Math.max(...grid.cost.map((row) => Math.max(...row))) };
    this.setRange(range);
  }

  /** Draw the heights between two given costs, { floor, top }. Without them, between the lowest and highest of this surface. */
  setRange(range) {
    this.range = range;
    Object.assign(this, this.own, range);
    this.rebuild(true);
  }

  setHeight(log) {
    this.log = log;
    this.rebuild(true);
  }

  /** Whether the bowl is drawn whose bottom the next step goes to. */
  setBowls(on) {
    this.bowls = on;
    this.setTime(this.time);
  }

  /** Whether the ground is drawn that the rows of the next step see. Seen from above it would show nothing. */
  setGrounds(on) {
    this.grounds = on;
    this.setTime(this.time);
  }

  /** A clear surface steps back while nets hang over it. */
  #veil() {
    if (!this.ground || !this.clear) return;
    const under = (this.walkers ?? []).some(({ ground }) => ground?.group.visible);
    this.ground.material.uniforms.opacity.value = (this.depth ? 0.96 : 0.42) * (under ? UNDER : 1);
  }

  /**
   * runs: [{ color, w0, w1, cost, slope0, slope1, bowl, ground }] with one value per step. Not every run
   * has bowls. ground(step), where there is one, gives the costs that the next step sees, a net over the
   * whole range, null for none, or undefined while they are on their way.
   */
  setRuns(runs) {
    this.runs = runs;
    this.note?.close();
    this.note?.point(null);
    this.#buildRuns();
    this.setTime(this.time);
  }

  /**
   * Hundreds of walks in place of the runs, or null to show the runs again.
   * walks: see Swarm, colors: the CSS colour of every walk
   */
  setSwarm(walks, colors) {
    this.crowdOf = [walks, colors];
    this.#clear("crowd");
    const known = new Map(), color = (name) => known.get(name) ?? known.set(name, this.#color(name)).get(name);
    this.swarm = walks && new Swarm(walks, colors.map(color), soft());
    this.crowd = this.swarm?.group;
    if (this.swarm) this.world.add(this.crowd);
    this.#laySwarm();
    this.setTime(this.time);
  }

  #laySwarm() {
    if (this.paths) this.paths.visible = !this.swarm;
    // While the surface moves into another shape, the balls wait.
    if (this.crowd) this.crowd.visible = !this.morphing;
    if (this.swarm && !this.morphing) this.swarm.lay((w0, w1) => this.#onMap(w0, w1), (u, v) => this.#ground(u, v), this.clear ? 0 : 0.01);
  }

  height(cost) {
    const range = this.top - this.floor || 1;
    const part = Math.max(cost - this.floor, 0) / range;
    return TALL * (this.log ? Math.log1p(part * 999) / Math.log(1000) : part);
  }

  /** The height of any cost. Below the lowest place of the surface it goes on as steeply as it is there. */
  #further(cost) {
    const part = (cost - this.floor) / (this.top - this.floor || 1);
    return part < 0 ? TALL * part * (this.log ? 999 / Math.log(1000) : 1) : this.height(cost);
  }

  /** What the shown height means: the cost at a part of the full height. */
  costAt(part) {
    return this.floor + (this.top - this.floor) * (this.log ? (1000 ** part - 1) / 999 : part);
  }

  /** Where a cost stands on the scale of the colours, for whoever draws it beside the surface. */
  toneOf(cost) { return this.toneAt(this.height(cost) / TALL); }

  /** Draw everything new. `morph`: let the surface move from its present shape into the new one. */
  rebuild(morph = false) {
    if (!this.grid) return;
    this.#clear("surface");
    this.surface = new THREE.Group();
    this.world.add(this.surface);
    const { cost } = this.grid, n = cost.length;
    this.goal = cost.map((row) => row.map((c) => this.height(c)));
    this.morphing = morph && !calm() && this.heights?.length === n;
    if (!this.morphing) this.heights = this.goal;
    this.shades = this.#shades();
    const place = (i) => (2 * i) / (n - 1) - 1;

    const position = [], index = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        position.push(place(j), 0, -place(i));
        if (i && j) {
          const a = (i - 1) * n + j - 1, b = a + 1, c = a + n, d = c + 1;
          index.push(a, b, c, b, d, c);
        }
      }
    }
    const top = new THREE.BufferGeometry();
    top.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    // While the surface moves, it already has the light of its new shape.
    top.setAttribute("day", new THREE.BufferAttribute(daylight(this.goal), 2));
    top.setIndex(index);
    const { clear } = this;
    this.ground = new THREE.Mesh(top, relief({
      shades: this.shades, tall: TALL, levels: LEVELS, line: this.#color("--contour"), calm: !!this.honest,
      strength: 0.26, opacity: 1, relief: this.view === "2d" ? 0.55 : 1,
    }));
    this.ground.material.transparent = clear;
    this.#veil();
    this.ground.frustumCulled = false;
    this.surface.add(this.ground);
    this.#buildBox(clear);
    if (clear) {
      this.#buildNet();
      this.surface.add(this.#shadow());
    }
    this.#shape();
    this.#buildRuns();
    this.#laySwarm();
    this.setTime(this.time);
  }

  /** Take a group out of the picture. What it holds is given back once its successor is drawn, which shares its shaders. */
  #clear(group) {
    if (!this[group]) return;
    this[group].removeFromParent();
    this.spent.push(this[group]);
  }

  #dispose() {
    for (const group of this.spent.splice(0)) group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
  }

  /** Give the surface, and all that lies on it, the present heights. */
  #shape() {
    const h = this.heights, n = h.length, { clear } = this;
    const place = (i) => (2 * i) / (n - 1) - 1;
    const { position } = this.ground.geometry.attributes;
    for (let i = 0, k = 0; i < n; i++) for (let j = 0; j < n; j++, k++) position.array[3 * k + 1] = h[i][j];
    position.needsUpdate = true;
    this.ground.geometry.computeVertexNormals();
    // The raycaster remembers where the surface was.
    this.ground.geometry.boundingSphere = this.ground.geometry.boundingBox = null;
    if (clear) this.#shapeNet(place);

    this.#clear("marks");
    this.marks = new THREE.Group();
    this.surface.add(this.marks);
    this.#buildWalls(place);
    // The floor below a see-through surface is its map.
    if (clear) {
      const map = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(this.#contours(place), 3));
      this.marks.add(behind(this.#lines(map.scale(1, 0, 1).translate(0, BASE, 0), "--map", 0.35)));
    }

    this.rounds = [];
    for (const w of this.ring ? this.minimum.places : []) {
      const points = this.ring.map(([a, b]) => {
        const [u, v] = this.#onMap(w[0] + a, w[1] + b), height = this.#ground(u, v);
        return height === null ? null : new THREE.Vector3(u, height + (clear ? 0 : 0.006), -v);
      });
      if (points.includes(null)) continue;
      this.rounds.push(flatOf([...points, points[0]]));
      const curve = new THREE.CatmullRomCurve3(points, true);
      this.marks.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 144, clear ? 0.0025 : 0.0045, 6, true), veil(this.#color("--ink"), 1)));
      this.marks.children.at(-1).renderOrder = 1;
    }

    if (clear) {
      const stems = this.minimum.places.flatMap((w) => {
        const [u, v] = this.#onMap(...w);
        return this.#ground(u, v) === null ? [] : [u, BASE, -v, u, this.morphing ? this.#ground(u, v) : this.height(this.minimum.cost), -v];
      });
      const stem = new THREE.BufferGeometry();
      stem.setAttribute("position", new THREE.Float32BufferAttribute(stems, 3));
      this.marks.add(Object.assign(this.#lines(stem, "--ink", 0.4), { renderOrder: 1 }));
    }
  }

  /** One frame of the way from the present shape to the new one. */
  #morph(ms) {
    if (!this.morphing) return false;
    const part = 1 - left(ms, MORPH);
    let far = 0;
    this.heights = this.heights.map((row, i) => row.map((h, j) => {
      const way = this.goal[i][j] - h;
      far = Math.max(far, Math.abs(way));
      return h + way * part;
    }));
    if (far < 0.002) {
      this.heights = this.goal;
      this.morphing = false;
    }
    this.#shape();
    this.#buildRuns();
    if (!this.morphing) this.#laySwarm();
    this.setTime(this.time);
    return this.morphing;
  }

  /** The colours from the lowest to the highest place, as a list of red, green and blue. */
  #shades() {
    this.toneAt = spread(this.goal.flat().map((height) => height / TALL));
    if (this.depth) return Float32Array.from(Array.from({ length: 256 }, (_, k) => lightAt(this.toneAt(k / 255))).flat());
    const names = ["--low", "--high"];
    const colors = names.map((name) => this.#color(name)), mix = new THREE.Color(), out = new Float32Array(3 * 256);
    for (let k = 0; k < 256; k++) {
      const at = (k / 255) * (colors.length - 1), i = Math.min(Math.floor(at), colors.length - 2);
      mix.lerpColors(colors[i], colors[i + 1], at - i).toArray(out, 3 * k);
    }
    return out;
  }

  /** The colour of a height, as [red, green, blue] in linear light. */
  #shadeOf(height) {
    const at = 3 * Math.round(Math.min(Math.max(height / TALL, 0), 1) * (this.shades.length / 3 - 1));
    return this.shades.subarray(at, at + 3);
  }

  /** The shadow of a see-through surface on the floor, in which its colours shine a little. */
  #shadow() {
    const last = this.goal.length - 1, at = (part) => Math.round(((part + 1) / 2) * last), light = isLight();
    const shadow = shadowOf((u, v) => this.#shadeOf(this.goal[at(v)][at(u)]), new THREE.Color(light ? 0x2a3040 : 0x000000), this.depth ? (light ? 0.35 : 0.3) : 0, light ? 0.24 : 0.42);
    shadow.position.y = BASE - 0.004;
    return behind(shadow, 1);
  }

  #lines(geometry, color, opacity) {
    return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: this.#color(color), transparent: true, opacity, depthWrite: false }));
  }

  /** The surface as a net of thin lines along w0 and w1. */
  #buildNet() {
    const n = this.heights.length, corners = [];
    for (let line = 0; line <= NET; line++) {
      const k = Math.round((line / NET) * (n - 1));
      for (let m = 1; m < n; m++) corners.push([k, m - 1], [k, m], [m - 1, k], [m, k]);
    }
    const net = new THREE.BufferGeometry();
    net.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * corners.length), 3));
    this.net = { corners, lines: this.#lines(net, "--net", this.depth ? 0.04 : 0.16) };
    this.net.lines.frustumCulled = false;
    // Where hidden things are to look hidden, the surface goes on covering what comes after it.
    if (!this.honest) seeThrough(this.net.lines);
    this.surface.add(this.net.lines);
  }

  #shapeNet(place) {
    const { corners, lines } = this.net, { position } = lines.geometry.attributes;
    corners.forEach(([i, j], k) => {
      position.array[3 * k] = place(j);
      position.array[3 * k + 1] = this.heights[i][j];
      position.array[3 * k + 2] = -place(i);
    });
    position.needsUpdate = true;
  }

  /** The cost axis at every corner and the rules on every wall. Only those behind the surface are shown. */
  #buildBox(clear) {
    this.costTicks = this.#costTicks();
    this.walls = [];
    const add = (points, opacity) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
      const lines = behind(this.#lines(geometry, "--soft", opacity));
      this.surface.add(lines);
      return lines;
    };
    for (const x of [-1, 1]) {
      for (const z of [-1, 1]) {
        const marks = this.costTicks.flatMap(({ height }) => [x, height, z, x * 1.03, height, z * 1.03]);
        this.walls.push({ lines: add([x, BASE, z, x, TALL, z, ...marks], 0.6), axis: [x, z] });
      }
    }
    if (!clear) return;
    const across = ticks(this.grid.w0).map((t) => t.part), along = ticks(this.grid.w1).map((t) => -t.part);
    add([-1, 1].flatMap((s) => [s, BASE, -1, s, BASE, 1, -1, BASE, s, 1, BASE, s]), 0.4);
    add([...across.flatMap((u) => [u, BASE, -1, u, BASE, 1]), ...along.flatMap((v) => [-1, BASE, v, 1, BASE, v])], 0.1);
    for (const side of [-1, 1]) {
      const heights = this.costTicks.map((t) => t.height);
      const x = [...heights.flatMap((h) => [side, h, -1, side, h, 1]), ...along.flatMap((v) => [side, BASE, v, side, TALL, v])];
      const z = [...heights.flatMap((h) => [-1, h, side, 1, h, side]), ...across.flatMap((u) => [u, BASE, side, u, TALL, side])];
      this.walls.push({ lines: add(x, 0.12), x: side }, { lines: add(z, 0.12), z: side });
    }
  }

  /** Round costs and how high they are drawn. */
  #costTicks() {
    const range = [this.floor, this.top];
    if (!(this.top > this.floor)) return [{ value: this.floor, height: 0 }];
    const values = this.log ? [0, 0.25, 0.5, 0.75, 1].map((part) => Number(this.costAt(part).toPrecision(3))) : ticks(range).map((t) => t.value);
    const inside = [...new Set(values)].filter((value) => value >= this.floor && value <= this.top);
    return inside.map((value) => ({ value, height: this.height(value) }));
  }

  #buildWalls(place) {
    const n = this.heights.length;
    // Walls down to a base, so that the surface reads as one solid block. A see-through one is a thin sheet.
    const wall = [], corner = [], tint = [], { clear } = this, foot = this.#color("--wall"), color = new THREE.Color(), bright = isLight() ? 1.35 : 1;
    const edge = [];
    for (let k = 0; k < n; k++) edge.push([k, 0, 0], [n - 1, k, 1], [k, n - 1, 2], [0, k, 3]);
    for (const side of [0, 1, 2, 3]) {
      const points = edge.filter((e) => e[2] === side);
      points.forEach(([j, i], k) => {
        const height = this.heights[i][j], low = clear ? height - SHEET : BASE;
        wall.push(place(j), height, -place(i), place(j), low, -place(i));
        color.setRGB(...this.#shadeOf(height));
        // The colour of the edge runs out towards the base.
        tint.push(...color.multiplyScalar(bright * (clear ? 0.8 : 0.62)), ...(clear ? color.multiplyScalar(0.6) : color.lerp(foot, 0.86)));
        if (k) {
          const a = wall.length / 3 - 4;
          corner.push(a, a + 1, a + 2, a + 2, a + 1, a + 3);
        }
      });
    }
    const walls = new THREE.BufferGeometry();
    walls.setAttribute("position", new THREE.Float32BufferAttribute(wall, 3));
    walls.setAttribute("color", new THREE.Float32BufferAttribute(tint, 3));
    walls.setIndex(corner);
    walls.computeVertexNormals();
    this.marks.add(new THREE.Mesh(walls, new THREE.MeshStandardMaterial({ roughness: 0.9, side: THREE.DoubleSide, vertexColors: true })));
  }

  /** Lines of equal height, cut out of the triangles of the surface. */
  #contours(place) {
    const h = this.heights, n = h.length, out = [], gap = TALL / LEVELS;
    const cut = (at, p, q) => {
      const t = (at - p[2]) / (q[2] - p[2]);
      out.push(p[0] + t * (q[0] - p[0]), at + 0.001, -(p[1] + t * (q[1] - p[1])));
    };
    for (let i = 1; i < n; i++) {
      for (let j = 1; j < n; j++) {
        const [p, q, r, s] = [h[i - 1][j - 1], h[i - 1][j], h[i][j - 1], h[i][j]];
        // Most cells lie between two levels and have no line.
        const first = Math.max(Math.floor(Math.min(p, q, r, s) / gap) + 1, 1), last = Math.min(Math.floor(Math.max(p, q, r, s) / gap), LEVELS - 1);
        if (first > last) continue;
        const left = place(j - 1), right = place(j), low = place(i - 1), high = place(i);
        const a = [left, low, p], b = [right, low, q], c = [left, high, r], d = [right, high, s];
        for (let level = first; level <= last; level++) {
          const at = level * gap;
          for (const triangle of [[a, b, c], [b, d, c]]) {
            const above = triangle.filter((p) => p[2] >= at), below = triangle.filter((p) => p[2] < at);
            if (!above.length || !below.length) continue;
            const [alone, pair] = above.length === 1 ? [above[0], below] : [below[0], above];
            cut(at, alone, pair[0]);
            cut(at, alone, pair[1]);
          }
        }
      }
    }
    return out;
  }

  /** Where a pair of variables is on the map: both from -1 to 1 while it is in view. */
  #onMap(w0, w1) {
    const part = (axis, w) => (2 * (w - axis[0])) / (axis.at(-1) - axis[0]) - 1;
    return [part(this.grid.w0, w0), part(this.grid.w1, w1)];
  }

  /** Lines that lie on the surface: [{ color, points: [[w0, w1], ...] }]. What leaves the picture is cut off. */
  setLens(lines) {
    this.#clear("lens");
    if (lines?.length && this.grid) {
      this.lens = new THREE.Group();
      for (const { color, points } of lines) {
        const pieces = [], places = points.map(([a, b]) => { const [u, v] = this.#onMap(a, b), height = this.#ground(u, v); return height === null ? null : new THREE.Vector3(u, height + 0.012, -v); });
        places.forEach((place, k) => { if (k && place && places[k - 1]) pieces.push(places[k - 1], place); });
        const line = this.#lines(new THREE.BufferGeometry().setFromPoints(pieces), color, 1);
        line.renderOrder = 20;
        this.lens.add(line);
        if (this.honest) { const hidden = this.#lines(line.geometry.clone(), color, 0.3); only(hidden.material); this.lens.add(Object.assign(hidden, { renderOrder: 19 })); }
      }
      this.world.add(this.lens);
    }
    this.draw();
  }

  /** The height of the drawn surface at a place on the map, or null outside. */
  #ground(u, v) {
    if (!(Math.abs(u) <= 1 && Math.abs(v) <= 1)) return null;
    const n = this.heights.length, x = ((u + 1) / 2) * (n - 1), y = ((v + 1) / 2) * (n - 1);
    const j = Math.min(Math.floor(x), n - 2), i = Math.min(Math.floor(y), n - 2), s = x - j, t = y - i;
    const h = this.heights;
    return (1 - t) * ((1 - s) * h[i][j] + s * h[i][j + 1]) + t * ((1 - s) * h[i + 1][j] + s * h[i + 1][j + 1]);
  }

  #buildRuns() {
    this.#clear("paths");
    this.paths = new THREE.Group();
    this.world.add(this.paths);
    if (!this.grid) return;
    this.paths.visible = !this.swarm;
    const up = new THREE.Vector3(0, 1, 0), nowhere = new THREE.Matrix4().makeScale(0, 0, 0);
    const ink = veil(this.#color("--ink"), 0.75);
    const spans = [this.grid.w0, this.grid.w1].map((axis) => axis.at(-1) - axis[0]);
    this.walkers = this.runs.map((run, order) => {
      const places = run.w0.map((w, k) => this.#onMap(w, run.w1[k]));
      const inside = ([u, v]) => Math.abs(u) <= 1 && Math.abs(v) <= 1;
      // The line follows the ground, so long steps are cut into short pieces.
      const lengths = places.slice(1).map((p, k) => (inside(p) || inside(places[k]) ? Math.min(Math.hypot(p[0] - places[k][0], p[1] - places[k][1]), 4) : 0));
      const piece = Math.max(0.02, (2 * lengths.reduce((a, b) => a + b, 0)) / (this.morphing ? PIECES / 4 : PIECES));
      const color = this.#color(run.color), age = { value: 1 };
      const matrices = [], until = [0];
      // A solid surface would swallow half of a line that lies exactly on it.
      const lift = this.clear && !this.honest ? 0 : 0.006 + order * 0.002, thick = (this.clear ? 0.0034 : 0.0038) * this.bold, rim = 1.9;
      lengths.forEach((length, k) => {
        const count = Math.ceil(length / piece);
        const point = (part) => {
          const u = places[k][0] + part * (places[k + 1][0] - places[k][0]);
          const v = places[k][1] + part * (places[k + 1][1] - places[k][1]);
          const height = this.#ground(u, v);
          return height === null ? null : new THREE.Vector3(u, height + lift, -v);
        };
        for (let c = 0; c < count; c++) {
          const from = point(c / count), to = point((c + 1) / count);
          if (!from || !to) { matrices.push(nowhere); continue; }
          const along = to.clone().sub(from), size = along.length();
          matrices.push(new THREE.Matrix4().compose(from.add(to).multiplyScalar(0.5), new THREE.Quaternion().setFromUnitVectors(up, along.normalize()), new THREE.Vector3(1, size * 1.02, 1)));
        }
        until.push(matrices.length);
      });
      // An edge keeps the line apart from the surface and from itself where it crosses. On paper it is white.
      const line = new THREE.InstancedMesh(new THREE.CylinderGeometry(thick, thick, 1, 8, 1, true), thinning(fading(color, age), this.thin), Math.max(matrices.length, 1));
      const edge = new THREE.InstancedMesh(new THREE.CylinderGeometry(thick * rim, thick * rim, 1, 8, 1, true), thinning(fading(this.#color("--edge"), age, this.honest ? 0.75 : 0.3), this.thin), line.instanceMatrix.count);
      matrices.forEach((m, k) => line.setMatrixAt(k, m));
      const middles = flatOf(matrices.map((m) => (m === nowhere ? null : new THREE.Vector3().setFromMatrixPosition(m))));
      edge.instanceMatrix = line.instanceMatrix;
      // A short way has a dot at every step. On a long one they would only be beads on the line.
      const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(thick * 1.9, 14, 10), thinning(veil(color, 1), this.thin, true), places.length);
      const part = () => {
        let shown = null;
        places.forEach((p, k) => {
          const apart = places.length <= FEW && inside(p) && (!shown || Math.hypot(p[0] - shown[0], p[1] - shown[1]) > thick * this.fine * 24);
          if (apart) shown = p;
          dots.setMatrixAt(k, apart ? new THREE.Matrix4().makeTranslation(p[0], this.#lying(p, run.cost[k]) + lift, -p[1]) : nowhere);
        });
        dots.instanceMatrix.needsUpdate = true;
      };
      part();
      // What the surface hides is drawn once more, dotted and faint, so that nobody takes it for a place on its front.
      const hidden = this.clear && this.honest ? new THREE.InstancedMesh(line.geometry, thinning(dotted(fading(color, age, 0.55)), this.thin), line.instanceMatrix.count) : null;
      if (hidden) Object.assign(hidden, { instanceMatrix: line.instanceMatrix, frustumCulled: false, renderOrder: 1 });
      // A shadow and a dark rim set the ball off from its path, and a pin shows where it stands on the map.
      const ball = new THREE.Group(), shadow = new THREE.Sprite(new THREE.SpriteMaterial({ map: soft(), color: 0x000000, opacity: 0.5, depthWrite: false }));
      shadow.scale.setScalar(BALL * SHADE);
      const ring = new THREE.Mesh(new THREE.SphereGeometry(BALL * RING, 40, 28), veil(this.#color("--edge"), 1)), core = new THREE.Mesh(new THREE.SphereGeometry(BALL, 48, 32), polished(color));
      ball.add(shadow, ring, core);
      // A ball in a narrow valley is wider than the valley. It is seen whole, unless its middle is hidden.
      if (hidden) for (const part of [shadow, ring, core]) part.onBeforeRender = () => { part.material.depthTest = this.#between(this.camera.position, ball.position.toArray(), 0); };
      if (hidden) ball.add(Object.assign(new THREE.Mesh(core.geometry, only(veil(color, 0.35))), { renderOrder: 1 }));
      const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.0012, 0.0012, 1, 6), veil(this.#color("--ink"), 0.35));
      // The ground is the cost over two directions. With more weights the ball has the cost of all of them, so it can hang above or below its place there.
      const stem = new THREE.Group(), rod = new THREE.CylinderGeometry(0.0026, 0.0026, 1, 8), foot = new THREE.SphereGeometry(BALL * 0.4, 20, 14), shown = veil(color, 1), behind = only(veil(color, 0.5));
      for (const [shape, look] of [[rod, shown], [foot, shown], [rod, behind], [foot, behind]]) stem.add(Object.assign(new THREE.Mesh(shape, look), { renderOrder: 5 }));
      for (const mesh of [line, edge, dots]) mesh.frustumCulled = false;
      // Points down the steepest way. It is laid out along y and turned into place for every step.
      const arrow = new THREE.Group(), shaft = new THREE.CylinderGeometry(0.0022, 0.0022, 0.87, 8), tip = new THREE.ConeGeometry(0.0095, 0.13, 18);
      arrow.add(new THREE.Mesh(shaft.translate(0, 0.435, 0), ink), new THREE.Mesh(tip.translate(0, 0.935, 0), ink));
      const ways = run.slope0.map((slope, k) => {
        const [u, v] = [-slope / spans[0], -run.slope1[k] / spans[1]], size = Math.hypot(u, v);
        return size > 0 && Number.isFinite(size) ? [u / size, v / size] : null;
      });
      // Painted from the back to the front, over the surface: it would dull what lies on it.
      [pin, edge, line, dots, arrow.children[0], arrow.children[1], shadow, ring, core].forEach((part, k) => { part.renderOrder = k + 1; });
      const bowl = new Bowl(color, 12 + 2 * order);
      const ground = run.ground && new Ground(color, 40 + 2 * order);
      if (ground) this.paths.add(ground.group);
      this.paths.add(line, edge, dots, ball, pin, stem, arrow, bowl.group);
      if (hidden) this.paths.add(hidden);
      const company = run.company && new Company(run, color, 60 + 2 * order);
      if (company) this.paths.add(company.group);
      return { run, bowl, ground, company, arrow, ways, places, costs: run.cost, color: bytes(color), until, age, lines: hidden ? [line, edge, hidden] : [line, edge], middles, dots, part, ball, pin, stem, off: 0, steps: places.length - 1 };
    });
  }

  /**
   * Show every run up to this step. The steps are those the backend has calculated. Between two of them a ball rolls
   * along the straight line that joins them, so that the eye can follow it. `glide`: it also rolls to a step next to it
   * when nothing plays.
   */
  setTime(time, glide = false) {
    this.time = time;
    this.seen = glide && !calm() && Math.abs(time - (this.seen ?? time)) < 1.5 ? this.seen : time;
    this.#lay(this.seen);
    this.swarm?.setStep(Math.floor(time));
    for (const walker of this.walkers ?? []) {
      const step = Math.min(Math.floor(time), walker.steps);
      walker.dots.count = step + 1;
      const { run, bowl } = walker, bend = this.bowls && !this.morphing && !this.swarm && run.bowl?.[step];
      bowl.lay(bend ? bowlOf([run.w0[step], run.w1[step]], [run.slope0[step], run.slope1[step]], bend) : null, run.cost[step], (w0, w1) => this.#onMap(w0, w1), (cost) => this.#further(cost), BASE);
      if (walker.company) {
        if (this.morphing) walker.company.group.visible = false;
        else walker.company.lay(step, (w0, w1) => this.#onMap(w0, w1), (a, b) => this.#ground(a, b), this.#under());
      }
      if (walker.ground) {
        const seen = this.grounds && this.view === "3d" && !this.morphing && !this.swarm ? run.ground(step) : null;
        if (seen !== undefined) walker.ground.go(seen && Array.from(seen, (cost) => this.#further(cost)), TALL, BASE);
      }
    }
    this.#veil();
    this.draw();
  }

  /** Every ball at this time, which may lie between two steps, and its path up to there. */
  #lay(time) {
    for (const walker of this.walkers ?? []) {
      const { steps, places, costs, until, lines, age, ball, pin, stem, ways } = walker;
      const step = Math.min(Math.floor(time), steps), next = Math.min(step + 1, steps), part = step < steps && !calm() ? time - step : 0;
      const along = part * part * (3 - 2 * part), from = places[step], to = places[next], [u, v] = from.map((at, k) => at + along * (to[k] - at));
      const pieces = Math.round(until[step] + along * (until[next] - until[step]));
      for (const line of lines) line.count = pieces;
      age.value = Math.max(pieces, 1);
      ball.visible = Math.abs(u) <= 1 && Math.abs(v) <= 1;
      pin.visible = ball.visible && this.clear;
      const ahead = step === steps ? null : ways[step];
      // The arrow turns with the ball, and never through nothing.
      walker.way = ahead && ways[next] ? unit(ahead.map((v, k) => v + along * (ways[next][k] - v))) ?? ahead : ahead;
      stem.visible = false;
      walker.off = 0;
      if (!ball.visible) { this.#aim(walker); continue; }
      // At a step it lies at its exact cost, and between two of them on the ground that is drawn.
      const off = ([a, b], k) => { const ground = this.#ground(a, b); return ground === null ? 0 : this.#lying([a, b], costs[k]) - ground; };
      const height = along ? this.#ground(u, v) + (1 - along) * off(from, step) + along * off(to, next) : this.#lying(from, costs[step]);
      ball.position.set(u, height + this.#under(), -v);
      pin.position.set(u, (height + BASE) / 2, -v);
      pin.scale.y = height - BASE;
      const below = this.#ground(u, v);
      walker.off = below === null ? 0 : (height - below) / BALL;
      stem.visible = this.clear && Math.abs(walker.off) > APART;
      if (stem.visible) stem.children.forEach((part, k) => { const isRod = k % 2 === 0; part.position.set(u, isRod ? (height + below) / 2 : below, -v); if (isRod) part.scale.y = Math.abs(height - below); });
      this.#aim(walker);
    }
  }

  /** Lets the balls roll on to the step that is shown. Returns whether they are still on their way. */
  #roll(ms) {
    if (this.seen === undefined || this.seen === this.time) return false;
    this.seen = Math.abs(this.time - this.seen) < 0.004 ? this.time : this.time + (this.seen - this.time) * left(ms, GLIDE);
    this.#lay(this.seen);
    return this.seen !== this.time;
  }

  /** How high a calculated cost is drawn. While the surface still moves, its points move with it. */
  #lying([u, v], cost) { return this.morphing ? this.#ground(u, v) : this.height(cost); }

  /** How far the middle of a ball is above its cost: on a solid surface it lies on top. */
  #under() { return this.clear && !this.honest ? 0 : BALL * RING; }

  /**
   * Turns the first view so that the end of every run can be seen, with as much of its way as possible. It stays as near to the
   * usual view as that allows. A hill between the viewer and the end would make a valley look like its slope.
   */
  face() {
    const { cameras } = this, target = cameras.turning.target.set(0, 0.36, 0), usual = new THREE.Spherical().setFromVector3(new THREE.Vector3(2.42, 4.06, 3.81));
    // While the surface still moves, the view is chosen for the shape that it is going to have.
    const { heights, morphing } = this;
    Object.assign(this, { heights: this.goal ?? heights, morphing: false });
    const ways = (this.walkers ?? []).map(({ places, costs }) => places.flatMap((at, k) => (Math.abs(at[0]) <= 1 && Math.abs(at[1]) <= 1 ? [[at[0], (k === places.length - 1 ? this.#lying(at, costs[k]) : this.#ground(...at)) + BALL * RING, -at[1]]] : []))).filter((way) => way.length);
    let best;
    for (const down of [1, 0.75, 0.5, 0.25]) for (let k = -11; k <= 12 && ways.length; k++) {
      const turn = (k * Math.PI) / 12, eye = new THREE.Vector3().setFromSpherical(new THREE.Spherical(usual.radius, usual.phi * down, usual.theta + turn)).add(target);
      let score = -0.5 * Math.abs(turn) / Math.PI - 0.6 * (1 - down);
      for (const way of ways) {
        const some = way.filter((_, i) => i % Math.ceil(way.length / 40) === 0), end = way.at(-1);
        // The end counts most, and best with some air around it.
        score += (4 * !this.#between(eye, end, 0.002) + !this.#between(eye, end, -0.02) + some.filter((at) => !this.#between(eye, at, 0)).length / some.length) / ways.length;
      }
      if (!best || score > best.score + 1e-9) best = { score, eye };
    }
    if (best && this.view !== "2d") {
      cameras.space.position.copy(best.eye);
      cameras.space.lookAt(target);
      if (this.fills) this.#fill(target);
    }
    Object.assign(this, { heights, morphing });
    this.draw();
  }

  /** Brings the surface with its numbers as near as the picture has room for, and into the middle of it. */
  #fill(target) {
    this.#resize();
    const { space } = this.cameras, { clientWidth: width, clientHeight: height } = this.canvas, sides = [-1, -0.5, 0, 0.5, 1];
    if (!width || !height) return;
    const front = space.position.z >= 0 ? 1 : -1, side = space.position.x >= 0 ? 1 : -1, out = 0.16 * Math.max(1, 520 / height, 520 / width);
    // Every place with half of the room that its words take: those of the names, of the numbers along the edges, and of the cost.
    const places = [...sides.flatMap((u) => sides.map((v) => [u, this.#ground(u, v) ?? 0, -v, 0, 0])), [0, BASE, front * (1.08 + out), 22, 10], [side * (1.12 + out), BASE, 0, 22, 10],
      ...[-1, 1].flatMap((end) => [[end, BASE, front * 1.08, 12, 9], [side * 1.1, BASE, end, 12, 9]]), [-side * 1.1, TALL, front * 1.1, 20, 28], [-side * 1.1, 0, front * 1.1, 20, 9]];
    for (let k = 0; k < 6; k++) {
      space.updateMatrixWorld(true);
      const box = [Infinity, -Infinity, Infinity, -Infinity];
      for (const [x, y, z, wide, tall] of places) {
        const at = new THREE.Vector3(x, y, z).project(space), left = ((at.x + 1) / 2) * width, top = ((1 - at.y) / 2) * height;
        [left - wide, left + wide, top - tall, top + tall].forEach((v, i) => { box[i] = Math[i % 2 ? "max" : "min"](box[i], v); });
      }
      const away = space.position.clone().sub(target), much = Math.max((box[1] - box[0]) / (width - 2 * AROUND), (box[3] - box[2]) / (height - 2 * AROUND));
      const unit = (2 * away.length() * Math.tan((space.fov * Math.PI) / 360)) / height, [right, up] = [0, 1].map((axis) => new THREE.Vector3().setFromMatrixColumn(space.matrixWorld, axis));
      target.add(right.multiplyScalar(((box[0] + box[1] - width) / 2) * unit)).add(up.multiplyScalar(((height - box[2] - box[3]) / 2) * unit));
      space.position.copy(target).add(away.multiplyScalar(Math.min(Math.max(much, 0.5), 2)));
    }
  }

  /** Whether the surface stands higher than the line of sight to a place, by more than `room`. */
  #between(eye, [x, y, z], room) {
    const far = Math.hypot(eye.x - x, eye.y - y, eye.z - z);
    for (let gone = 0.02; gone < far; gone += 0.02) {
      const part = gone / far, ground = this.#ground(x + part * (eye.x - x), -(z + part * (eye.z - z)));
      if (ground === null) return false;
      if (ground > y + part * (eye.y - y) + Math.max(room, -gone / 4)) return true;
    }
    return false;
  }

  #aim({ arrow, ball, way }) {
    // From near it gets shorter and thinner, so that on the screen it stays about the same.
    const reach = ARROW * this.thin.value ** 0.8;
    const u = ball.position.x, v = -ball.position.z, height = way && this.#ground(u + way[0] * reach, v + way[1] * reach);
    arrow.visible = ball.visible && height !== null;
    if (!arrow.visible) return;
    arrow.position.copy(ball.position);
    const along = new THREE.Vector3(u + way[0] * reach, height + this.#under(), -(v + way[1] * reach)).sub(ball.position), length = along.length();
    arrow.scale.set(this.thin.value, length, this.thin.value);
    arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along.divideScalar(length));
  }

  #color(name) {
    // The browser resolves a variable only for a real property, so ask an element.
    const probe = element("i", { style: `color:var(${name})` });
    this.labels.append(probe);
    const color = new THREE.Color(getComputedStyle(probe).color);
    probe.remove();
    return color;
  }

  #resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.updatePixelRatio();
    this.renderer.setSize(width, height, false);
    this.covers = coversOf(this.canvas);
    this.cameras.resize(width, height, parseFloat(getComputedStyle(this.canvas).getPropertyValue("--raised")) || 0, roomOf(this.covers, width, height));
    this.draw();
  }

  /** Where a point of the screen meets the surface, in the space of the picture. */
  #hit(event) {
    if (!this.ground) return null;
    const box = this.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.camera);
    return ray.intersectObject(this.ground)[0]?.point ?? null;
  }

  #pointAt(event) {
    const hit = this.#hit(event);
    if (!hit) return null;
    const value = (axis, part) => axis[0] + ((part + 1) / 2) * (axis.at(-1) - axis[0]);
    return [value(this.grid.w0, hit.x), value(this.grid.w1, -hit.z)];
  }

  /** Ask for one new picture. Many calls before the next frame draw only once. */
  draw() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = undefined;
      // After a rest, the first frame counts as one of 60 in a second.
      const ms = this.last ? Math.min(now - this.last, 60) : 16;
      this.#pace(now);
      this.last = this.#paint(ms) ? now : 0;
      if (this.last) this.draw();
    });
  }

  /** Apply a screen's chosen limit while keeping the current adaptive quality level. */
  updatePixelRatio() {
    const cap = this.pixelRatioLimit?.() ?? 2;
    if (cap === this.pixelRatioCap) return;
    this.pixelRatioCap = cap;
    this.#setPixelRatio(this.rough ?? 0);
  }

  #setPixelRatio(rough) {
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, this.pixelRatioCap) * ROUGH[rough]);
  }

  /** A computer that cannot keep up draws fewer points while something moves. At rest the picture gets sharp again. */
  #pace(now) {
    const passed = now - (this.before ?? -1e9), set = (rough) => { this.rough = rough; this.slow = 0; this.#setPixelRatio(rough); };
    this.before = now;
    if (passed < 200) this.slow = passed > SLOW ? (this.slow ?? 0) + 1 : Math.max((this.slow ?? 0) - 1, 0);
    if (this.slow > 10 && (this.rough ?? 0) < ROUGH.length - 1) set((this.rough ?? 0) + 1);
    clearTimeout(this.sharpen);
    if (this.rough) this.sharpen = setTimeout(() => { set(0); this.draw(); }, 250);
  }

  /** Draw at once, `ms` after the last picture. This keeps several scenes in the same frame. */
  drawNow(ms) {
    cancelAnimationFrame(this.waiting);
    this.waiting = undefined;
    if (this.#paint(ms)) this.draw();
  }

  /** One picture. Returns whether the next one will differ by itself. */
  #paint(ms) {
    const morphing = this.#morph(ms), moving = this.cameras.move(ms), rolling = this.#roll(ms), swinging = (this.walkers ?? []).map(({ ground }) => ground?.move(ms)).some(Boolean);
    this.#face();
    this.renderer.render(this.scene, this.camera);
    this.#dispose();
    this.#drawLabels();
    const writing = this.#writeNote(ms);
    if (this.near) this.#hover();
    this.ondrawn?.(ms);
    return morphing || moving || rolling || swinging || writing;
  }

  /** Where a place is on the screen, or null behind the viewer. */
  #onScreen(place) {
    const at = place.clone().project(this.camera), { clientWidth: width, clientHeight: height } = this.canvas;
    return at.z > 1 ? null : [((at.x + 1) / 2) * width, ((1 - at.y) / 2) * height];
  }

  #standing({ places, costs }, k) { return new THREE.Vector3(places[k][0], this.#lying(places[k], costs[k]), -places[k][1]); }

  /** Where a step is on the screen, or null as long as it is not to be seen. */
  #stepOnScreen(walker, k) {
    const [u, v] = walker.places[k];
    if (k > this.time || !(Math.abs(u) <= 1 && Math.abs(v) <= 1)) return null;
    const place = this.#standing(walker, k);
    // On a solid surface, what lies behind a hill is hidden.
    return this.view === "3d" && !this.clear && this.#behind(place) ? null : this.#onScreen(place);
  }

  /** The step whose dot is nearest to the pointer: { i, k, at, far }, or null if none is within so many pixels. */
  #stepAt({ clientX, clientY, pointerType }, within = pointerType === "touch" ? 26 : 15) {
    if (!this.note || this.swarm || !this.grid) return null;
    const box = this.canvas.getBoundingClientRect(), x = clientX - box.left, y = clientY - box.top;
    let best = null, near = within;
    (this.walkers ?? []).forEach((walker, i) => walker.places.forEach((_, k) => {
      const at = k <= this.time && this.#onScreen(this.#standing(walker, k)), far = at ? Math.hypot(at[0] - x, at[1] - y) : Infinity;
      if (far < near && this.#stepOnScreen(walker, k)) [best, near] = [{ i, k, at, far }, far];
    }));
    return best;
  }

  /** The numbers of the step that was clicked, beside its dot. */
  #writeNote(ms) {
    const { note, walkers = [], canvas } = this, { clientWidth: width, clientHeight: height } = canvas;
    if (!note?.shown || !width || !this.grid) return false;
    const walker = this.swarm ? null : walkers[note.shown.i], shown = this.swarm ? [] : walkers;
    const balls = shown.flatMap(({ ball }) => { const at = ball.visible && this.#onScreen(ball.position); return at ? [{ left: at[0] - 11, right: at[0] + 11, top: at[1] - 11, bottom: at[1] + 11 }] : []; });
    return note.place(walker ? this.#stepOnScreen(walker, note.shown.k) : null, {
      width, height, ms, covers: [...(this.covers ?? []), ...(this.said ?? []), ...balls],
      trace: (line) => {
        const { camera } = this, m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
        const chain = (list, count = list.length / 3) => {
          for (let k = 0, x, y, before = false; k < count; k++) {
            const a = list[3 * k], b = list[3 * k + 1], c = list[3 * k + 2], w = m[3] * a + m[7] * b + m[11] * c + m[15], seen = w > 0;
            const toX = (((m[0] * a + m[4] * b + m[8] * c + m[12]) / w + 1) / 2) * width, toY = ((1 - (m[1] * a + m[5] * b + m[9] * c + m[13]) / w) / 2) * height;
            if (seen) line(before ? x : toX, before ? y : toY, toX, toY);
            [x, y, before] = [toX, toY, seen];
          }
        };
        for (const { ball, arrow, middles, lines } of shown) {
          chain(middles, lines[0].count);
          if (arrow.visible) chain(flatOf([ball.position, new THREE.Vector3(0, arrow.scale.y, 0).applyQuaternion(arrow.quaternion).add(ball.position)]));
        }
        for (const round of this.rounds ?? []) chain(round);
      },
    });
  }

  /** The step next to the mouse: its numbers appear over it, unless a click has opened them. Right on it, its dot can be clicked. */
  // At close range, prefer the visible active ball closest to the centre.
  #zoomStep(width, height, zoom) {
    if (zoom <= 1.5 || !this.grid || this.swarm || this.note.shown || this.morphing) return null;
    let best = null, distance = Infinity;
    for (const [i, walker] of (this.walkers ?? []).entries()) {
      if (!walker.ball.visible || !walker.places.length) continue;
      const k = Math.min(Math.floor(this.time), walker.steps, walker.places.length - 1);
      if (k < 0 || !this.runs[i]) continue;
      const at = this.#stepOnScreen(walker, k);
      if (!at || at[0] < 0 || at[0] > width || at[1] < 0 || at[1] > height) continue;
      const d = Math.hypot(at[0] - width / 2, at[1] - height / 2);
      if (d < distance) {
        distance = d;
        best = { i, k, at, far: 0, strength: Math.min(1, (zoom - 1.5) / 0.8) };
      }
    }
    return best;
  }

  #hover() {
    const { note, near, canvas, pointer } = this;
    const { clientWidth: width, clientHeight: height } = canvas;
    const zoom = this.view === "2d" ? this.camera.zoom : FAR / this.camera.position.distanceTo(this.cameras.turning.target);
    const hit = pointer ? this.#stepAt(pointer, NEAR) : null;
    const next = hit ?? (pointer ? this.#zoomStep(width, height, zoom) : null);
    const step = hit?.far < 15 ? hit : null;
    canvas.classList.toggle("on-step", !!step);
    note.point(step?.at ?? null);
    const open = next && note.shown?.i === next.i && note.shown.k === next.k;
    near.show(next && !open ? { ...next, run: this.runs[next.i] } : null, {
      width, height, zoom, covers: [...(this.covers ?? []), ...(this.said ?? [])],
    });
  }

  /** Whether the surface stands between a place on it and the viewer. */
  #behind({ x, y, z }) {
    const { position: eye } = this.camera, far = Math.hypot(eye.x - x, eye.y - y, eye.z - z) || 1;
    for (let gone = 0.06; gone < Math.min(1.6, far); gone += 0.09) {
      const part = gone / far, ground = this.#ground(x + part * (eye.x - x), -(z + part * (eye.z - z)));
      if (ground === null) return false;
      if (ground > y + part * (eye.y - y) + 0.012) return true;
    }
    return false;
  }

  /** Where the viewer stands: the edges in front carry the numbers, the walls behind the rules. */
  #face() {
    const flat = this.view === "2d", { x, y, z } = this.camera.position;
    this.front = flat || z >= 0 ? 1 : -1;
    this.side = flat ? -1 : x >= 0 ? 1 : -1;
    for (const wall of this.walls ?? []) {
      if (wall.axis) wall.lines.visible = !flat && wall.axis[0] === -this.side && wall.axis[1] === this.front;
      else wall.lines.visible = wall.x === -this.side || wall.z === -this.front;
    }
    const near = flat ? 1 / this.camera.zoom : this.camera.position.distanceTo(this.cameras.turning.target) / FAR, fine = Math.min(Math.max(near, 0.06), 1);
    if (fine !== this.thin.value) {
      this.thin.value = fine;
      for (const walker of this.walkers ?? []) {
        this.#aim(walker);
        walker.pin.scale.x = walker.pin.scale.z = fine;
      }
    }
    if (Math.abs(Math.log(fine / this.fine)) > 0.25) {
      this.fine = fine;
      for (const { part } of this.walkers ?? []) part();
    }
    this.swarm?.setView(flat, 1);
    // Close up or far away, the ball is as large on the screen as before. A small picture gets a larger one.
    const larger = this.bold > 1 ? 1 : Math.min(Math.max(640 / (this.canvas.clientWidth || 640), 1), 1.4);
    for (const { ball } of this.walkers ?? []) ball.scale.setScalar(this.bold * larger * (flat ? 1 / this.camera.zoom : Math.min(this.camera.position.distanceTo(ball.position) / FAR, 1.5)));
  }

  #drawLabels() {
    if (!this.grid) return;
    const { clientWidth: width, clientHeight: height } = this.canvas, texts = [];
    const add = (text, x, y, z, kind = "", up = 0) => {
      const at = new THREE.Vector3(x, y, z).project(this.camera);
      if (at.z > 1) return;
      const left = ((at.x + 1) / 2) * width, top = ((1 - at.y) / 2) * height - up, strong = clearOf(this.covers ?? [], left, top);
      const wide = 5 + 3.8 * String(text).length;
      texts.push({ box: { left: left - wide, right: left + wide, top: top - 9, bottom: top + 9 }, word: element("span", { class: kind, style: `transform:translate(${left}px,${top}px) translate(-50%,-50%);opacity:${strong}` }, text) });
    };
    // The numbers stand along the two edges nearest to the viewer.
    const flat = this.view === "2d";
    const { front, side } = this;
    // In a small picture the numbers take more of the room, so the names stand further out.
    const y = flat ? 0 : BASE, out = 0.16 * Math.max(1, 520 / height, 520 / width);
    for (const { value, part } of ticks(this.grid.w0)) add(short(value), part, y, front * 1.08);
    for (const { value, part } of ticks(this.grid.w1)) add(short(value), side * (flat ? 1.09 : 1.1), y, -part);
    add(printed(this.names[0]), 0, y, front * (flat ? 1.17 : 1.08 + out), "axis");
    add(printed(this.names[1]), side * (flat ? 1.2 : 1.12 + out), y, 0, "axis");
    if (!flat) {
      for (const { value, height } of this.costTicks) add(short(value), -side * 1.1, height, front * 1.1);
      add(this.names[2], -side * 1.1, TALL, front * 1.1, "axis", 18);
    }
    for (const w of this.minimum.places) {
      const [u, v] = this.#onMap(...w), ground = this.#ground(u, v);
      if (ground === null) continue;
      // Looking through the surface, the word lies on the floor below, out of the way of the balls.
      if (this.clear) add("minimum", u, BASE - 0.05, -v + 0.05 * front, "mark", -Math.max(0, (640 - width) / 16));
      else add("minimum", u, ground + (flat ? 0 : 0.13), -v - (flat ? 0.08 : 0), "mark");
    }
    // In a small picture the numbers at the corners meet. A name stays, and of two numbers the first.
    if (this.tidy) {
      const kept = texts.filter(({ word }) => word.className), free = ({ box }) => !kept.some((other) => box.left < other.box.right && box.right > other.box.left && box.top < other.box.bottom - 3 && box.bottom > other.box.top + 3);
      for (const one of texts) if (!one.word.className && free(one)) kept.push(one);
      texts.splice(0, texts.length, ...kept);
    }
    // The numbers of the steps keep away from these words.
    this.said = texts.map(({ box }) => box);
    this.labels.replaceChildren(...texts.map(({ word }) => word));
  }
}

/** Places as one list of numbers. One that does not exist is not a number, and so never on the screen. */
const flatOf = (places) => Float32Array.from(places.flatMap((place) => (place ? [place.x, place.y, place.z] : [NaN, NaN, NaN])));

/** A colour as three numbers up to 255. */
const bytes = (color) => { const { r, g, b } = color.getRGB({}, THREE.SRGBColorSpace); return [r, g, b].map((part) => 255 * part); };

/** The light over a surface: much of it from everywhere, so that no slope falls into the dark, and a little more from one side. */
export function lit(scene) {
  scene.add(new THREE.HemisphereLight(0xffffff, 0x5f5b70, 1.6));
  for (const [color, strength, place] of [[0xfff8ee, 1.9, [-2, 3.4, 1.6]], [0xe4ecff, 0.7, [2.6, 1.4, -2.2]]]) {
    const sun = new THREE.DirectionalLight(color, strength);
    sun.position.set(...place);
    scene.add(sun);
  }
}

const unit = ([a, b]) => { const size = Math.hypot(a, b); return size > 1e-6 ? [a / size, b / size] : null; };

/** Drawn before the surface, which then covers it. */
const behind = (thing, further = 0) => Object.assign(thing, { renderOrder: -1 - further });

/** A plain colour that is painted over the surface, but still hidden by what is solid in front of it. */
export const veil = (color, opacity) => new THREE.MeshBasicMaterial({ color, opacity, transparent: true, depthWrite: false });

/** Makes what many pieces of one shape are drawn with thinner, without building them anew. thin: { value }, round: balls, not lines */
function thinning(material, thin, round = false) {
  const before = material.onBeforeCompile;
  material.onBeforeCompile = (shader) => {
    before.call(material, shader);
    shader.uniforms.thin = thin;
    shader.vertexShader = `uniform float thin;\n${shader.vertexShader}`.replace("#include <begin_vertex>", `#include <begin_vertex>\ntransformed${round ? "" : ".xz"} *= thin;`);
  };
  material.customProgramCacheKey = () => `thin ${round} ${before}`;
  return material;
}

/** Only where something nearer hides it. */
const only = (material) => Object.assign(material, { depthFunc: THREE.GreaterDepth });

/** A path of many pieces where it is hidden: every other bit is left out. */
function dotted(material) {
  const before = material.onBeforeCompile;
  material.onBeforeCompile = (shader) => {
    before.call(material, shader);
    shader.vertexShader = `varying float bit;\n${shader.vertexShader}`.replace("#include <begin_vertex>", "#include <begin_vertex>\nbit = float(gl_InstanceID);");
    shader.fragmentShader = `varying float bit;\n${shader.fragmentShader}`.replace("#include <color_fragment>", "#include <color_fragment>\nif (mod(floor(bit + 0.5), 4.0) > 1.5) discard;");
  };
  return only(material);
}

/** A path of many pieces, faint where it is old. `age` holds how many pieces are shown, `oldest` how much of the first one is left. */
export function fading(color, age, opacity = 1, oldest = OLDEST) {
  const material = veil(color, opacity);
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { pieces: age, oldest: { value: oldest } });
    shader.vertexShader = `uniform float pieces;\nvarying float young;\n${shader.vertexShader}`.replace("#include <begin_vertex>", "#include <begin_vertex>\nyoung = float(gl_InstanceID + 1) / pieces;");
    shader.fragmentShader = `uniform float oldest;\nvarying float young;\n${shader.fragmentShader}`.replace("#include <color_fragment>", `#include <color_fragment>\ndiffuseColor.a *= mix(oldest, 1.0, young);`);
  };
  return material;
}

let light;
/** A round light that fades out to its edge. */
export function soft() {
  if (light) return light;
  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 }), pen = canvas.getContext("2d");
  const fade = pen.createRadialGradient(64, 64, 8, 64, 64, 64);
  for (const [at, much] of [[0, 1], [0.35, 0.5], [0.7, 0.12], [1, 0]]) fade.addColorStop(at, `rgb(255 255 255 / ${much})`);
  pen.fillStyle = fade;
  pen.fillRect(0, 0, 128, 128);
  light = new THREE.CanvasTexture(canvas);
  return light;
}

/** Three to six round numbers inside a range, and where they are between -1 and 1. */
function ticks(axis) {
  const low = axis[0], high = axis.at(-1), rough = (high - low) / 6;
  const unit = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((n) => n * unit).find((n) => n >= rough);
  const found = [];
  for (let i = Math.ceil(low / step); i * step <= high; i++) {
    found.push({ value: Number((i * step).toPrecision(12)), part: (2 * (i * step - low)) / (high - low) - 1 });
  }
  return found;
}
