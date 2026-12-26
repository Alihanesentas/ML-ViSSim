// Draws the cost surface and the paths over it. World units: w0 runs from -1 to 1 along x,
// w1 from 1 to -1 along z, and the height from 0 to TALL.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { element, short } from "./format.js";

const TALL = 0.95;
const BASE = -0.06;
const LEVELS = 16;
const PIECES = 6000;
const ARROW = 0.2;

export class Scene {
  constructor(canvas, labels, { onpick }) {
    this.canvas = canvas;
    this.labels = labels;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9499, 1.9));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-2, 3, 1.2);
    this.scene.add(sun);
    this.world = new THREE.Group();
    this.scene.add(this.world);

    this.camera3d = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
    this.camera3d.position.set(2.15, 3.95, 3.4);
    this.camera2d = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 50);
    this.camera2d.position.set(0, 5, 0);
    this.camera2d.up.set(0, 0, -1);
    this.controls3d = this.#controls(this.camera3d, { minDistance: 1.2, maxDistance: 9, maxPolarAngle: 1.5 });
    this.controls3d.target.set(0, 0.3, 0);
    this.controls2d = this.#controls(this.camera2d, { enableRotate: false, minZoom: 0.7, maxZoom: 40, screenSpacePanning: true });
    this.controls2d.mouseButtons.LEFT = THREE.MOUSE.PAN;
    this.controls2d.touches.ONE = THREE.TOUCH.PAN;
    this.view = "3d";
    this.log = false;
    this.runs = [];
    this.time = 0;

    canvas.addEventListener("dblclick", (event) => {
      const at = this.#pointAt(event);
      if (at) onpick(at);
    });
    new ResizeObserver(() => this.#resize()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.rebuild());
    this.setView("3d");
  }

  #controls(camera, settings) {
    const controls = Object.assign(new OrbitControls(camera, this.canvas), settings);
    controls.addEventListener("change", () => this.draw());
    return controls;
  }

  setView(view) {
    this.view = view;
    this.camera = view === "3d" ? this.camera3d : this.camera2d;
    this.controls3d.enabled = view === "3d";
    this.controls2d.enabled = view === "2d";
    if (view === "2d") {
      this.controls2d.target.set(0, 0, 0);
      this.controls2d.update();
    }
    this.#resize();
  }

  /**
   * grid: { w0, w1, cost } of the backend, minimum: { places: [w, ...], cost },
   * ring: the region around every minimum that the data cannot tell apart from it, or null
   */
  setSurface(grid, minimum, ring, log) {
    this.ring = ring;
    this.grid = grid;
    this.minimum = minimum;
    this.log = log;
    this.floor = Math.min(minimum.cost, ...grid.cost.map((row) => Math.min(...row)));
    this.top = Math.max(...grid.cost.map((row) => Math.max(...row)));
    this.rebuild();
  }

  setHeight(log) {
    this.log = log;
    this.rebuild();
  }

  /** runs: [{ color, w0, w1, cost, slope0, slope1 }] with one value per step */
  setRuns(runs) {
    this.runs = runs;
    this.#buildRuns();
    this.setTime(this.time);
  }

  height(cost) {
    const range = this.top - this.floor || 1;
    const part = Math.max(cost - this.floor, 0) / range;
    return TALL * (this.log ? Math.log1p(part * 999) / Math.log(1000) : part);
  }

  /** What the shown height means: the cost at a part of the full height. */
  costAt(part) {
    return this.floor + (this.top - this.floor) * (this.log ? (1000 ** part - 1) / 999 : part);
  }

  rebuild() {
    if (!this.grid) return;
    this.surface?.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    this.surface?.removeFromParent();
    this.surface = new THREE.Group();
    this.world.add(this.surface);
    const { cost } = this.grid, n = cost.length;
    this.heights = cost.map((row) => row.map((c) => this.height(c)));
    const place = (i) => (2 * i) / (n - 1) - 1;

    const position = [], color = [], index = [];
    const low = this.#color("--low"), high = this.#color("--high"), mix = new THREE.Color();
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        position.push(place(j), this.heights[i][j], -place(i));
        mix.lerpColors(low, high, Math.min(this.heights[i][j] / TALL, 1));
        color.push(mix.r, mix.g, mix.b);
        if (i && j) {
          const a = (i - 1) * n + j - 1, b = a + 1, c = a + n, d = c + 1;
          index.push(a, b, c, b, d, c);
        }
      }
    }
    const top = new THREE.BufferGeometry();
    top.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    top.setAttribute("color", new THREE.Float32BufferAttribute(color, 3));
    top.setIndex(index);
    top.computeVertexNormals();
    const paint = { roughness: 0.95, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 };
    this.ground = new THREE.Mesh(top, new THREE.MeshStandardMaterial({ ...paint, vertexColors: true }));
    this.surface.add(this.ground);

    // Walls down to a base, so that the surface reads as one solid block.
    const wall = [], corner = [];
    const edge = [];
    for (let k = 0; k < n; k++) edge.push([k, 0, 0], [n - 1, k, 1], [k, n - 1, 2], [0, k, 3]);
    for (const side of [0, 1, 2, 3]) {
      const points = edge.filter((e) => e[2] === side);
      points.forEach(([j, i], k) => {
        wall.push(place(j), this.heights[i][j], -place(i), place(j), BASE, -place(i));
        if (k) {
          const a = wall.length / 3 - 4;
          corner.push(a, a + 1, a + 2, a + 2, a + 1, a + 3);
        }
      });
    }
    const walls = new THREE.BufferGeometry();
    walls.setAttribute("position", new THREE.Float32BufferAttribute(wall, 3));
    walls.setIndex(corner);
    walls.computeVertexNormals();
    this.surface.add(new THREE.Mesh(walls, new THREE.MeshStandardMaterial({ ...paint, color: this.#color("--wall") })));

    const contours = new THREE.BufferGeometry();
    contours.setAttribute("position", new THREE.Float32BufferAttribute(this.#contours(place), 3));
    this.surface.add(new THREE.LineSegments(contours, new THREE.LineBasicMaterial({ color: this.#color("--contour"), transparent: true, opacity: 0.45 })));

    for (const w of this.ring ? this.minimum.places : []) {
      const points = this.ring.map(([a, b]) => {
        const [u, v] = this.#onMap(w[0] + a, w[1] + b), height = this.#ground(u, v);
        return height === null ? null : new THREE.Vector3(u, height + 0.006, -v);
      });
      if (points.includes(null)) continue;
      const curve = new THREE.CatmullRomCurve3(points, true);
      this.surface.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 144, 0.0045, 6, true), new THREE.MeshBasicMaterial({ color: this.#color("--ink") })));
    }

    this.#buildRuns();
    this.setTime(this.time);
  }

  /** Lines of equal height, cut out of the triangles of the surface. */
  #contours(place) {
    const h = this.heights, n = h.length, out = [];
    for (let level = 1; level < LEVELS; level++) {
      const at = (level / LEVELS) * TALL;
      const cut = (p, q) => {
        const t = (at - p[2]) / (q[2] - p[2]);
        out.push(p[0] + t * (q[0] - p[0]), at + 0.001, -(p[1] + t * (q[1] - p[1])));
      };
      for (let i = 1; i < n; i++) {
        for (let j = 1; j < n; j++) {
          const [a, b, c, d] = [[j - 1, i - 1], [j, i - 1], [j - 1, i], [j, i]].map(([x, y]) => [place(x), place(y), h[y][x]]);
          for (const triangle of [[a, b, c], [b, d, c]]) {
            const above = triangle.filter((p) => p[2] >= at), below = triangle.filter((p) => p[2] < at);
            if (!above.length || !below.length) continue;
            const [alone, pair] = above.length === 1 ? [above[0], below] : [below[0], above];
            cut(alone, pair[0]);
            cut(alone, pair[1]);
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

  /** The height of the drawn surface at a place on the map, or null outside. */
  #ground(u, v) {
    if (!(Math.abs(u) <= 1 && Math.abs(v) <= 1)) return null;
    const n = this.heights.length, x = ((u + 1) / 2) * (n - 1), y = ((v + 1) / 2) * (n - 1);
    const j = Math.min(Math.floor(x), n - 2), i = Math.min(Math.floor(y), n - 2), s = x - j, t = y - i;
    const h = this.heights;
    return (1 - t) * ((1 - s) * h[i][j] + s * h[i][j + 1]) + t * ((1 - s) * h[i + 1][j] + s * h[i + 1][j + 1]);
  }

  #buildRuns() {
    this.paths?.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
    this.paths?.removeFromParent();
    this.paths = new THREE.Group();
    this.world.add(this.paths);
    if (!this.grid) return;
    const up = new THREE.Vector3(0, 1, 0), nowhere = new THREE.Matrix4().makeScale(0, 0, 0);
    const ink = new THREE.MeshBasicMaterial({ color: this.#color("--ink") });
    const spans = [this.grid.w0, this.grid.w1].map((axis) => axis.at(-1) - axis[0]);
    this.walkers = this.runs.map((run, order) => {
      const places = run.w0.map((w, k) => this.#onMap(w, run.w1[k]));
      const inside = ([u, v]) => Math.abs(u) <= 1 && Math.abs(v) <= 1;
      // The line follows the ground, so long steps are cut into short pieces.
      const lengths = places.slice(1).map((p, k) => (inside(p) || inside(places[k]) ? Math.min(Math.hypot(p[0] - places[k][0], p[1] - places[k][1]), 4) : 0));
      const piece = Math.max(0.02, (2 * lengths.reduce((a, b) => a + b, 0)) / PIECES);
      const material = new THREE.MeshStandardMaterial({ color: this.#color(run.color), roughness: 0.6 });
      const matrices = [], until = [0];
      const lift = 0.008 + order * 0.003;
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
          matrices.push(new THREE.Matrix4().compose(from.add(to).multiplyScalar(0.5), new THREE.Quaternion().setFromUnitVectors(up, along.normalize()), new THREE.Vector3(1, size * 1.08, 1)));
        }
        until.push(matrices.length);
      });
      const line = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.006, 0.006, 1, 6, 1), material, Math.max(matrices.length, 1));
      matrices.forEach((m, k) => line.setMatrixAt(k, m));
      const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.013, 10, 8), material, places.length);
      places.forEach((p, k) => dots.setMatrixAt(k, inside(p) ? new THREE.Matrix4().makeTranslation(p[0], this.height(run.cost[k]) + lift, -p[1]) : nowhere));
      const ball = new THREE.Mesh(new THREE.SphereGeometry(0.036, 24, 16), material);
      for (const mesh of [line, dots]) mesh.frustumCulled = false;
      // Points down the steepest way. It is laid out along y and turned into place for every step.
      const arrow = new THREE.Group(), shaft = new THREE.CylinderGeometry(0.009, 0.009, 0.7, 8), tip = new THREE.ConeGeometry(0.026, 0.3, 14);
      arrow.add(new THREE.Mesh(shaft.translate(0, 0.35, 0), ink), new THREE.Mesh(tip.translate(0, 0.85, 0), ink));
      const ways = run.slope0.map((slope, k) => {
        const [u, v] = [-slope / spans[0], -run.slope1[k] / spans[1]], size = Math.hypot(u, v);
        return size > 0 && Number.isFinite(size) ? [u / size, v / size] : null;
      });
      this.paths.add(line, dots, ball, arrow);
      return { arrow, ways, places, until, line, dots, ball, steps: places.length - 1 };
    });
  }

  /** Show every run up to this step. Between two steps the ball is on its way. */
  setTime(time) {
    this.time = time;
    for (const walker of this.walkers ?? []) {
      const now = Math.min(time, walker.steps), step = Math.floor(now), part = now - step;
      const next = walker.until[Math.min(step + 1, walker.steps)] ?? 0;
      walker.line.count = Math.round(walker.until[step] + part * (next - walker.until[step]));
      walker.dots.count = step + 1;
      const from = walker.places[step], to = walker.places[Math.min(step + 1, walker.steps)];
      const u = from[0] + part * (to[0] - from[0]), v = from[1] + part * (to[1] - from[1]);
      const height = this.#ground(u, v);
      walker.ball.visible = height !== null;
      if (height !== null) walker.ball.position.set(u, height + 0.032, -v);
      this.#aim(walker, now === walker.steps ? null : walker.ways[step], u, v);
    }
    this.draw();
  }

  #aim({ arrow, ball }, way, u, v) {
    const height = way && this.#ground(u + way[0] * ARROW, v + way[1] * ARROW);
    arrow.visible = ball.visible && height !== null;
    if (!arrow.visible) return;
    arrow.position.copy(ball.position);
    const along = new THREE.Vector3(u + way[0] * ARROW, height + 0.032, -(v + way[1] * ARROW)).sub(ball.position), length = along.length();
    arrow.scale.set(1, length, 1);
    arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along.divideScalar(length));
  }

  #color(name) {
    // The browser resolves light-dark() only for a real property, so ask an element.
    const probe = element("i", { style: `color:var(${name})` });
    this.labels.append(probe);
    const color = new THREE.Color(getComputedStyle(probe).color);
    probe.remove();
    return color;
  }

  #resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera3d.aspect = width / height;
    // A narrow window sees less to the sides, so the camera opens up.
    this.camera3d.fov = Math.min(32 * Math.max(1, 1.3 / this.camera3d.aspect), 70);
    this.camera3d.updateProjectionMatrix();
    const room = Math.min(width / 2.35, (height - 130) / 2.2);
    Object.assign(this.camera2d, { left: -width / 2 / room, right: width / 2 / room, top: height / 2 / room, bottom: -height / 2 / room });
    this.camera2d.updateProjectionMatrix();
    this.draw();
  }

  #pointAt(event) {
    if (!this.ground) return null;
    const box = this.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.camera);
    const hit = ray.intersectObject(this.ground)[0]?.point;
    if (!hit) return null;
    const value = (axis, part) => axis[0] + ((part + 1) / 2) * (axis.at(-1) - axis[0]);
    return [value(this.grid.w0, hit.x), value(this.grid.w1, -hit.z)];
  }

  /** Ask for one new picture. Many calls before the next frame draw only once. */
  draw() {
    this.waiting ??= requestAnimationFrame(() => {
      this.waiting = undefined;
      this.renderer.render(this.scene, this.camera);
      this.#drawLabels();
    });
  }

  #drawLabels() {
    if (!this.grid) return;
    const { clientWidth: width, clientHeight: height } = this.canvas, texts = [];
    const add = (text, x, y, z, kind = "") => {
      const at = new THREE.Vector3(x, y, z).project(this.camera);
      if (at.z > 1) return;
      texts.push(element("span", { class: kind, style: `transform:translate(${((at.x + 1) / 2) * width}px,${((1 - at.y) / 2) * height}px) translate(-50%,-50%)` }, text));
    };
    // The numbers stand along the two edges nearest to the viewer.
    const flat = this.view === "2d";
    const front = flat || this.camera.position.z >= 0 ? 1 : -1, side = flat ? -1 : this.camera.position.x >= 0 ? 1 : -1;
    const y = flat ? 0 : BASE;
    for (const { value, part } of ticks(this.grid.w0)) add(short(value), part, y, front * 1.08);
    for (const { value, part } of ticks(this.grid.w1)) add(short(value), side * (flat ? 1.09 : 1.1), y, -part);
    add("w0", 0, y, front * (flat ? 1.17 : 1.24), "axis");
    add("w1", side * (flat ? 1.2 : 1.28), y, 0, "axis");
    for (const w of this.minimum.places) {
      const [u, v] = this.#onMap(...w), ground = this.#ground(u, v);
      if (ground !== null) add("lowest", u, ground + (flat ? 0 : 0.13), -v - (flat ? 0.08 : 0), "mark");
    }
    this.labels.replaceChildren(...texts);
  }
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
