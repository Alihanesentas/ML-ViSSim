// Draws points on their way between noise and shape, flat or with the noise step as the third axis.
// Every point only ever stands at a calculated place. Paths join calculated places by straight lines.
//
// World units are those of the points. The noise steps lie along x, from the noise (left) to the
// shape (right). Seen from the right end, the points look just as they do on the flat picture, so
// the flat picture is the same space with its x axis folded up.
import * as THREE from "three";
import { calm } from "./camera.js";
import { element } from "./format.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const LONG = 9, EDGE = 2.3;
const TALL = 2.25; // half the height of the flat picture. A few points of the noise lie further out.
const DARK = matchMedia("(prefers-color-scheme: dark)");
const FLIGHT = 900; // milliseconds
const VIEW = new THREE.Vector3(9.4, 2.9, 9.4).normalize();
const MIDDLE = 1; // the camera looks at this place of the axis, because the near end looks larger

const POINT_VERTEX = `
attribute vec3 color; uniform float size; uniform float room; varying vec3 vColor;
void main() {
  vColor = color;
  vec4 at = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * at;
  gl_PointSize = max(size * room / -at.z, 3.0);
}`;
const POINT_FRAGMENT = `
uniform float strength; uniform float glow; uniform float ring; varying vec3 vColor;
void main() {
  // A flat disc, a thin white ring around it and a faint light around both.
  float r = length(gl_PointCoord - 0.5) * 2.0;
  float core = 1.0 - smoothstep(0.30, 0.38, r);
  float body = 1.0 - smoothstep(0.42, 0.52, r);
  float halo = glow * pow(max(1.0 - r, 0.0), 1.5);
  vec3 paint = mix(mix(vColor, vec3(1.0), ring), vColor, core);
  gl_FragColor = vec4(mix(vColor, paint, body), strength * max(body * max(core, ring), halo));
}`;
// "now" is a whole step: what lies after it is not drawn, what lies long before it fades.
const PATH_VERTEX = `
attribute vec3 color; attribute float step; uniform float now; varying vec3 vColor; varying float vAge;
void main() {
  vColor = color;
  vAge = now - step;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const PATH_FRAGMENT = `
uniform float fresh; uniform float old; uniform float tail; uniform float whole; varying vec3 vColor; varying float vAge;
void main() {
  if (vAge < 0.0) discard;
  gl_FragColor = vec4(vColor, max(fresh * exp(-vAge / tail), old * mix(1.0, 0.5, vAge / max(whole, 1.0))));
}`;

/** A colour of the page as red, green and blue from 0 to 1. */
function colour(name) {
  // light-dark() only becomes a colour when an element uses it.
  const probe = element("i", { style: `color:var(${name})` }), pen = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
  document.body.append(probe);
  pen.fillStyle = getComputedStyle(probe).color;
  probe.remove();
  pen.fillRect(0, 0, 1, 1);
  return [...pen.getImageData(0, 0, 1, 1).data.slice(0, 3)].map((c) => c / 255);
}

let stops, theme;
/** The three colours of the scale, which light and dark have of their own. */
function scale() {
  if (theme !== DARK.matches) stops = ["--from", "--middle", "--to"].map(colour);
  theme = DARK.matches;
  return stops;
}

/** The colours of all points by their order from left to right, as red, green and blue from 0 to 1. */
export function colours(places, count) {
  const stops = scale();
  const order = Array.from({ length: count }, (_, i) => i).sort((i, j) => places[2 * i] - places[2 * j]);
  const list = new Float32Array(3 * count);
  order.forEach((point, rank) => {
    const part = (2 * rank) / Math.max(count - 1, 1), low = Math.min(Math.floor(part), 1);
    for (let c = 0; c < 3; c++) list[3 * point + c] = stops[low][c] + (stops[low + 1][c] - stops[low][c]) * (part - low);
  });
  return list;
}

export class Cloud {
  constructor(canvas, labels, { ondrawn = () => {} } = {}) {
    Object.assign(this, { canvas, ondrawn, frame: 0, fold: 0, goal: 0, walk: null, field: null });
    this.shown = { paths: true, arrows: false, real: false };
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);
    this.controls = Object.assign(new OrbitControls(this.camera, canvas), { enablePan: false, minDistance: 3, maxDistance: 60, enableDamping: !calm(), dampingFactor: 0.09, enabled: false });
    this.controls.target.set(MIDDLE, 0, 0);
    this.controls.addEventListener("change", () => this.draw());
    this.home = VIEW.clone();

    const uniforms = (more) => Object.fromEntries(Object.entries(more).map(([name, value]) => [name, { value }]));
    const material = (vertexShader, fragmentShader, more) => new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms: uniforms(more), transparent: true, depthTest: false, depthWrite: false });
    const add = (thing) => { thing.frustumCulled = false; this.world.add(thing); return thing; };
    this.real = add(new THREE.Points(new THREE.BufferGeometry(), material(POINT_VERTEX, POINT_FRAGMENT, { size: 0.05, room: 1, strength: 0.55, glow: 0, ring: 0 })));
    this.lines = add(new THREE.LineSegments(new THREE.BufferGeometry(), material(PATH_VERTEX, PATH_FRAGMENT, { now: 0, fresh: 0.5, old: 0, tail: 4, whole: 1 })));
    this.arrows = add(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ transparent: true, depthTest: false })));
    this.points = add(new THREE.Points(new THREE.BufferGeometry(), material(POINT_VERTEX, POINT_FRAGMENT, { size: 0.1, room: 1, strength: 1, glow: 0.2, ring: 0.9 })));
    const square = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute([0, -EDGE, -EDGE, 0, EDGE, -EDGE, 0, EDGE, EDGE, 0, -EDGE, EDGE], 3));
    this.frames = [-LONG / 2, LONG / 2, 0].map((x) => {
      const frame = add(new THREE.LineLoop(square, new THREE.LineBasicMaterial({ transparent: true, depthTest: false })));
      frame.position.x = x;
      return frame;
    });
    this.names = ["noise", "shape"].map((name) => element("span", { class: "axis" }, name));
    labels.append(...this.names);

    new ResizeObserver(() => this.#resize()).observe(canvas);
    DARK.addEventListener("change", () => this.#repaint());
    this.#repaint();
    this.#resize();
  }

  // ---- What is shown

  /** walk: { path: places of all points, step after step, count, levels, most: the highest noise step } */
  setWalk(walk) {
    const { path, count, levels } = walk, steps = levels.length;
    this.walk = walk;
    this.field = null;
    const position = new Float32Array(3 * count * steps), step = new Float32Array(count * steps);
    for (let k = 0, i = 0; k < steps; k++) {
      const x = this.#across(levels[k]);
      for (let n = 0; n < count; n++, i++) {
        position.set([x, path[2 * i + 1], -path[2 * i]], 3 * i);
        step[i] = k;
      }
    }
    const index = new Uint32Array(2 * count * (steps - 1));
    for (let i = 0; i < count * (steps - 1); i++) index.set([i, i + count], 2 * i);
    const { geometry } = this.lines;
    geometry.dispose();
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("step", new THREE.BufferAttribute(step, 1));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    this.points.geometry.dispose();
    this.points.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * count), 3));
    // Wild paths are many times as long as smooth ones. Together they give the same light.
    let way = 0;
    for (let i = 0; i < 2 * count * (steps - 1); i += 2) way += Math.hypot(path[i + 2 * count] - path[i], path[i + 2 * count + 1] - path[i + 1]);
    this.light = Math.min(LONG / (way / count), 1);
    this.#colour();
  }

  /** The real points, which stand at the end of the shape. */
  setReal(places) {
    const count = places.length / 2, position = new Float32Array(3 * count);
    for (let i = 0; i < count; i++) position.set([LONG / 2, places[2 * i + 1], -places[2 * i]], 3 * i);
    this.real.geometry.dispose();
    this.real.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(position, 3));
    this.#paintReal();
  }

  /** field: { grid: [columns, rows], reach: [x, y], noise: two numbers per place, step after step } */
  setField(field) {
    this.field = field;
    this.setFrame(this.frame);
  }

  show(options) {
    Object.assign(this.shown, options);
    this.setFrame(this.frame);
  }

  /** Show one calculated step. */
  setFrame(k) {
    if (!this.walk) return;
    const { path, count, levels } = this.walk;
    this.frame = Math.min(Math.max(Math.round(k), 0), levels.length - 1);
    const at = this.points.geometry.attributes.position, x = this.#across(levels[this.frame]), from = 2 * count * this.frame;
    for (let n = 0; n < count; n++) at.setXYZ(n, x, path[from + 2 * n + 1], -path[from + 2 * n]);
    at.needsUpdate = true;
    this.lines.material.uniforms.now.value = this.frame;
    this.frames[2].position.x = x;
    this.lines.visible = this.shown.paths;
    this.real.visible = this.shown.real;
    this.#point(x);
    this.draw();
  }

  get places() {
    const { path, count } = this.walk;
    return path.subarray(2 * count * this.frame, 2 * count * (this.frame + 1));
  }

  #across(level) { return LONG * (0.5 - level / this.walk.most); }

  /** Arrows against the noise the network sees. At the last step there is none left to see. */
  #point(x) {
    const { field } = this;
    this.arrows.visible = this.shown.arrows && !!field && this.frame < this.walk.levels.length - 1;
    if (!this.arrows.visible) return;
    const [columns, rows] = field.grid, [wide, high] = field.reach, total = columns * rows, from = 2 * total * this.frame;
    const position = new Float32Array(18 * total), room = (2 * wide) / (columns - 1);
    for (let i = 0; i < total; i++) {
      const a = -wide + room * (i % columns), b = -high + ((2 * high) / (rows - 1)) * Math.floor(i / columns);
      const u = -field.noise[from + 2 * i], v = -field.noise[from + 2 * i + 1], size = Math.hypot(u, v) || 1;
      const length = (0.95 * room) / (1 + size), du = u * length, dv = v * length;
      const [ea, eb] = [a + du, b + dv];
      const head = (side) => [ea - 0.32 * du + side * 0.18 * dv, eb - 0.32 * dv - side * 0.18 * du];
      const [p, q] = [head(1), head(-1)];
      position.set([a, b, ea, eb, ea, eb, ...p, ea, eb, ...q].flatMap((_, k, all) => (k % 2 ? [] : [x, all[k + 1], -all[k]])), 18 * i);
    }
    this.arrows.geometry.dispose();
    this.arrows.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(position, 3));
  }

  // ---- How it looks

  #colour() {
    const { path, count, levels } = this.walk, one = colours(path, count), all = new Float32Array(3 * count * levels.length);
    for (let k = 0; k < levels.length; k++) all.set(one, 3 * count * k);
    this.points.geometry.setAttribute("color", new THREE.BufferAttribute(one, 3));
    this.lines.geometry.setAttribute("color", new THREE.BufferAttribute(all, 3));
  }

  #repaint() {
    const dark = DARK.matches, [net, ink] = ["--net", "--ink"].map(colour).map((c) => new THREE.Color().setRGB(...c, THREE.SRGBColorSpace));
    this.points.material.uniforms.glow.value = dark ? 0.3 : 0.2;
    this.points.material.uniforms.ring.value = dark ? 0.8 : 1;
    this.arrows.material.color.set(ink);
    this.arrows.material.opacity = dark ? 0.6 : 0.75;
    for (const frame of this.frames) frame.material.color.set(net);
    this.#paintReal();
    if (this.walk) this.#colour();
    this.draw();
  }

  #paintReal() {
    const { geometry } = this.real, count = geometry.attributes.position?.count;
    if (!count) return;
    const net = colour("--net");
    geometry.setAttribute("color", new THREE.BufferAttribute(Float32Array.from({ length: 3 * count }, (_, i) => net[i % 3]), 3));
  }

  // ---- Camera

  /** Unfold the axis of the noise steps, or fold it up again. */
  setSpace(on) {
    if (this.goal === (on ? 1 : 0)) return;
    if (!on) this.home.copy(this.camera.position).sub(this.controls.target).divideScalar(this.far);
    this.goal = on ? 1 : 0;
    this.controls.enabled = false;
    this.canvas.classList.toggle("turning", on);
    this.since = performance.now();
    this.begun = this.fold;
    this.draw();
  }

  #resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    // The controls above and below cover a part of the picture. The points stand between them.
    const small = width < 560, above = small ? 140 : 56, below = small ? 150 : 104, free = Math.max(height - above - below, 120);
    this.camera.aspect = width / height;
    this.camera.setViewOffset(width, height, 0, (below - above) / 2, width, height);
    const half = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)), high = free / height;
    this.near = Math.max(TALL / high, (2.7 * height) / width) / half;
    const before = this.far;
    this.far = this.#fit(high);
    for (const cloud of [this.points, this.real]) cloud.material.uniforms.room.value = (height * this.renderer.getPixelRatio()) / 2 / half;
    if (this.controls.enabled && before) this.camera.position.sub(this.controls.target).multiplyScalar(this.far / before).add(this.controls.target);
    else this.#place();
    this.draw();
  }

  /** The distance from which the whole axis can be seen, with `high` of the picture free. */
  #fit(high) {
    const eye = new THREE.PerspectiveCamera(this.camera.fov, this.camera.aspect, 0.1, 200), target = this.controls.target;
    const corners = [-1, 1].flatMap((x) => [-1.12, 1].flatMap((y) => [-1, 1].map((z) => [(x * LONG) / 2, y * EDGE, z * EDGE])));
    const fits = (distance) => {
      eye.position.copy(VIEW).multiplyScalar(distance).add(target);
      eye.lookAt(target);
      eye.updateMatrixWorld();
      return corners.every((corner) => {
        const at = new THREE.Vector3(...corner).project(eye);
        return Math.abs(at.x) < 0.97 && Math.abs(at.y) < 1.06 * high && at.z < 1;
      });
    };
    let distance = 8;
    while (!fits(distance) && distance < 100) distance *= 1.02;
    return distance;
  }

  /** Where the camera stands while the axis unfolds: it swings from the end of the axis to the side. */
  #place() {
    if (!this.near) return;
    const part = this.fold, flat = new THREE.Spherical(this.near, Math.PI / 2, Math.PI / 2);
    const space = new THREE.Spherical().setFromVector3(this.home.clone().multiplyScalar(this.far));
    const mix = (a, b) => a + (b - a) * part;
    this.camera.position.setFromSpherical(new THREE.Spherical(mix(flat.radius, space.radius), mix(flat.phi, space.phi), mix(flat.theta, space.theta)));
    const target = new THREE.Vector3(MIDDLE * part, 0, 0);
    this.camera.position.add(target);
    this.camera.lookAt(target);
  }

  draw() { this.waiting ??= requestAnimationFrame((now) => this.#render(now)); }

  #render(now) {
    this.waiting = null;
    if (this.fold !== this.goal) {
      const part = calm() ? 1 : Math.min((now - this.since) / FLIGHT, 1), smooth = part * part * (3 - 2 * part);
      this.fold = part === 1 ? this.goal : this.begun + (this.goal - this.begun) * smooth;
      this.#place();
      if (this.fold === this.goal) this.controls.enabled = this.goal === 1;
      this.draw();
    }
    if (this.controls.enabled) this.controls.update();
    // Folded up completely, a matrix could not be turned round any more.
    this.world.scale.x = Math.max(this.fold, 1e-6);
    const many = Math.sqrt(1000 / (this.walk?.count ?? 1000)), dark = DARK.matches;
    const { fresh, old, tail } = this.lines.material.uniforms, mix = (a, b) => a + (b - a) * this.fold;
    fresh.value = mix(0.55, 0.3 * (this.light ?? 1)) * Math.min(many, 1.6);
    old.value = mix(0, dark ? 0.2 : 0.16) * Math.min(many, 2) * (this.light ?? 1);
    tail.value = 5;
    this.lines.material.uniforms.whole.value = this.frame;
    this.points.material.uniforms.size.value = 0.15 * Math.min(Math.max(many, 0.75), 1.5);
    for (const [k, frame] of this.frames.entries()) {
      frame.visible = this.fold > 0;
      frame.material.opacity = this.fold * (k === 2 ? 0.4 : 0.22);
    }
    this.renderer.render(this.scene, this.camera);
    this.#label();
    this.ondrawn();
  }

  #label() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    this.names.forEach((name, i) => {
      name.hidden = this.fold < 1;
      if (name.hidden) return;
      const at = new THREE.Vector3((i - 0.5) * LONG, -EDGE - 0.12, 0).project(this.camera);
      name.style.transform = `translate(${((at.x + 1) / 2) * width}px, ${((1 - at.y) / 2) * height}px) translate(-50%, 0)`;
    });
  }
}
