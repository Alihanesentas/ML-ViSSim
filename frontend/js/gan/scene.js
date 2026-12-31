// Draws the game of two networks: real and made points on the discriminator's opinion, flat or as hills.
// Everything stands at the kept moment that is shown. Nothing is made up between two of them.
import * as THREE from "three";
import { Cameras, left } from "../core/camera.js";
import { DOTS, RIM } from "../clusters/space.js";
import { element } from "../core/format.js";
import { LIGHT } from "../surface/relief.js";
import { rendererOf } from "../surface/scene.js";

const UNIT = 2.2; // so many units of the plane are one unit of the space
const TALL = 0.42; // the height of a place that is surely real. Surely made is as deep.
const SMALL = 0.72; // as hills, the ground is drawn smaller, so that all of it can be seen
const LONGEST = 0.17; // an arrow
const TRAIL = 45; // moments

const GROUND = {
  vertexShader: `attribute float side; attribute float edge; varying float vSide; varying float vEdge; varying vec3 vUp; varying vec3 vEye;
    void main() { vSide = side; vEdge = edge; vUp = normal; vEye = cameraPosition - (modelMatrix * vec4(position, 1.0)).xyz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `uniform vec3 real; uniform vec3 made; uniform vec3 pale; uniform vec3 page; uniform float hills;
    varying float vSide; varying float vEdge; varying vec3 vUp; varying vec3 vEye;
    ${LIGHT}
    void main() {
      float sure = abs(vSide);
      vec3 up = normalize(mix(vec3(0.0, 1.0, 0.0), vUp, hills));
      // Orange that is only dimmed would be brown, so it turns a little on its way.
      vec3 paint = mix(page, vSide > 0.0 ? real : made * vec3(0.78, 0.52, 0.9), (0.03 + 0.12 * pow(sure, 0.75)) * (1.0 + 1.6 * hills));
      paint = paint * mix(1.0, pow(lightOn(up, vec2(1.0)), 1.2), hills) + hills * 0.1 * shineOn(up, normalize(vEye), vec2(1.0));
      // Thin lines join places of the same opinion, and a stronger one those where it cannot tell.
      float width = max(fwidth(vSide), 1e-5), level = vSide * 4.0;
      float thin = 1.0 - smoothstep(0.0, 1.1, abs(fract(level - 0.5) - 0.5) / (4.0 * width));
      float middle = 1.0 - smoothstep(0.4, 1.5, sure / width);
      float steep = smoothstep(0.0004, 0.004, width);
      paint = mix(paint, pale, steep * max(0.16 * thin * (1.0 - smoothstep(0.02, 0.06, width)), 0.65 * middle));
      gl_FragColor = vec4(paint, mix(1.0, 0.93, hills) * vEdge);
      #include <colorspace_fragment>
    }`,
};

/** The ground is made of few places, and a steep ridge across them would look like a saw. So every place leans as its neighbours do. */
function smooth({ array, count }, columns) {
  for (const step of [1, columns, 1, columns]) {
    const from = array.slice();
    for (let i = step; i < count - step; i++) {
      if (step === 1 && (i % columns === 0 || i % columns === columns - 1)) continue;
      for (let k = 3 * i; k < 3 * i + 3; k++) array[k] = (from[k - 3 * step] + 2 * from[k] + from[k + 3 * step]) / 4;
    }
  }
}

export class RivalScene {
  constructor(canvas, labels) {
    Object.assign(this, { canvas, labels, shown: { real: true, arrows: false, sheet: false, trail: false }, frame: 0, scale: 1 });
    this.renderer = rendererOf(canvas);
    this.scene = new THREE.Scene();
    this.world = new THREE.Group();
    this.scene.add(this.world);
    this.cameras = new Cameras(canvas, { ondraw: () => this.draw(), under: () => null });
    const { cameras } = this;
    cameras.flat = cameras.sliding.enabled = this.flat = true;
    cameras.turning.enabled = false;

    const style = getComputedStyle(document.documentElement), of = (name) => new THREE.Color(style.getPropertyValue(name).trim());
    this.colors = { real: of("--run-1"), made: of("--run-2"), pale: of("--net"), page: of("--stage") };
    const uniforms = Object.fromEntries(Object.entries({ ...this.colors, hills: 0 }).map(([name, value]) => [name, { value }]));
    const add = (thing, order) => { Object.assign(thing, { frustumCulled: false, renderOrder: order }); this.world.add(thing); return thing; };
    const lines = (color, opacity) => new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color, opacity, transparent: true, depthTest: false }));
    const dots = (size) => new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ ...DOTS, uniforms: { rim: RIM, size: { value: size * this.renderer.getPixelRatio() } }, transparent: true, depthTest: false }));
    this.ground = add(new THREE.Mesh(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ ...GROUND, uniforms, transparent: true, side: THREE.DoubleSide })), 0);
    this.sheet = add(lines(this.colors.pale, 0.5), 1);
    this.real = add(dots(9), 2);
    this.trail = add(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthTest: false })), 3);
    this.made = add(dots(10), 4);
    this.arrows = add(lines(of("--ink"), 0.75), 5);
    new ResizeObserver(() => this.#resize()).observe(canvas);
    this.#resize();
  }

  /** The page has another look. The ground and the points get their colours with the next run. */
  recolour() {
    const style = getComputedStyle(document.documentElement);
    for (const [name, from] of [["real", "--run-1"], ["made", "--run-2"], ["pale", "--net"], ["page", "--stage"]]) this.colors[name].set(style.getPropertyValue(from).trim());
    this.sheet.material.color.copy(this.colors.pale);
    this.arrows.material.color.set(style.getPropertyValue("--ink").trim());
  }

  /** run: { real, grid, reach, sheet_side, frames } of which more and more frames may come */
  setRun(run) {
    this.run = run;
    const { grid: [columns, rows], reach: [wide, high], real } = run, total = columns * rows, { geometry } = this.ground;
    const position = new Float32Array(3 * total), edge = new Float32Array(total), index = [];
    for (let i = 0; i < total; i++) {
      const a = (2 * (i % columns)) / (columns - 1) - 1, b = (2 * Math.floor(i / columns)) / (rows - 1) - 1;
      position.set([(a * wide) / UNIT, 0, (-b * high) / UNIT], 3 * i);
      // It fades away at its rim, because the plane goes on.
      edge[i] = Math.min((1 - Math.abs(a)) * 9, (1 - Math.abs(b)) * 7, 1);
      if (i % columns && i >= columns) index.push(i - columns - 1, i - columns, i - 1, i - columns, i, i - 1);
    }
    geometry.setIndex(index);
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("side", new THREE.BufferAttribute(new Float32Array(total), 1));
    geometry.setAttribute("edge", new THREE.BufferAttribute(edge, 1));
    this.#dots(this.real, real.length / 2, this.colors.real, 0.85);
    this.#dots(this.made, run.frames[0].made.length / 2, this.colors.made, 1);
    this.setFrame(0);
  }

  #dots(points, count, color, alpha) {
    const tone = new Float32Array(4 * count);
    for (let i = 0; i < count; i++) tone.set([color.r, color.g, color.b, alpha], 4 * i);
    points.geometry.dispose();
    points.geometry = new THREE.BufferGeometry();
    points.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * count), 3));
    points.geometry.setAttribute("tone", new THREE.BufferAttribute(tone, 4));
  }

  /** `places` holds two numbers per point, `opinion` one: how high it stands. */
  #put(points, places, opinion) {
    const { position } = points.geometry.attributes;
    for (let i = 0; i < position.count; i++) position.setXYZ(i, places[2 * i] / UNIT, TALL * opinion[i], -places[2 * i + 1] / UNIT);
    position.needsUpdate = true;
  }

  #lay(lines, places, colors) {
    lines.geometry.dispose();
    lines.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(places, 3));
    if (colors) lines.geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
  }

  show(options) {
    Object.assign(this.shown, options);
    if (this.run) this.setFrame(this.frame);
  }

  /** Show one kept moment. */
  setFrame(k) {
    const { run, shown } = this, frame = run.frames[k], { position, side } = this.ground.geometry.attributes;
    this.frame = k;
    side.array.set(frame.ground);
    for (let i = 0; i < side.count; i++) position.array[3 * i + 1] = TALL * frame.ground[i];
    position.needsUpdate = side.needsUpdate = true;
    if (!this.flat) {
      this.ground.geometry.computeVertexNormals();
      smooth(this.ground.geometry.attributes.normal, run.grid[0]);
    }
    this.#put(this.made, frame.made, frame.made_opinion);
    this.#put(this.real, run.real, frame.real_opinion);
    for (const name of Object.keys(shown)) this[name].visible = shown[name];
    if (shown.arrows) this.#point(frame);
    if (shown.sheet) this.#bend(frame);
    if (shown.trail) this.#follow(k);
    this.draw();
  }

  /** Where the discriminator pushes the first made points. Long arrows are drawn shorter than they are. */
  #point({ made, made_opinion, push }) {
    const places = [];
    for (let i = 0; i < push.length / 2; i++) {
      const u = push[2 * i], v = -push[2 * i + 1], size = Math.hypot(u, v), length = LONGEST / (size + 0.35);
      const x = made[2 * i] / UNIT, y = TALL * made_opinion[i], z = -made[2 * i + 1] / UNIT, du = u * length, dv = v * length;
      const end = [x + du, y, z + dv], head = (turn) => [end[0] - 0.3 * du + turn * 0.18 * dv, y, end[2] - 0.3 * dv - turn * 0.18 * du];
      places.push(x, y, z, ...end, ...end, ...head(1), ...end, ...head(-1));
    }
    this.#lay(this.arrows, places);
  }

  /** The regular grid of noise, as the generator bends it. */
  #bend({ sheet, sheet_opinion }) {
    const { sheet_side: side } = this.run, places = [];
    const at = (i) => places.push(sheet[2 * i] / UNIT, TALL * sheet_opinion[i], -sheet[2 * i + 1] / UNIT);
    // Every second line is drawn, but through all its points, so that the bends are round.
    for (let i = 0; i < side * side; i++) {
      const row = Math.floor(i / side), column = i % side;
      if (column && row % 2 === 0) { at(i - 1); at(i); }
      if (row && column % 2 === 0) { at(i - side); at(i); }
    }
    this.#lay(this.sheet, places);
  }

  /** The way of the middle of all made points through the last moments. */
  #follow(k) {
    const places = [], colors = [], { r, g, b } = this.colors.pale, first = Math.max(k - TRAIL, 0);
    for (let i = first + 1; i <= k; i++) {
      for (const j of [i - 1, i]) {
        const [x, y] = this.run.frames[j].middle;
        places.push(x / UNIT, 0, -y / UNIT);
        colors.push(r, g, b, 0.08 + 0.9 * ((j - first) / (k - first)) ** 1.5);
      }
    }
    this.#lay(this.trail, places, colors);
  }

  // ---- Camera

  setFlat(flat) {
    if (flat) this.toFlat = true;
    else {
      this.flat = this.toFlat = false;
      if (this.run) this.setFrame(this.frame);
    }
    this.cameras.setFlat(flat, () => { this.flat = flat; });
    this.draw();
  }

  whole() { this.cameras.visit("whole"); }

  #resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.cameras.resize(width, height, parseFloat(getComputedStyle(this.canvas).getPropertyValue("--raised")) || 0);
    this.draw();
  }

  draw() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = undefined;
      if (!this.canvas.clientWidth || !this.run) return;
      const ms = this.last ? Math.min(now - this.last, 60) : 16, goal = this.flat || this.toFlat ? 1 : SMALL;
      let moving = this.cameras.move(ms);
      this.scale += (goal - this.scale) * (1 - left(ms, 160));
      if (Math.abs(goal - this.scale) > 1e-3) moving = true;
      else this.scale = goal;
      this.world.scale.setScalar(this.scale);
      this.world.position.y = this.flat ? 0 : 0.45;
      this.ground.material.uniforms.hills.value = this.flat ? 0 : 1;
      this.world.updateMatrixWorld();
      this.renderer.render(this.scene, this.cameras.camera);
      this.#label();
      this.ondrawn?.();
      this.last = moving ? now : 0;
      if (moving) this.draw();
    });
  }

  /** As hills, three words say what the height means. */
  #label() {
    if (this.flat) return void (this.labels.children.length && this.labels.replaceChildren());
    const { clientWidth: width, clientHeight: height } = this.canvas, { camera } = this.cameras, [wide, high] = this.run.reach;
    const x = ((camera.position.x > 0 ? -1 : 1) * wide * 0.95) / UNIT, z = ((camera.position.z > 0 ? 1 : -1) * high * 0.9) / UNIT;
    const words = [["taken for real", 1], ["cannot tell", 0], ["taken for made", -1]].map(([text, side]) => {
      const at = this.world.localToWorld(new THREE.Vector3(x, TALL * side, z)).project(camera);
      const left = Math.min(Math.max(((at.x + 1) / 2) * width, 64), width - 64);
      return element("span", { class: side ? "axis" : "", style: `transform:translate(${left}px,${((1 - at.y) / 2) * height}px) translate(-50%,-50%)` }, text);
    });
    this.labels.replaceChildren(...words);
  }
}
