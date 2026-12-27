// How a network parts what no straight line can part: it lays the plane of the data over a sheet and
// folds it, layer by layer, until one flat cut is enough. Every place of the sheet is a real answer of
// the layer, seen from the three directions that the backend chose.
import { calm } from "../core/page.js";
import * as THREE from "three";
import { PLANE, featuresOf } from "./features.js";
import { TONES } from "../core/neurons.js";
import { rendererOf, soft } from "../surface/scene.js";
import { BEND } from "./signals.js";
import { OrbitControls } from "../../vendor/OrbitControls.js";

const SIDE = 49; // places along one side of the sheet
const EVERY = 4; // so many places lie between two lines of its pattern
const WIDE = 1.12, HIGH = 0.82; // how far the sheet reaches from the middle, and after the last layer up and down
const MOST = 12; // times that a thin sheet is made wider, so that one still sees a sheet
const ONWARD = 1500, REST = 350; // milliseconds from one layer to the next, and on every layer
const FROM = [2.1, 1.75, 3.3];

/** The features of many points and what every layer answers to them: one list per layer, neuron after neuron. */
export function answersTo(points, { weights, shifts }, activation, features = PLANE) {
  const count = points.length, layers = [new Float64Array(points.flatMap((point) => featuresOf(point, features)))];
  weights.forEach((layer, l) => {
    const into = layer.length, out = shifts[l].length, given = layers[l], answers = new Float64Array(count * out), bend = BEND[l === weights.length - 1 ? "sigmoid" : activation];
    for (let p = 0; p < count; p++) {
      for (let j = 0; j < out; j++) {
        let sum = shifts[l][j];
        for (let i = 0; i < into; i++) sum += layer[i][j] * given[p * into + i];
        answers[p * out + j] = bend(sum);
      }
    }
    layers.push(answers);
  });
  return layers;
}

/**
 * Where all points lie in the picture of every layer, the data first: [x, y, z, x, y, z, …].
 * cut: the height of the plane at which the network changes its answer after the last layer.
 * wider: how many times the last layer is drawn wider than it is. A network that is sure of itself leaves
 * hardly more than a line upwards.
 */
export function stagesOf(points, sheet, frame, run) {
  const answers = answersTo(points, frame, run.activation, run.features), last = run.folds.length, asks = frame.weights[last].map(([weight]) => weight), length = Math.hypot(...asks) || 1;
  let cut = 0, wider = 1;
  // The picture begins with the plane itself, whatever the network is given of it.
  const stages = [new Float64Array(points.flat()), ...answers.slice(1, -1)].map((given, l) => {
    const size = l ? run.sizes[l] : 2;
    let view = l ? run.folds[l - 1].directions : [[1, 0], [0, 0], [0, 1]];
    if (l === last) {
      // Up is where the answer grows, also while the network still learns.
      const up = asks.map((weight) => weight / length);
      const flat = (row) => { const part = row.reduce((sum, value, i) => sum + value * up[i], 0); return row.map((value, i) => value - part * up[i]); };
      view = [flat(view[0]), up, flat(view[2])];
    }
    const places = new Float32Array(3 * points.length), middle = [0, 0, 0];
    for (let p = 0; p < points.length; p++) {
      for (let axis = 0; axis < 3; axis++) {
        let sum = 0;
        for (let i = 0; i < size; i++) sum += view[axis][i] * given[p * size + i];
        places[3 * p + axis] = sum;
        if (p < sheet) middle[axis] += sum / sheet;
      }
    }
    let far = 1e-9, wide = 1e-9, high = 1e-9;
    for (let p = 0; p < sheet; p++) {
      const [x, y, z] = middle.map((m, axis) => places[3 * p + axis] - m);
      wide = Math.max(wide, Math.hypot(x, z));
      high = Math.max(high, Math.abs(y));
      far = Math.max(far, Math.hypot(x, y, z));
    }
    const upward = l === last ? Math.min(HIGH / high, WIDE / wide) : WIDE / far, level = l === last ? Math.min(WIDE / wide, MOST * upward) : upward;
    const scale = [level, upward, -level];
    for (let k = 0; k < places.length; k++) places[k] = (places[k] - middle[k % 3]) * scale[k % 3];
    if (l === last) { cut = (-frame.shifts[last][0] / length - middle[1]) * upward; wider = level / upward; }
    return places;
  });
  return { stages, cut, wider, chance: answers.at(-1) };
}

const mixed = (chance, much, into, at) => {
  const [low, none, high] = TONES, part = chance * 2 - 1, end = part < 0 ? low : high, strength = Math.abs(part) ** 0.8 * much;
  for (let c = 0; c < 3; c++) into[at + c] = ((none[c] + 14 + (end[c] - none[c] - 14) * strength) / 255) ** 2.2;
};

export class Fold {
  /** onstage(at, wider) is called when the sheet goes to a layer, or when the last one is no longer drawn as wide as
   * it is. 0 is the data. */
  constructor(canvas, onstage, labels) {
    Object.assign(this, { canvas, labels, onstage, at: 0, goal: 0, shown: false });
  }

  #begin() {
    this.renderer = rendererOf(this.canvas);
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.05, 50);
    this.camera.position.set(...FROM);
    this.controls = Object.assign(new OrbitControls(this.camera, this.canvas), { enableDamping: !calm(), dampingFactor: 0.09, minDistance: 1.2, maxDistance: 9 });
    this.controls.addEventListener("change", () => this.draw());
    this.canvas.addEventListener("pointerdown", () => { this.touched = true; });
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x6d7880, 2.4));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-2, 3, 1.5);
    this.scene.add(sun);

    const index = [], lines = [], n = SIDE, sheet = new THREE.BufferGeometry();
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const a = i * n + j;
        if (i < n - 1 && j < n - 1) index.push(a, a + n, a + 1, a + 1, a + n, a + n + 1);
        if (j < n - 1 && i % EVERY === 0) lines.push(a, a + 1);
        if (i < n - 1 && j % EVERY === 0) lines.push(a, a + n);
      }
    }
    this.places = new THREE.BufferAttribute(new Float32Array(3 * n * n), 3);
    this.tones = new THREE.BufferAttribute(new Float32Array(3 * n * n), 3);
    sheet.setIndex(index).setAttribute("position", this.places).setAttribute("color", this.tones);
    const net = new THREE.BufferGeometry().setIndex(lines).setAttribute("position", this.places);
    this.sheet = new THREE.Mesh(sheet, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.75, transparent: true, opacity: 0.82, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    this.net = new THREE.LineSegments(net, new THREE.LineBasicMaterial({ color: "white", transparent: true, opacity: 0.2, depthWrite: false }));
    this.cut = new THREE.Group();
    const wide = 2.3, plane = new THREE.PlaneGeometry(wide, wide).rotateX(-Math.PI / 2);
    this.cut.add(
      new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ color: "white", transparent: true, side: THREE.DoubleSide, depthWrite: false })),
      new THREE.LineSegments(new THREE.EdgesGeometry(plane), new THREE.LineBasicMaterial({ color: "white", transparent: true })),
    );
    [this.sheet, this.net, this.cut].forEach((part) => { part.frustumCulled = false; this.scene.add(part); });
    this.cut.children.forEach((part) => { part.renderOrder = 5; });
    const line = (k) => ((k + 0.5) / n) * 2 - 1;
    this.sheetPoints = Array.from({ length: n * n }, (_, k) => [line(k % n), -line(Math.floor(k / n))]);
  }

  /** The training has another result, or shows another epoch. */
  set(run, frame) {
    if (!this.shown) return;
    if (!this.renderer) this.#begin();
    if (this.run !== run) {
      const deepest = run.sizes.length - 2, was = this.run && this.run.sizes.length - 2;
      this.goal = was === undefined || this.goal === was ? deepest : Math.min(this.goal, deepest);
      this.at = calm() ? this.goal : Math.min(this.at, deepest);
      this.run = run;
      this.points = [...this.sheetPoints.map(([a, b]) => [a * run.reach, b * run.reach]), ...run.points.x];
      this.#balls(run.points);
      this.wider = null;
    }
    const { stages, cut, wider, chance } = stagesOf(this.points, SIDE * SIDE, frame, run);
    Object.assign(this, { stages, height: cut });
    if (this.wider !== wider > 1.5) {
      this.wider = wider > 1.5;
      this.onstage(this.goal, this.wider);
    }
    for (let k = 0; k < SIDE * SIDE; k++) mixed(chance[k], 0.8, this.tones.array, 3 * k);
    this.tones.needsUpdate = true;
    this.draw();
  }

  #balls({ y }) {
    for (const part of [this.balls, this.glow]) { part?.removeFromParent(); part?.geometry.dispose(); part?.material.dispose(); }
    const size = y.length > 500 ? 0.0115 : 0.017, colors = [TONES[0], TONES[2]].map((c) => new THREE.Color(`rgb(${c})`)), light = colors.map((c) => c.clone().lerp(new THREE.Color("white"), 0.06));
    this.balls = new THREE.InstancedMesh(new THREE.SphereGeometry(size, 14, 10), new THREE.MeshBasicMaterial(), y.length);
    y.forEach((kind, k) => this.balls.setColorAt(k, light[Number(kind)]));
    const spots = new THREE.BufferGeometry();
    spots.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * y.length), 3));
    spots.setAttribute("color", new THREE.Float32BufferAttribute(y.flatMap((kind) => colors[Number(kind)].toArray()), 3));
    this.glow = new THREE.Points(spots, new THREE.PointsMaterial({ map: soft(), size: size * 7, vertexColors: true, transparent: true, opacity: 0.28, depthWrite: false, blending: THREE.AdditiveBlending }));
    [this.balls, this.glow].forEach((part, k) => { Object.assign(part, { frustumCulled: false, renderOrder: 3 + k }); this.scene.add(part); });
  }

  show(on) {
    this.shown = on;
    if (!on) return cancelAnimationFrame(this.waiting), (this.waiting = null);
    this.draw();
  }

  /** Let the sheet move to a layer. */
  to(stage) {
    this.goal = stage;
    if (calm()) this.at = stage;
    this.onstage(stage, this.wider);
    this.draw();
  }

  /** Back to the data at once. */
  rewind() {
    this.at = this.goal = 0;
    this.draw();
  }

  /** From the data through all layers. */
  replay() {
    if (!calm()) this.at = 0;
    this.touched = false;
    this.to(this.run.sizes.length - 2);
  }

  draw() {
    if (!this.shown || !this.stages) return;
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = null;
      const gone = Math.min(now - (this.before ?? now), 60), going = this.at !== this.goal;
      this.before = now;
      if (going) {
        // One step may skip layers: it takes no longer than two.
        const pace = Math.max(Math.abs(this.goal - this.at) / 2, 1) / (ONWARD + REST), way = Math.sign(this.goal - this.at);
        this.at = way > 0 ? Math.min(this.at + gone * (this.pace ??= pace), this.goal) : Math.max(this.at - gone * (this.pace ??= pace), this.goal);
        // A slow turn shows the depth.
        if (!this.touched) this.camera.position.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.00016 * gone);
      } else this.pace = null;
      const moved = this.controls.update();
      this.#render();
      this.ondrawn?.();
      if (going || moved) this.draw();
      else this.before = null;
    });
  }

  #render() {
    const { stages, at, renderer, camera, canvas } = this, width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const size = renderer.getSize(new THREE.Vector2());
    if (size.x !== width || size.y !== height) renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.fov = width < height ? 44 : 32;
    // The words above the sheet need some room.
    camera.setViewOffset(width, height, 0, -0.05 * height, width, height);

    const first = Math.min(Math.floor(at), stages.length - 1), next = Math.min(first + 1, stages.length - 1), rest = REST / (ONWARD + REST), raw = Math.min(Math.max((at - first) / (1 - rest), 0), 1);
    const part = raw * raw * (3 - 2 * raw), from = stages[first], to = stages[next], many = 3 * SIDE * SIDE, balls = this.glow.geometry.attributes.position;
    for (let k = 0; k < many; k++) this.places.array[k] = from[k] + part * (to[k] - from[k]);
    for (let k = many; k < from.length; k++) balls.array[k - many] = from[k] + part * (to[k] - from[k]);
    this.places.needsUpdate = balls.needsUpdate = true;
    this.sheet.geometry.computeVertexNormals();
    const matrix = new THREE.Matrix4();
    for (let k = 0; k < balls.count; k++) this.balls.setMatrixAt(k, matrix.makeTranslation(balls.array[3 * k], balls.array[3 * k + 1], balls.array[3 * k + 2]));
    this.balls.instanceMatrix.needsUpdate = true;

    const near = Math.max(0, 1 - 2 * (stages.length - 1 - first - part));
    this.cut.visible = near > 0 && Math.abs(this.height) < 1.5;
    this.cut.position.y = this.height;
    this.cut.children[0].material.opacity = 0.09 * near;
    this.cut.children[1].material.opacity = 0.5 * near;
    renderer.render(this.scene, camera);
  }
}
