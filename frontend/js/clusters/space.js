// The surface over the plane: how dense the points are, or how far it is to the nearest centre.
import * as THREE from "three";
import { Cameras } from "../core/camera.js";
import { mixed, palette, pointColors } from "./plane.js";
import { clearOf, coversOf } from "../core/cover.js";
import { element, short } from "../core/format.js";
import { cssColor, isLight, onTheme } from "../core/theme.js";
import { SUN, seeThrough, shadowOf } from "../surface/relief.js";
import { rendererOf } from "../surface/scene.js";

const TALL = 0.85;
const RULES = 4; // every fourth line of places is drawn

/** The rim of the points: dark in the dark, white on paper. */
export const RIM = { value: new THREE.Color() };
const paint = () => RIM.value.set(`rgb(${cssColor("--rim")})`);
paint();
onTheme(paint);

/** Round points with a thin rim, as large from near as from far. */
export const DOTS = {
  vertexShader: `attribute vec4 tone; uniform float size; varying vec4 shade;
    void main() { shade = tone; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_PointSize = size; }`,
  fragmentShader: `uniform vec3 rim; varying vec4 shade;
    void main() {
      float r = length(gl_PointCoord - 0.5) * 2.0, soft = fwidth(r);
      float disc = 1.0 - smoothstep(0.42 - soft, 0.42, r), ring = 1.0 - smoothstep(0.54 - soft, 0.54, r);
      gl_FragColor = vec4(mix(shade.rgb, rim, 0.85 * ring * (1.0 - disc)), ring * shade.a);
      if (gl_FragColor.a < 0.01) discard;
      #include <colorspace_fragment>
    }`,
};

export class ClusterSpace {
  constructor(canvas, labels) {
    this.canvas = canvas;
    this.labels = labels;
    this.renderer = rendererOf(canvas);
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x59606a, 1.5));
    const sun = new THREE.DirectionalLight(0xffffff, 2.6);
    sun.position.copy(SUN);
    this.scene.add(sun);
    this.cameras = new Cameras(canvas, { ondraw: () => this.draw(), under: () => null });
    new ResizeObserver(() => this.#resize()).observe(canvas);
    this.#resize();
  }

  /** Take over a run that holds a surface for every frame. */
  setRun(run) {
    this.world?.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    this.world?.removeFromParent();
    this.world = new THREE.Group();
    this.#fit();
    this.scene.add(this.world);
    this.run = run;
    this.colors = palette(this.labels);
    const { side, field, heights, method } = run, most = (list) => list.reduce((a, b) => Math.max(a, b), 0);
    // k-means has no height at the edge that would mean anything: what counts is where points are.
    this.top = (method === "means" ? most(heights) : Math.max(most(field), most(heights), ...(run.frames ?? []).flatMap((f) => f.peaks ?? []))) || 1;

    const position = new Float32Array(3 * side * side), index = [], rules = [];
    for (let i = 0; i < side; i++) {
      for (let j = 0; j < side; j++) {
        const at = i * side + j;
        position[3 * at] = (2 * j) / (side - 1) - 1;
        position[3 * at + 2] = (2 * i) / (side - 1) - 1;
        if (i && j) index.push(at - side - 1, at - 1, at - side, at - side, at - 1, at);
        if (j && !(i % RULES)) rules.push(at - 1, at);
        if (i && !(j % RULES)) rules.push(at - side, at);
      }
    }
    const ground = new THREE.BufferGeometry();
    ground.setAttribute("position", new THREE.BufferAttribute(position, 3));
    ground.setAttribute("color", new THREE.BufferAttribute(new Float32Array(4 * side * side), 4));
    ground.setIndex(index);
    this.ground = new THREE.Mesh(ground, new THREE.MeshStandardMaterial({ vertexColors: true, transparent: true, roughness: 0.62, side: THREE.DoubleSide }));
    const net = new THREE.BufferGeometry();
    net.setAttribute("position", ground.attributes.position);
    net.setIndex(rules);
    this.net = new THREE.LineSegments(net, this.#thin(this.colors.net, 0.16));
    this.dots = this.#dots(run.points.length, 13);
    this.net.renderOrder = 1;
    this.dots.renderOrder = 2;
    seeThrough(this.net);
    const shadow = shadowOf(() => [0, 0, 0], new THREE.Color(isLight() ? 0x2a3040 : 0x000000), 0, isLight() ? 0.16 : 0.36);
    shadow.position.y = -0.03;
    shadow.renderOrder = -1;
    this.world.add(shadow, this.ground, this.net, this.dots);
    const edge = [[-1, -1], [1, -1], [1, 1], [-1, 1]].flatMap(([x, z], i, all) => [x, 0, z, all[(i + 1) % 4][0], 0, all[(i + 1) % 4][1]]);
    this.world.add(this.#lines(edge, 0.35));
    if (method === "density") this.world.add(this.#lines(edge.map((v, i) => (i % 3 === 1 ? this.#height(run.enough) : v)), 0.6));
    if (run.frames) {
      this.centres = this.#dots(run.frames[0].centres.length, 30);
      this.ways = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
      this.world.add(this.centres, this.ways);
    } else this.centres = this.ways = null;
    for (const thing of this.world.children) thing.frustumCulled = false;
    if (this.centres) this.centres.renderOrder = 4, this.ways.renderOrder = 3;
  }

  #thin(color, opacity) {
    return new THREE.LineBasicMaterial({ color: new THREE.Color(...color.map((c) => c / 255)).convertSRGBToLinear(), transparent: true, opacity, depthWrite: false });
  }

  #lines(points, opacity) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    return new THREE.LineSegments(geometry, this.#thin(this.colors.soft, opacity));
  }

  #dots(count, size) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * count), 3));
    geometry.setAttribute("tone", new THREE.BufferAttribute(new Float32Array(4 * count), 4));
    return new THREE.Points(geometry, new THREE.ShaderMaterial({ ...DOTS, uniforms: { rim: RIM, size: { value: size * this.renderer.getPixelRatio() } }, transparent: true, depthWrite: false }));
  }

  /** Densities differ by many times, so their heights are drawn as square roots. */
  #height(value) {
    const part = Math.min(value / this.top, 1);
    return TALL * (this.run.method === "mixture" ? Math.sqrt(part) : part);
  }

  #world([a, b], value) {
    const reach = this.run.field_reach;
    return [a / reach, this.#height(value), -b / reach];
  }

  /** Show one calculated frame. `k` counts the steps, and DBSCAN has the same surface in all of them. */
  setFrame(k) {
    const { run, colors } = this, { side, method, frames } = run, still = method === "density";
    const places = side * side, from = still ? 0 : k * places, groups = frames?.[k].centres.length;
    const of = (group) => colors.groups[group % colors.groups.length];
    const { position, color } = this.ground.geometry.attributes, tone = new THREE.Color();
    const paint = (list, at, rgb, alpha) => {
      tone.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace).toArray(list, 4 * at);
      list[4 * at + 3] = alpha;
    };
    const reached = still ? new Set(run.labelsAt(k)) : null;
    for (let at = 0; at < places; at++) {
      const height = this.#height(run.field[from + at]), part = height / TALL;
      position.array[3 * at + 1] = height;
      if (method === "mixture") {
        const own = run.owners.subarray((from + at) * groups, (from + at + 1) * groups);
        paint(color.array, at, mixed(Array.from(own, (byte) => byte / 255), of), 0.04 + 0.82 * part ** 0.7);
      } else if (method === "means") paint(color.array, at, of(run.owners[from + at]), 0.3 + 0.55 * (1 - part) ** 1.2);
      else {
        const owner = run.owners[at], known = owner !== 255 && reached.has(owner);
        paint(color.array, at, known ? of(owner) : colors.soft, (known ? 0.2 : 0.1) + 0.55 * part);
      }
    }
    position.needsUpdate = color.needsUpdate = true;
    this.ground.geometry.computeVertexNormals();

    const dots = this.dots.geometry.attributes, tones = pointColors(run, k, colors), count = run.points.length;
    run.points.forEach((point, i) => {
      dots.position.array.set(this.#world(point, run.heights[(still ? 0 : k * count) + i]), 3 * i);
      paint(dots.tone.array, i, tones[i] ?? colors.soft, tones[i] ? 1 : 0.7);
    });
    dots.position.needsUpdate = dots.tone.needsUpdate = true;
    if (frames) this.#setCentres(k, of, paint);
    this.k = k;
    this.draw();
  }

  #setCentres(k, of, paint) {
    const { frames } = this.run, marks = this.centres.geometry.attributes, height = (frame, g) => frame.peaks?.[g] ?? 0;
    const places = [], tones = [];
    frames[k].centres.forEach((centre, g) => {
      marks.position.array.set(this.#world(centre, height(frames[k], g)), 3 * g);
      paint(marks.tone.array, g, of(g), 1);
      for (let i = 1; i <= k; i++) {
        for (const at of [i - 1, i]) {
          places.push(...this.#world(frames[at].centres[g], height(frames[at], g)));
          const shade = [];
          paint(shade, 0, of(g), 0.1 + 0.8 * (at / k) ** 1.5);
          tones.push(...shade);
        }
      }
    });
    marks.position.needsUpdate = marks.tone.needsUpdate = true;
    this.ways.geometry.dispose();
    this.ways.geometry = new THREE.BufferGeometry();
    this.ways.geometry.setAttribute("position", new THREE.Float32BufferAttribute(places, 3));
    this.ways.geometry.setAttribute("color", new THREE.Float32BufferAttribute(tones, 4));
  }

  /** A little smaller and higher than the middle, so that the bar for playing covers nothing. */
  #fit() {
    this.world?.scale.setScalar(this.canvas.clientWidth < 500 ? 1.25 : 0.88);
    if (this.world) this.world.position.y = 0.2;
    this.world?.updateMatrixWorld();
  }

  #resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.covers = coversOf(this.canvas);
    this.cameras.resize(width, height, parseFloat(getComputedStyle(this.canvas).getPropertyValue("--raised")) || 0);
    this.#fit();
    this.draw();
  }

  draw() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = undefined;
      if (!this.canvas.clientWidth || !this.run) return;
      const moving = this.cameras.move(this.last ? Math.min(now - this.last, 60) : 16);
      this.renderer.render(this.scene, this.cameras.camera);
      this.#drawLabels();
      this.ondrawn?.();
      this.last = moving ? now : 0;
      if (moving) this.draw();
    });
  }

  #drawLabels() {
    const { run } = this, { clientWidth: width, clientHeight: height } = this.canvas, { camera } = this.cameras, reach = run.field_reach, texts = [];
    const add = (text, x, y, z, kind = "", above = 0) => {
      const at = this.world.localToWorld(new THREE.Vector3(x, y, z)).project(camera);
      const left = ((at.x + 1) / 2) * width, top = ((1 - at.y) / 2) * height - above;
      if (at.z < 1) texts.push(element("span", { class: kind, style: `transform:translate(${left}px,${top}px) translate(-50%,-50%);opacity:${clearOf(this.covers ?? [], left, top)}` }, text));
    };
    const front = camera.position.z >= 0 ? 1 : -1, right = camera.position.x >= 0 ? 1 : -1;
    for (let v = Math.ceil(-reach); v <= reach; v++) {
      add(short(v), v / reach, 0, front * 1.07);
      add(short(v), right * 1.07, 0, -v / reach);
    }
    if (run.method === "density") add(`${run.enough} neighbours`, -right, this.#height(run.enough) + 0.03, front, "mark");
    run.frames?.[this.k].centres.forEach((centre, g) => {
      const [x, y, z] = this.#world(centre, run.frames[this.k].peaks?.[g] ?? 0);
      add(String(g + 1), x, y, z, "axis", 18);
    });
    this.labels.replaceChildren(...texts);
  }
}
