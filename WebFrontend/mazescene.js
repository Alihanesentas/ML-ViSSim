// Draws a maze whose places stand as high as their value, and the agents walking over them.
// World units: the longer side of the maze runs from -REACH to REACH, the height from 0 to TALL.
import * as THREE from "three";
import { Cameras } from "./camera.js";
import { element } from "./format.js";

const REACH = 0.9;
const TALL = 0.75;
const LOW = 0.02; // a place with the lowest value is still a tile
const TRAIL = 40; // so many of the last moves stay visible
const BALL = 0.3; // of a cell
export const [FREE, WALL, GOAL, PIT, PRIZE] = [0, 1, 2, 3, 4];
/** Up, right, down, left: how the row and the column change. */
export const WAYS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
const PAINT = { roughness: 0.9 };
const NOWHERE = new THREE.Matrix4().makeScale(0, 0, 0);

export class MazeScene {
  constructor(canvas, labels, { onpick = () => {}, onhover = () => {} } = {}) {
    Object.assign(this, { canvas, labels, onhover, view: "3d", arrows: true, routes: true, pointed: null, leader: 0 });
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9499, 1.9));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-2, 3, 1.2);
    this.scene.add(sun);
    this.cameras = new Cameras(canvas, { ondraw: () => this.draw(), under: (event) => this.#hit(event)?.point ?? null });

    // A click changes the maze, a drag turns it.
    let down = null;
    canvas.addEventListener("pointerdown", (event) => { down = event.isPrimary && event.button === 0 ? [event.clientX, event.clientY] : null; });
    canvas.addEventListener("pointerup", (event) => {
      if (!down || Math.hypot(event.clientX - down[0], event.clientY - down[1]) > 5) return;
      const cell = this.#hit(event)?.instanceId;
      if (cell !== undefined) onpick(cell);
    });
    canvas.addEventListener("pointermove", (event) => { if (!event.buttons && event.pointerType === "mouse") this.point(this.#hit(event)?.instanceId ?? null); });
    canvas.addEventListener("pointerleave", () => this.point(null));
    new ResizeObserver(() => this.#resize()).observe(canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.#build());
    this.#resize();
  }

  /** maze: the answer of the backend, colors: the CSS colour of every agent */
  setMaze(maze, colors) {
    Object.assign(this, { maze, colors, values: null, pointed: null });
    this.size = (2 * REACH) / Math.max(maze.rows, maze.columns);
    this.open = new Set(maze.reachable);
    this.#build();
  }

  setView(view) {
    this.cameras.setFlat(view === "2d", () => {
      this.view = view;
      this.#update();
    });
  }

  /** Whether the best moves and the ways they make are drawn. */
  setShown(what, on) {
    this[what] = on;
    this.#update();
  }

  /** Keep the agent whose values are shown in the middle of the picture. */
  follow(on) {
    this.cameras.goal = on ? () => this.balls[this.leader].position.clone() : null;
    this.draw();
  }

  /**
   * values: one number per cell, range: [lowest, highest] of the whole training,
   * best: for every cell the moves to draw, walks: [{ places, route }] with one entry per agent
   */
  show(values, range, best, walks) {
    Object.assign(this, { values, range, best, walks });
    this.#update();
  }

  /** Mark one cell, or none. */
  point(cell) {
    if (cell === this.pointed) return;
    this.pointed = cell;
    this.onhover(cell);
    this.draw();
  }

  height(value) {
    const [low, high] = this.range;
    return LOW + (TALL - LOW) * Math.min(Math.max((value - low) / (high - low || 1), 0), 1);
  }

  /** The middle of a cell, at the height of its top. */
  #place(cell) {
    const { rows, columns } = this.maze;
    return new THREE.Vector3(((cell % columns) + 0.5 - columns / 2) * this.size, this.tops[cell], (Math.floor(cell / columns) + 0.5 - rows / 2) * this.size);
  }

  #build() {
    if (!this.maze) return;
    this.world?.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
    this.world?.removeFromParent();
    this.world = new THREE.Group();
    this.scene.add(this.world);
    const { rows, columns, cells } = this.maze, { size } = this;
    this.shades = [0, 1, 2, 3, 4].map((k) => this.#color(`--depth-${k}`));
    this.paint = Object.fromEntries(["stone", "goal", "pit", "line", "ink", "panel"].map((name) => [name, this.#color(`--${name}`)]));
    const plate = new THREE.Mesh(new THREE.BoxGeometry(columns * size + 0.06, 0.03, rows * size + 0.06), new THREE.MeshStandardMaterial({ ...PAINT, color: this.#color("--wall") }));
    plate.position.y = -0.016;
    this.blocks = this.#many(new THREE.BoxGeometry(size * 0.95, 1, size * 0.95).translate(0, 0.5, 0), new THREE.MeshStandardMaterial(PAINT), cells.length);

    const tip = new THREE.Shape([[0, 0.34], [0.17, 0.12], [0.055, 0.12], [0.055, -0.1], [-0.055, -0.1], [-0.055, 0.12], [-0.17, 0.12]].map(([x, y]) => new THREE.Vector2(x * size, y * size)));
    this.tips = this.#many(new THREE.ShapeGeometry(tip).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), 4 * cells.length);

    this.balls = [];
    this.lines = this.colors.map((name) => {
      const color = this.#color(name), material = new THREE.MeshBasicMaterial({ color });
      const ball = new THREE.Group(), rim = new THREE.MeshBasicMaterial({ color: this.paint.ink, side: THREE.BackSide });
      ball.add(new THREE.Mesh(new THREE.SphereGeometry(size * BALL, 32, 20), new THREE.MeshStandardMaterial({ color, roughness: 0.45 })), new THREE.Mesh(new THREE.SphereGeometry(size * BALL * 1.12, 32, 20), rim));
      this.balls.push(ball);
      this.world.add(ball);
      const box = new THREE.BoxGeometry(1, 1, 1);
      return { trail: this.#many(box, material, 3 * TRAIL), route: this.#many(box.clone(), material.clone(), 3 * cells.length) };
    });
    this.frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(size, 0.001, size)), new THREE.LineBasicMaterial({ color: this.paint.ink }));
    this.world.add(plate, this.frame);
    this.#update();
  }

  #many(geometry, material, count) {
    const mesh = new THREE.InstancedMesh(geometry, material, count);
    mesh.frustumCulled = false;
    this.world.add(mesh);
    return mesh;
  }

  /** Give every place its present height and colour, and everything on top of it as well. */
  #update() {
    if (!this.values) return this.draw();
    const { cells, rewards } = this.maze, { size, blocks, tips } = this, color = new THREE.Color();
    this.tops = cells.map((kind, cell) => {
      if (kind === WALL) return size * 0.55;
      if (kind === GOAL || kind === PRIZE) return Math.max(this.height(rewards[cell]), 0.05);
      if (kind === PIT) return 0.004;
      return this.open.has(cell) ? this.height(this.values[cell]) : LOW / 2;
    });
    const turned = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(1, 1, 1);
    cells.forEach((kind, cell) => {
      const top = this.#place(cell), free = kind === FREE && this.open.has(cell);
      blocks.setMatrixAt(cell, new THREE.Matrix4().makeScale(1, top.y, 1).setPosition(top.x, 0, top.z));
      if (free) this.#shade(color, (top.y - LOW) / (TALL - LOW));
      else color.copy(this.paint[{ [WALL]: "stone", [GOAL]: "goal", [PRIZE]: "goal", [PIT]: "pit" }[kind] ?? "line"]);
      blocks.setColorAt(cell, color);
      const light = color.r * 0.3 + color.g * 0.6 + color.b * 0.1 > 0.22;
      for (let way = 0; way < 4; way++) {
        const shown = free && this.arrows && this.best[cell].includes(way), tied = shown && this.best[cell].length > 1;
        // Equally good moves share the place: smaller, each on its own side.
        const out = tied ? size * 0.2 : 0, at = new THREE.Vector3(top.x + WAYS[way][1] * out, top.y + 0.014, top.z + WAYS[way][0] * out);
        tips.setMatrixAt(4 * cell + way, shown ? new THREE.Matrix4().compose(at, turned.setFromAxisAngle(up, (-way * Math.PI) / 2), one.setScalar(tied ? 0.55 : 1)) : NOWHERE);
        tips.setColorAt(4 * cell + way, color.setHex(light ? 0x2a1242 : 0xffffff));
        if (free) this.#shade(color, (top.y - LOW) / (TALL - LOW));
      }
    });
    for (const mesh of [blocks, tips]) mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
    // The raycaster remembers where the blocks were.
    blocks.boundingSphere = blocks.boundingBox = null;

    this.walks.forEach(({ places, route }, order) => {
      // Two agents in one place stand next to each other.
      const aside = (order - (this.walks.length - 1) / 2) * size * 0.26;
      const { trail, route: line } = this.lines[order];
      this.#lay(trail, places.slice(-TRAIL - 1), aside, size * 0.045);
      this.#lay(line, this.routes ? route : [], aside, size * 0.1);
      const at = this.#place(places.at(-1));
      this.balls[order].position.set(at.x + aside, at.y + size * BALL, at.z + aside);
    });
    this.draw();
  }

  #shade(color, part) {
    const at = Math.min(Math.max(part, 0), 1) * 4, k = Math.min(Math.floor(at), 3);
    return color.lerpColors(this.shades[k], this.shades[k + 1], at - k);
  }

  /** A line from place to place: flat over the tops, straight up and down between them. */
  #lay(mesh, places, aside, thick) {
    let count = 0;
    const put = (a, b) => {
      const long = (axis) => Math.abs(a[axis] - b[axis]) + thick;
      mesh.setMatrixAt(count++, new THREE.Matrix4().makeScale(long("x"), Math.min(long("y"), Math.abs(a.y - b.y) + 0.006), long("z")).setPosition((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2));
    };
    const over = (cell) => this.#place(cell).add(new THREE.Vector3(aside, 0.006 + thick * 0.05, aside));
    for (let k = 1; k < places.length; k++) {
      if (places[k] === places[k - 1]) continue;
      const a = over(places[k - 1]), b = over(places[k]), edge = a.clone().lerp(b, 0.5);
      const low = new THREE.Vector3(edge.x, a.y, edge.z), high = new THREE.Vector3(edge.x, b.y, edge.z);
      // The step stands on the side of the lower place, outside the higher block.
      const out = a.y < b.y ? a : b, away = new THREE.Vector3(Math.sign(out.x - edge.x), 0, Math.sign(out.z - edge.z)).multiplyScalar(Math.abs(aside) + this.size * 0.03);
      put(a, low);
      put(low.add(away), high.add(away));
      put(new THREE.Vector3(edge.x, b.y, edge.z), b);
    }
    mesh.count = count;
    mesh.instanceMatrix.needsUpdate = true;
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
    this.cameras.resize(width, height);
    this.draw();
  }

  #hit(event) {
    if (!this.values) return null;
    const box = this.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.cameras.camera);
    return ray.intersectObject(this.blocks)[0] ?? null;
  }

  /** Ask for one new picture. Many calls before the next frame draw only once. */
  draw() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = undefined;
      const moving = this.cameras.move(this.last ? Math.min(now - this.last, 60) : 16);
      if (this.frame) {
        this.frame.visible = this.pointed !== null && !!this.values;
        if (this.frame.visible) this.frame.position.copy(this.#place(this.pointed)).add(new THREE.Vector3(0, 0.006, 0));
      }
      this.renderer.render(this.scene, this.cameras.camera);
      if (this.values) this.#drawLabels();
      this.last = moving ? now : 0;
      if (moving) this.draw();
    });
  }

  #drawLabels() {
    const { clientWidth: width, clientHeight: height } = this.canvas, texts = [];
    const add = (text, cell, kind = "mark") => {
      const at = this.#place(cell);
      if (this.view === "3d") at.y += this.size * 1.15;
      else at.z -= this.size * 0.75;
      at.project(this.cameras.camera);
      if (at.z < 1) texts.push(element("span", { class: kind, style: `transform:translate(${((at.x + 1) / 2) * width}px,${((1 - at.y) / 2) * height}px) translate(-50%,-50%)` }, text));
    };
    const { cells, start } = this.maze;
    if (start !== this.pointed) add("start", start);
    cells.forEach((kind, cell) => { if ((kind === GOAL || kind === PRIZE) && cell !== this.pointed) add(kind === GOAL ? "goal" : "small prize", cell); });
    if (this.pointed !== null) add(this.nameOf?.(this.pointed) ?? "", this.pointed);
    this.labels.replaceChildren(...texts);
  }
}
