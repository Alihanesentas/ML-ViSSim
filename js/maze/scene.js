// Draws a maze whose places stand as high as their value, and the agents walking over them.
// World units: the longer side of the maze runs from -REACH to REACH, the height from 0 to TALL.
import * as THREE from "three";
import { Cameras } from "../core/camera.js";
import { Flow, waysOf } from "./flow.js";
import { element } from "../core/format.js";
import { polished } from "../surface/relief.js";
import { fading, rendererOf, soft, veil } from "../surface/scene.js";
import { isLight } from "../core/theme.js";

const REACH = 1.1;
const TALL = 0.62;
const LOW = 0.035; // a place with the lowest value is still a tile
const TRAIL = 40; // so many of the last moves stay visible
const BALL = 0.15; // of a cell
const CAP = 0.012; // the rounded top of a tile
const BENDS = 6; // pieces of a line within one cell
const FROM = new THREE.Vector3(0.38, 0.86, 0.95).normalize(); // where the viewer stands
const ROOM = { top: 84, side: 26 }; // what the controls cover of the stage, in pixels
export const [FREE, WALL, GOAL, PIT, PRIZE] = [0, 1, 2, 3, 4];
/** Where a light ends decides its colour. */
const FATES = { [GOAL]: "--goal", [PRIZE]: "--prize", [PIT]: "--lost", circle: "--circle", unknown: "--soft" };
/** Up, right, down, left: how the row and the column change. */
export const WAYS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
const PAINT = { roughness: 1 };
const NOWHERE = new THREE.Matrix4().makeScale(0, 0, 0);

export class MazeScene {
  constructor(canvas, labels, { onpick = () => {}, onhover = () => {} } = {}) {
    Object.assign(this, { canvas, labels, onhover, view: "3d", arrows: true, routes: true, pointed: null, leader: 0, spent: [] });
    this.renderer = rendererOf(canvas);
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8f88a4, 1.9));
    const sun = new THREE.DirectionalLight(0xffffff, 2.3);
    sun.position.set(-2, 3.2, 1);
    // High places throw a shadow on the low ones beside them.
    sun.castShadow = true;
    Object.assign(sun.shadow, { radius: 5, intensity: 0.7, bias: -0.0006, normalBias: 0.006 });
    Object.assign(sun.shadow.camera, { left: -1.7, right: 1.7, top: 1.7, bottom: -1.7, near: 1.5, far: 6.5 });
    sun.shadow.mapSize.set(1536, 1536);
    Object.assign(this.renderer.shadowMap, { enabled: true, type: THREE.PCFSoftShadowMap });
    this.scene.add(sun);
    this.cameras = new Cameras(canvas, { ondraw: () => this.draw(), under: (event) => this.#hit(event)?.point ?? null });
    this.home = null;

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
    this.#resize();
  }

  /** maze: the answer of the backend, colors: the CSS colour of every agent */
  setMaze(maze, colors) {
    Object.assign(this, { maze, colors, values: null, pointed: null });
    this.size = (2 * REACH) / Math.max(maze.rows, maze.columns);
    this.open = new Set(maze.reachable);
    this.#build();
    this.#stay(() => {});
  }

  /** Fly back to where the whole maze fills the picture. */
  whole() {
    this.home = this.#fit();
    this.cameras.visit({ from: this.home.from.toArray(), to: this.home.to.toArray() });
  }

  /** After a change of the maze or the window, look at all of it again, unless the viewer has moved. */
  #stay(change) {
    const { space, turning } = this.cameras, still = !this.home || space.position.distanceTo(this.home.from) < 1e-3;
    change();
    if (!still || !this.maze || !this.canvas.clientWidth) return;
    this.home = this.#fit();
    space.position.copy(this.home.from);
    turning.target.copy(this.home.to);
    space.lookAt(turning.target);
    this.draw();
  }

  /** The place from which the maze just fits between the controls. */
  #fit() {
    const { clientWidth: width, clientHeight: height } = this.canvas, { rows, columns } = this.maze, camera = this.cameras.space.clone();
    const x = (columns * this.size) / 2 + 0.05, z = (rows * this.size) / 2 + 0.05, bottom = document.getElementById("player").offsetHeight + 22, corners = [-x, x].flatMap((a) => [0, TALL].flatMap((b) => [-z, z].map((c) => new THREE.Vector3(a, b, c))));
    const wide = 1 - (2 * ROOM.side) / width, high = 1 - (ROOM.top + bottom) / height, middle = (bottom - ROOM.top) / height;
    const to = new THREE.Vector3(0, TALL / 3, 0);
    let far = 4;
    for (let turn = 0; turn < 25; turn++) {
      camera.position.copy(to).addScaledVector(FROM, far);
      camera.lookAt(to);
      camera.updateMatrixWorld();
      const seen = corners.map((corner) => corner.clone().project(camera)), box = new THREE.Box3().setFromPoints(seen);
      const half = far * Math.tan((camera.fov * Math.PI) / 360), off = box.getCenter(new THREE.Vector3());
      to.add(new THREE.Vector3(off.x * half * camera.aspect, (off.y - middle) * half, 0).applyQuaternion(camera.quaternion));
      far *= 0.4 + 0.6 * Math.max((box.max.x - box.min.x) / 2 / wide, (box.max.y - box.min.y) / 2 / high);
    }
    return { from: to.clone().addScaledVector(FROM, far), to };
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

  /** A light from every place on the way the best moves make. onfates({ goal: 12, … }) counts how they end. */
  setFlow(on, onfates = () => {}) {
    Object.assign(this, { flowing: on, onfates });
    this.#layFlow();
    this.draw();
  }

  #layFlow() {
    if (!this.flowing || !this.values) {
      this.flow?.group.removeFromParent();
      this.flow = null;
      return;
    }
    const { cells, rows, columns } = this.maze, starts = [...this.open].filter((cell) => cells[cell] === FREE);
    const next = (cell) => {
      const { best } = this, [way] = best[cell];
      if (cells[cell] !== FREE || way === undefined) return null;
      const row = Math.floor(cell / columns) + WAYS[way][0], column = (cell % columns) + WAYS[way][1], to = row * columns + column;
      // Against a wall it stays where it is, again and again.
      return row < 0 || column < 0 || row >= rows || column >= columns || cells[to] === WALL ? cell : to;
    };
    if (!this.flow || this.flow.maze !== this.maze) {
      this.flow?.group.removeFromParent();
      this.flow = Object.assign(new Flow(starts.length, this.size * 0.1), { maze: this.maze });
      this.world.add(this.flow.group);
      this.tints = Object.fromEntries(Object.entries(FATES).map(([end, name]) => [end, this.#color(name)]));
    }
    const ways = waysOf(cells, starts, next, FREE);
    this.flow.set(starts, next, ways.map(({ end }) => this.tints[end]), Math.max(...ways.map(({ moves }) => moves), 1));
    const count = {};
    for (const { end } of ways) count[end] = (count[end] ?? 0) + 1;
    this.onfates(count, starts.length);
  }

  /** A place between two cells. The light crosses their edge at the height of the higher one. */
  #between(from, to, part) {
    const a = this.#place(from), lift = this.size * 0.07;
    if (to === null) return a.setY(a.y + lift);
    const b = this.#place(to), top = Math.max(a.y, b.y), eased = part * part * (3 - 2 * part);
    const y = part < 0.5 ? a.y + (top - a.y) * Math.min(part * 2.4, 1) : b.y + (top - b.y) * Math.min((1 - part) * 2.4, 1);
    return a.lerp(b, eased).setY(y + lift);
  }

  /** Keep the agent whose values are shown in the middle of the picture. */
  follow(on) {
    this.cameras.goal = on ? () => this.balls[this.leader].position.clone() : null;
    this.draw();
  }

  /**
   * values: one number per cell, range: [lowest, highest] of the whole training,
   * best: for every cell the moves to draw, sure: for every cell from 0 to 1 how clearly to draw them,
   * walks: [{ places, route }] with one entry per agent
   */
  show(values, range, best, sure, walks) {
    Object.assign(this, { values, range, best, sure, walks });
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
    if (this.world) this.spent.push(this.world);
    this.world?.removeFromParent();
    this.world = new THREE.Group();
    this.scene.add(this.world);
    const { rows, columns, cells } = this.maze, { size } = this;
    this.above = [0, 1, 2, 3, 4].map((k) => this.#color(`--value-${k}`));
    this.below = [this.above[0], ...[1, 2].map((k) => this.#color(`--below-${k}`))];
    this.paint = Object.fromEntries(["stone", "goal", "pit", "floor", "arrow", "on-arrow", "edge"].map((name) => [name, this.#color(`--${name}`)]));
    const plate = new THREE.Mesh(tile(columns * size + 0.07, rows * size + 0.07, size * 0.22, 0.01), new THREE.MeshStandardMaterial({ ...PAINT, color: this.paint.floor }));
    plate.scale.y = 0.03;
    plate.position.y = -0.031;
    plate.receiveShadow = true;
    this.world.add(plate);
    // A tile is a column as high as its value, with a top whose edges are rounded.
    this.blocks = this.#many(tile(size * 0.93, size * 0.93, size * 0.16), new THREE.MeshStandardMaterial(PAINT), cells.length);
    this.caps = this.#many(tile(size * 0.93, size * 0.93, size * 0.16, CAP), new THREE.MeshStandardMaterial(PAINT), cells.length);
    for (const part of [this.blocks, this.caps]) part.castShadow = part.receiveShadow = true;

    const tip = new THREE.Shape([[0, 0.27], [0.085, 0.13], [0.02, 0.15], [0.02, -0.25], [-0.02, -0.25], [-0.02, 0.15], [-0.085, 0.13]].map(([x, y]) => new THREE.Vector2(x * size, y * size)));
    this.tips = this.#many(new THREE.ShapeGeometry(tip).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), 4 * cells.length);

    // The end of the way: a pin as high as the reward, with a small round marker on top.
    this.ends = cells.flatMap((kind, cell) => (kind === GOAL || kind === PRIZE ? [{ cell, pin: new THREE.Mesh(new THREE.CylinderGeometry(size * 0.018, size * 0.018, 1, 8), veil(this.paint.goal, 0.8)), mark: this.#marker(this.paint.goal, size * (kind === GOAL ? 0.2 : 0.13), 1) }] : []));
    for (const { pin, mark } of this.ends) this.world.add(pin, mark);

    this.balls = [];
    this.lines = this.colors.map((name, order) => {
      const color = this.#color(name), at = 20 + 10 * order;
      const line = (thick, material, count, age, layer) => {
        const mesh = this.#many(new THREE.CylinderGeometry(thick, thick, 1, 8, 1, true), material, count);
        mesh.renderOrder = at + layer;
        return Object.assign(mesh, { age });
      };
      const ages = [{ value: 1 }, { value: 1 }], most = BENDS * cells.length;
      const edge = line(size * 0.042, fading(this.paint.edge, ages[0], isLight() ? 0.9 : 0.6, isLight() ? 0.8 : 0.6), most, ages[0], 0);
      const route = line(size * 0.022, fading(color, ages[0], 0.95, isLight() ? 0.7 : 0.45), most, ages[0], 1);
      const trail = line(size * 0.016, fading(color, ages[1], 0.75, 0), BENDS * TRAIL, ages[1], 2);
      edge.instanceMatrix = route.instanceMatrix;
      const ball = this.#marker(color, size * BALL, at + 5);
      this.balls.push(ball);
      this.world.add(ball);
      return { edge, route, trail };
    });
    this.frame = new THREE.LineSegments(new THREE.EdgesGeometry(tile(size * 0.95, size * 0.95, size * 0.16).scale(1, 0.001, 1), 60), veil(this.paint.arrow, 0.7));
    this.frame.renderOrder = 90;
    this.world.add(this.frame);
    this.#update();
  }

  /** A smooth round marker with a dark rim and a shadow around it. */
  #marker(color, radius, order) {
    const marker = new THREE.Group(), shadow = new THREE.Sprite(new THREE.SpriteMaterial({ map: soft(), color: 0x000000, opacity: 0.5, depthWrite: false }));
    shadow.scale.setScalar(radius * 4.6);
    marker.add(shadow, new THREE.Mesh(new THREE.SphereGeometry(radius * 1.2, 32, 20), veil(this.#color("--rim"), 1)), new THREE.Mesh(new THREE.SphereGeometry(radius * 1.05, 32, 20), polished(color)));
    marker.children.forEach((part, k) => { part.renderOrder = order + k; });
    return marker;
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
    const { cells, rewards } = this.maze, { size, blocks, caps, tips } = this, color = new THREE.Color(), ink = new THREE.Color();
    // Where one stands. At the end of the way that is the reward, although its tile lies on the floor.
    this.tops = cells.map((kind, cell) => {
      if (kind === WALL) return size * 0.4;
      if (kind === GOAL || kind === PRIZE) return Math.max(this.height(rewards[cell]), LOW);
      if (kind === PIT) return CAP + 0.002;
      return this.open.has(cell) ? this.height(this.values[cell]) : LOW / 2;
    });
    const turned = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), one = new THREE.Vector3(1, 1, 1);
    cells.forEach((kind, cell) => {
      const top = this.#place(cell), free = kind === FREE && this.open.has(cell), end = kind === GOAL || kind === PRIZE, high = end ? LOW : top.y;
      blocks.setMatrixAt(cell, new THREE.Matrix4().makeScale(1, high - CAP, 1).setPosition(top.x, 0, top.z));
      caps.setMatrixAt(cell, new THREE.Matrix4().makeTranslation(top.x, high - CAP, top.z));
      if (free) this.#shade(color, this.values[cell]);
      else if (end) color.copy(this.paint.goal).lerp(this.paint.floor, 0.6);
      else color.copy(this.paint[{ [WALL]: "stone", [PIT]: "pit" }[kind] ?? "floor"]);
      blocks.setColorAt(cell, color);
      caps.setColorAt(cell, color);
      const strong = this.paint[color.r * 0.3 + color.g * 0.6 + color.b * 0.1 > 0.25 ? "arrow" : "on-arrow"];
      for (let way = 0; way < 4; way++) {
        const shown = free && this.arrows && this.best[cell].length < 3 && this.best[cell].includes(way), tied = shown && this.best[cell].length > 1;
        // Two equally good moves share the place: smaller, each on its own side. With more there is no advice yet.
        const out = tied ? size * 0.2 : 0, at = new THREE.Vector3(top.x + WAYS[way][1] * out, top.y + 0.004, top.z + WAYS[way][0] * out);
        tips.setMatrixAt(4 * cell + way, shown ? new THREE.Matrix4().compose(at, turned.setFromAxisAngle(up, (-way * Math.PI) / 2), one.setScalar(tied ? 0.6 : 1)) : NOWHERE);
        tips.setColorAt(4 * cell + way, ink.copy(color).lerp(strong, 0.75 * this.sure[cell]));
      }
    });
    for (const mesh of [blocks, caps, tips]) mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
    // The raycaster remembers where the blocks were.
    for (const mesh of [blocks, caps]) mesh.boundingSphere = mesh.boundingBox = null;
    for (const { cell, pin, mark } of this.ends) {
      const at = this.#place(cell);
      mark.position.copy(at);
      pin.position.set(at.x, (at.y + LOW) / 2, at.z);
      pin.scale.y = Math.max(at.y - LOW, 0.001);
    }

    this.walks.forEach(({ places, route }, order) => {
      // Two agents in one place stand next to each other.
      const aside = (order - (this.walks.length - 1) / 2) * size * 0.2, { trail, route: line, edge } = this.lines[order];
      this.#lay(trail, places.slice(-TRAIL - 1), aside);
      this.#lay(line, this.routes ? route : [], aside);
      edge.count = line.count;
      const at = this.#place(places.at(-1));
      this.balls[order].position.set(at.x + aside, at.y + size * BALL * 1.4, at.z + aside);
    });
    this.#layFlow();
    this.draw();
  }

  /** The colour of a value: none at zero, above it longer waves the higher it is, and shorter ones below zero. */
  #shade(color, value) {
    const list = value < 0 ? this.below : this.above, most = Math.max(...this.range.map(Math.abs)) || 1;
    const at = Math.min(Math.abs(value) / most, 1) * (list.length - 1), k = Math.min(Math.floor(at), list.length - 2);
    return color.lerpColors(list[k], list[k + 1], at - k);
  }

  /** The colours from the lowest to the highest value, for the scale next to the picture. */
  gradient() {
    const [low, high] = this.range, stops = Array.from({ length: 21 }, (_, k) => `#${this.#shade(new THREE.Color(), low + ((high - low) * k) / 20).getHexString()}`);
    return `linear-gradient(to top, ${stops.join(", ")})`;
  }

  /**
   * A line from place to place. It crosses every edge at the height of the higher side, so that no
   * tile hides it, and turns within a place in a small bow.
   */
  #lay(mesh, all, aside) {
    const places = all.filter((cell, k) => k === 0 || cell !== all[k - 1]), up = new THREE.Vector3(0, 1, 0), points = [];
    const middles = places.map((cell) => this.#place(cell).add(new THREE.Vector3(aside, 0.007, aside)));
    const edges = middles.slice(1).map((b, k) => { const a = middles[k]; return a.clone().lerp(b, 0.5).setY(Math.max(a.y, b.y)); });
    middles.forEach((middle, k) => {
      const into = edges[k - 1], out = edges[k];
      if (!into || !out) return points.push(middle);
      points.push(into);
      if (places[k - 1] === places[k + 1]) points.push(middle);
      else if (into.x === out.x || into.z === out.z) points.push(into.clone().setY(middle.y).lerp(middle, 0.4), out.clone().setY(middle.y).lerp(middle, 0.4));
      else for (let bend = 1; bend < BENDS - 1; bend++) points.push(new THREE.QuadraticBezierCurve3(into, middle, out).getPoint(bend / (BENDS - 1)));
      points.push(out);
    });
    let count = 0;
    for (let k = 1; k < points.length; k++) {
      const along = points[k].clone().sub(points[k - 1]), long = along.length();
      if (long < 1e-6 || count === mesh.instanceMatrix.count) continue;
      mesh.setMatrixAt(count++, new THREE.Matrix4().compose(points[k].clone().add(points[k - 1]).multiplyScalar(0.5), new THREE.Quaternion().setFromUnitVectors(up, along.divideScalar(long)), new THREE.Vector3(1, long * 1.03, 1)));
    }
    mesh.count = count;
    mesh.age.value = Math.max(count, 1);
    mesh.instanceMatrix.needsUpdate = true;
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
    this.renderer.setSize(width, height, false);
    this.#stay(() => this.cameras.resize(width, height));
    this.draw();
  }

  #hit(event) {
    if (!this.values) return null;
    const box = this.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.cameras.camera);
    return ray.intersectObjects([this.blocks, this.caps])[0] ?? null;
  }

  /** Ask for one new picture. Many calls before the next frame draw only once. */
  draw() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = undefined;
      const gone = this.last ? Math.min(now - this.last, 60) : 16, moving = this.cameras.move(gone) || !!this.flow;
      this.flow?.move(gone, (from, to, part) => this.#between(from, to, part));
      if (this.frame) {
        this.frame.visible = this.pointed !== null && !!this.values;
        if (this.frame.visible) this.frame.position.copy(this.#place(this.pointed)).add(new THREE.Vector3(0, 0.006, 0));
      }
      this.renderer.render(this.scene, this.cameras.camera);
      // Their successors are drawn now and have taken over the shaders.
      for (const old of this.spent.splice(0)) old.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); o.dispose?.(); });
      if (this.values) this.#drawLabels();
      this.ondrawn?.();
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
    cells.forEach((kind, cell) => { if ((kind === GOAL || kind === PRIZE) && cell !== this.pointed) add(kind === GOAL ? "goal" : "small reward", cell); });
    if (this.pointed !== null) add(this.nameOf?.(this.pointed) ?? "", this.pointed);
    this.labels.replaceChildren(...texts);
  }
}

/** A rounded rectangle, one unit high, or with softly rounded upper edges `cap` high. */
function tile(width, depth, corner, cap = 0) {
  const x = width / 2 - cap, z = depth / 2 - cap, r = Math.max(corner - cap, 0.001), shape = new THREE.Shape();
  shape.moveTo(-x + r, -z).lineTo(x - r, -z).quadraticCurveTo(x, -z, x, -z + r).lineTo(x, z - r).quadraticCurveTo(x, z, x - r, z);
  shape.lineTo(-x + r, z).quadraticCurveTo(-x, z, -x, z - r).lineTo(-x, -z + r).quadraticCurveTo(-x, -z, -x + r, -z);
  const solid = new THREE.ExtrudeGeometry(shape, { depth: cap ? 0.0001 : 1, curveSegments: 5, bevelEnabled: cap > 0, bevelSize: cap, bevelThickness: cap, bevelSegments: 3 });
  return solid.rotateX(-Math.PI / 2);
}
