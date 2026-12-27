// A light from every place of the maze follows the best moves the agent knows. Its colour tells where
// that ends, so one sees at once how much of the maze has a way to the goal, and how the rest gets lost.
import * as THREE from "three";
import { soft } from "./scene.js";

const MOVE = 240, REST = 1100; // milliseconds for one move, and before all begin again
const LONGEST = 3; // times the longest way, so that circles can be seen as circles
const TAIL = 7, APART = 26; // lights behind each other, and the milliseconds between them
const AWAY = 1e4; // where nobody sees it
const WHITE = new THREE.Color("white");

/**
 * Where the best moves of every place lead: [{ end, moves }], moves: how many it takes to get there.
 * end is "circle" when a place comes twice, "unknown" when it does not know a move, or the kind of the last place.
 */
export function waysOf(cells, starts, next, free) {
  const known = new Map();
  for (const start of starts) {
    const way = [], met = new Set();
    let cell = start, end, moves = 0;
    while (end === undefined) {
      if (known.has(cell)) ({ end, moves } = known.get(cell));
      else if (met.has(cell)) end = "circle";
      else if (cells[cell] !== free) end = cells[cell];
      else {
        met.add(cell);
        way.push(cell);
        const to = next(cell);
        if (to === null) end = "unknown";
        else cell = to;
      }
    }
    // All places on the way share its end.
    way.reverse().forEach((place, k) => known.set(place, { end, moves: end === "unknown" ? moves + k : moves + k + 1 }));
  }
  return starts.map((cell) => known.get(cell));
}

export class Flow {
  /** count: how many lights, radius: of one light. */
  constructor(count, radius) {
    this.count = count;
    this.group = new THREE.Group();
    const spots = new THREE.BufferGeometry();
    for (const [name, size] of [["position", 3], ["color", 4]]) spots.setAttribute(name, new THREE.BufferAttribute(new Float32Array(size * TAIL * count), size));
    this.spots = new THREE.Points(spots, new THREE.PointsMaterial({ map: soft(), size: radius * 7, vertexColors: true, transparent: true, depthWrite: false }));
    this.balls = new THREE.InstancedMesh(new THREE.SphereGeometry(radius, 12, 8), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), count);
    // A dark edge keeps a light apart from a bright tile.
    this.edges = new THREE.InstancedMesh(new THREE.SphereGeometry(radius * 1.35, 12, 8), new THREE.MeshBasicMaterial({ color: "#1b1530", transparent: true, depthWrite: false }), count);
    this.edges.instanceMatrix = this.balls.instanceMatrix;
    [this.spots, this.edges, this.balls].forEach((part, k) => Object.assign(part, { frustumCulled: false, renderOrder: 60 + k }));
    this.group.add(this.spots, this.edges, this.balls);
    this.lights = null;
  }

  /**
   * starts: the places the lights begin at, next(cell): the place after it or null,
   * colors: a THREE.Color for every light, longest: moves of the longest way that ends
   */
  set(starts, next, colors, longest) {
    Object.assign(this, { starts, next, colors, longest });
    if (!this.lights) this.#again();
  }

  #again() {
    this.time = 0;
    this.lights = this.starts.map((cell) => ({ from: cell, to: this.next(cell), before: [] }));
  }

  /** ms: since the last picture, at(from, to, part): the point between two places, or in one if `to` is null. */
  move(ms, at) {
    const until = Math.max(LONGEST * this.longest, 12) * MOVE, was = Math.floor(this.time / MOVE), arrived = this.lights.every(({ to }) => to === null);
    this.time += ms;
    if (arrived) this.still = (this.still ?? 0) + ms;
    else this.still = 0;
    if (this.time > until + REST || this.still > REST) {
      this.still = 0;
      this.#again();
    } else {
      // The table of the agent can change while the light is on its way. The new moves count from the next place on.
      for (let k = was; k < Math.floor(this.time / MOVE); k++) for (const light of this.lights) if (light.to !== null) Object.assign(light, { from: light.to, to: this.next(light.to) });
    }
    const part = (this.time / MOVE) % 1, { position, color } = this.spots.geometry.attributes, matrix = new THREE.Matrix4(), shade = new THREE.Color();
    const fade = Math.min(this.time / 300, 1) * Math.min(Math.max((until + REST - this.time) / 500, 0), 1);
    this.lights.forEach((light, i) => {
      const here = at(light.from, light.to, part);
      light.before.unshift({ here, time: this.time });
      while (light.before.length > 1 && this.time - light.before.at(-1).time > TAIL * APART) light.before.pop();
      this.balls.setMatrixAt(i, matrix.makeTranslation(here.x, here.y, here.z));
      this.balls.setColorAt(i, shade.copy(this.colors[i]).lerp(WHITE, 0.25));
      for (let k = 0; k < TAIL; k++) {
        const place = light.before.find(({ time }) => this.time - time >= k * APART)?.here, much = place ? fade * 0.7 * (1 - k / TAIL) ** 1.6 : 0;
        position.setXYZ(i * TAIL + k, place?.x ?? AWAY, place?.y ?? AWAY, place?.z ?? AWAY);
        const { r, g, b } = this.colors[i];
        color.setXYZW(i * TAIL + k, r, g, b, much);
      }
    });
    this.balls.material.opacity = fade;
    this.edges.material.opacity = 0.6 * fade;
    position.needsUpdate = color.needsUpdate = this.balls.instanceMatrix.needsUpdate = this.balls.instanceColor.needsUpdate = true;
  }
}
