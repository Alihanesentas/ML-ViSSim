// The ground as a few rows show it: a net over the surface, for the step that looks at those rows only.
// With every step others come, and the net swings to where they see it.
import * as THREE from "three";
import { left } from "../core/camera.js";

const [HIGH, GONE] = [1, 1.3]; // in parts of the full height, where the net begins to fade and where it ends
// No height above this one is told apart. It is far out of sight, or the net would swing with a flat edge.
const MOST = 8;
const EVERY = 2; // which rows of the net are drawn as lines
const SWING = 90; // after this many milliseconds a third of the way is left

export class Ground {
  constructor(color, order) {
    this.color = color;
    this.order = order;
    this.group = new THREE.Group();
    this.group.visible = false;
  }

  #build(side) {
    const { color, order } = this, faces = [], lines = [], count = side * side, part = (k) => (2 * k) / (side - 1) - 1;
    this.places = new THREE.BufferAttribute(new Float32Array(3 * count), 3);
    this.shades = new THREE.BufferAttribute(new Float32Array(4 * count), 4);
    for (let i = 0; i < side; i++) {
      for (let j = 0; j < side; j++) {
        const at = i * side + j;
        this.places.setXYZ(at, part(j), 0, -part(i));
        this.shades.setXYZW(at, color.r, color.g, color.b, 1);
        if (i && j % EVERY === 0) lines.push(at - side, at);
        if (j && i % EVERY === 0) lines.push(at - 1, at);
        if (i && j) faces.push(at - side - 1, at - side, at - 1, at - side, at, at - 1);
      }
    }
    const shape = (index) => new THREE.BufferGeometry().setIndex(index).setAttribute("position", this.places).setAttribute("color", this.shades);
    const seen = { vertexColors: true, transparent: true, depthWrite: false };
    this.group.add(
      new THREE.Mesh(shape(faces), new THREE.MeshBasicMaterial({ ...seen, side: THREE.DoubleSide, opacity: 0.1 })),
      new THREE.LineSegments(shape(lines), new THREE.LineBasicMaterial({ ...seen, opacity: 0.75 })),
    );
    this.group.children.forEach((child, k) => Object.assign(child, { frustumCulled: false, renderOrder: order + k }));
  }

  /** heights: where the net goes, row by row, or null for none. tall: the full height of the surface, base: the lowest. */
  go(heights, tall, base) {
    this.goal = heights?.map((height) => (Number.isFinite(height) ? Math.min(Math.max(height, base), MOST * tall) : MOST * tall)) ?? null;
    this.tall = tall;
    if (this.goal && !this.places) this.#build(Math.sqrt(heights.length));
    // The first one is there at once.
    if (!this.goal || !this.group.visible) this.at = this.goal?.slice() ?? null;
    this.group.visible = !!this.goal;
    if (this.goal) this.#lay();
  }

  /** One frame of the swing. Answers whether there is more to come. */
  move(ms) {
    if (!this.goal || !this.at || this.at === this.goal) return false;
    const rest = left(ms, SWING);
    let far = 0;
    this.at = this.at.map((height, k) => {
      const way = (this.goal[k] - height) * rest;
      far = Math.max(far, Math.abs(way));
      return this.goal[k] - way;
    });
    if (far < 0.001) this.at = this.goal;
    this.#lay();
    return this.at !== this.goal;
  }

  #lay() {
    this.at.forEach((height, k) => {
      this.places.setY(k, height);
      this.shades.setW(k, Math.min(Math.max((GONE - height / this.tall) / (GONE - HIGH), 0), 1));
    });
    this.places.needsUpdate = this.shades.needsUpdate = true;
  }
}
