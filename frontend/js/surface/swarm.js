// Hundreds of walks at once. Every ball has the colour of the valley it will come to rest in, from the
// first step on, so the colours at the start show which valley catches which part of the surface.
import * as THREE from "three";
import { isLight } from "../core/theme.js";

const TAIL = 12; // steps of the path that stay visible behind a ball
const PIECE = 0.05; // a long step follows the ground in pieces of this length
const MOST = 24; // so many pieces of a tail are drawn at most
const BALL = 0.0095, SHADOW = 0.05;
const AWAY = 1e4; // where nobody sees it

export class Swarm {
  /**
   * walks: { places: [w0, w1, w0, w1, …] of all walks, one after the other, steps: how many each has }
   * colors: a THREE.Color for every walk, map: a soft round spot
   */
  constructor({ places, steps }, colors, map) {
    Object.assign(this, { places, steps, colors, count: steps.length, group: new THREE.Group() });
    this.first = [];
    steps.reduce((sum, own) => { this.first.push(sum); return sum + own + 1; }, 0);

    this.balls = new THREE.InstancedMesh(new THREE.SphereGeometry(BALL, 12, 8), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }), this.count);
    colors.forEach((color, k) => this.balls.setColorAt(k, color.clone().lerp(new THREE.Color("white"), 0.2)));
    // Where a ball has set out, a dot in its colour stays: a map of what every valley catches.
    this.starts = new THREE.InstancedMesh(new THREE.SphereGeometry(BALL * 1.35, 12, 8), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.85, depthWrite: false }), this.count);
    colors.forEach((color, k) => this.starts.setColorAt(k, color.clone().lerp(new THREE.Color("white"), 0.12)));
    const spots = new THREE.BufferGeometry();
    spots.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * this.count), 3));
    const shining = { transparent: true, depthWrite: false, blending: isLight() ? THREE.NormalBlending : THREE.AdditiveBlending, vertexColors: true };
    // A soft shadow under every ball keeps it apart from the ground and from its neighbours.
    this.shadows = new THREE.Points(spots, new THREE.PointsMaterial({ transparent: true, depthWrite: false, color: 0x000000, map, size: SHADOW, opacity: isLight() ? 0.25 : 0.6 }));
    const tails = new THREE.BufferGeometry();
    for (const name of ["position", "color"]) tails.setAttribute(name, new THREE.BufferAttribute(new Float32Array(6 * MOST * this.count), 3));
    this.tails = new THREE.LineSegments(tails, new THREE.LineBasicMaterial({ ...shining, opacity: isLight() ? 0.4 : 0.85 }));
    [this.starts, this.tails, this.shadows, this.balls].forEach((part, k) => Object.assign(part, { frustumCulled: false, renderOrder: 20 + k }));
    this.group.add(this.starts, this.tails, this.shadows, this.balls);
  }

  /** Lay all paths on the ground. onMap(w0, w1) gives [u, v] from -1 to 1, ground(u, v) a height or null. */
  lay(onMap, ground, lift) {
    const points = [], until = [];
    this.spots = new Float32Array(3 * (this.places.length / 2));
    for (let walk = 0; walk < this.count; walk++) {
      let before = null;
      for (let step = 0; step <= this.steps[walk]; step++) {
        const at = this.first[walk] + step, [u, v] = onMap(this.places[2 * at], this.places[2 * at + 1]), height = ground(u, v);
        const here = height === null ? null : [u, height + lift, -v];
        this.spots.set(here ?? [AWAY, AWAY, AWAY], 3 * at);
        if (before && here) {
          const pieces = Math.min(Math.ceil(Math.hypot(u - before[0], v + before[2]) / PIECE), MOST) || 1;
          let from = before;
          for (let k = 1; k <= pieces; k++) {
            const part = k / pieces, x = before[0] + part * (u - before[0]), y = -before[2] + part * (v + before[2]);
            const to = k === pieces ? here : [x, (ground(x, y) ?? 0) + lift, -y];
            points.push(...from, ...to);
            from = to;
          }
        }
        before = here;
        until.push(points.length / 6);
      }
    }
    Object.assign(this, { pieces: new Float32Array(points), until });
    const matrix = new THREE.Matrix4();
    this.first.forEach((at, walk) => this.starts.setMatrixAt(walk, matrix.makeTranslation(...this.spots.subarray(3 * at, 3 * at + 3))));
    this.starts.instanceMatrix.needsUpdate = true;
  }

  setStep(step) {
    if (!this.pieces) return;
    const { position, color } = this.tails.geometry.attributes, spot = this.shadows.geometry.attributes.position, matrix = new THREE.Matrix4();
    // Light fades out by growing dark. On paper that would leave black lines.
    const paper = isLight();
    let drawn = 0;
    for (let walk = 0; walk < this.count; walk++) {
      const first = this.first[walk], last = first + this.steps[walk], at = Math.min(first + step, last);
      const [x, y, z] = this.spots.subarray(3 * at, 3 * at + 3);
      spot.setXYZ(walk, x, y, z);
      this.balls.setMatrixAt(walk, matrix.makeTranslation(x, y, z));
      // Behind a ball that has come to rest, the tail goes on fading.
      const end = this.until[at], begin = Math.max(this.until[Math.min(Math.max(first + step - TAIL, first), last)], end - MOST), { r, g, b } = this.colors[walk];
      for (let piece = begin; piece < end; piece++, drawn++) {
        position.array.set(this.pieces.subarray(6 * piece, 6 * piece + 6), 6 * drawn);
        for (const side of [0, 1]) {
          const much = paper ? 1 : ((piece + side - begin) / (end - begin)) ** 1.5;
          color.setXYZ(2 * drawn + side, r * much, g * much, b * much);
        }
      }
    }
    this.tails.geometry.setDrawRange(0, 2 * drawn);
    for (const attribute of [position, color, spot, this.balls.instanceMatrix]) attribute.needsUpdate = true;
  }

  /** Seen from above, sizes are pixels. */
  setView(flat, scale) {
    const { material } = this.shadows;
    if (material.sizeAttenuation === flat) Object.assign(material, { sizeAttenuation: !flat, needsUpdate: true });
    material.size = flat ? 15 : SHADOW * scale;
    this.balls.count = this.count;
  }
}
