// The other places an algorithm has in mind besides its ball: a flock, a cloud of throws, the corners of a
// triangle or the edge of a circle. All of them were calculated, and they stand at their real cost.
import * as THREE from "three";
import { floats } from "../core/page.js";

const BALL = 0.011, PIECES = 24;

export class Company {
  /** run: an answer of run_simulation, color: a THREE.Color, order: when it is painted */
  constructor(run, color, order) {
    const { shape, count, places } = run.company;
    Object.assign(this, { shape, count, places: floats(places), group: new THREE.Group() });
    const paint = (more) => ({ color, transparent: true, depthWrite: false, ...more });
    if (shape === "ring") {
      const edge = new THREE.BufferGeometry();
      edge.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6 * PIECES * count), 3));
      this.edge = new THREE.LineSegments(edge, new THREE.LineBasicMaterial(paint({ opacity: 0.9 })));
    }
    // The edge of a circle is made of many corners, which need no balls of their own.
    if (shape !== "ring" || count <= 4) this.balls = new THREE.InstancedMesh(new THREE.SphereGeometry(BALL, 14, 10), new THREE.MeshBasicMaterial(paint({ opacity: 0.8 })), count);
    for (const part of [this.edge, this.balls]) if (part) this.group.add(Object.assign(part, { frustumCulled: false, renderOrder: order }));
  }

  /** onMap(w0, w1) gives [u, v] from -1 to 1, ground(u, v) a height or null */
  lay(step, onMap, ground, lift) {
    const at = [];
    for (let k = 0; k < this.count; k++) {
      const [w0, w1] = this.places.subarray(2 * (step * this.count + k));
      at.push(Number.isFinite(w0) ? onMap(w0, w1) : null);
    }
    this.group.visible = at.some(Boolean);
    if (!this.group.visible) return;
    const lying = ([u, v]) => { const height = ground(u, v); return height === null ? null : [u, height + lift, -v]; };
    if (this.balls) {
      const matrix = new THREE.Matrix4();
      at.forEach((place, k) => {
        const spot = place && lying(place);
        this.balls.setMatrixAt(k, spot ? matrix.makeTranslation(...spot) : matrix.makeScale(0, 0, 0));
      });
      this.balls.instanceMatrix.needsUpdate = true;
    }
    if (!this.edge) return;
    const { position } = this.edge.geometry.attributes, pieces = Math.max(1, Math.floor((PIECES * 3) / this.count));
    let drawn = 0;
    at.forEach((from, k) => {
      const to = at[(k + 1) % this.count];
      if (!from || !to) return;
      let before = lying(from);
      for (let piece = 1; piece <= pieces; piece++) {
        const part = piece / pieces, next = lying([from[0] + part * (to[0] - from[0]), from[1] + part * (to[1] - from[1])]);
        if (before && next) position.array.set([...before, ...next], 6 * drawn++);
        before = next;
      }
    });
    position.needsUpdate = true;
    this.edge.geometry.setDrawRange(0, 2 * drawn);
  }
}
