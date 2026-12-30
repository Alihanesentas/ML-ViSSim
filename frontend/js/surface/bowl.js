// What a step takes the ground for: a bowl that touches the surface under the ball with the same slope.
// The step goes to its bottom. Gradient descent believes in a round one that is as wide as its rate
// allows, Newton's method measures how the ground really bends.
import * as THREE from "three";
import { isLight } from "../core/theme.js";

const ROUND = 72, RINGS = 12; // pieces of one ring, and how many rings
const RIM = 1.12; // the ball stands at 1, the bottom is at 0
const EVERY = 3, SPOKES = 12; // which rings are drawn as lines, and how many lines lead to the bottom
const [EDGE, GONE] = [1, 1.35]; // on the map, where the bowl begins to fade and where it ends

/**
 * The bowl at one place: its bottom, how much lower that is, and the two half axes of the ring at the
 * height of the place. Null where the ground does not bend, so that there is no bottom.
 */
export function bowlOf(w, slope, [aa, ab, bb]) {
  const middle = (aa + bb) / 2, apart = Math.hypot((aa - bb) / 2, ab), low = middle - apart, high = middle + apart;
  if (!(low > 1e-9 * high)) return null;
  const turn = Math.atan2(2 * ab, aa - bb) / 2, long = [-Math.sin(turn), Math.cos(turn)], short = [Math.cos(turn), Math.sin(turn)];
  const part = (axis, size) => (axis[0] * slope[0] + axis[1] * slope[1]) / size;
  const a = part(short, high), b = part(long, low), drop = (high * a * a + low * b * b) / 2;
  if (!(drop > 0) || !Number.isFinite(drop)) return null;
  const axis = (direction, size) => direction.map((d) => d * Math.sqrt((2 * drop) / size));
  return { bottom: [0, 1].map((k) => w[k] - a * short[k] - b * long[k]), drop, axes: [axis(short, high), axis(long, low)] };
}

export class Bowl {
  constructor(color, order) {
    const count = ROUND * RINGS + 1, faces = [], lines = [], at = (ring, k) => 1 + (ring - 1) * ROUND + (k % ROUND);
    for (let ring = 1; ring <= RINGS; ring++) {
      for (let k = 0; k < ROUND; k++) {
        if (ring === 1) faces.push(0, at(1, k), at(1, k + 1));
        else faces.push(at(ring - 1, k), at(ring, k), at(ring - 1, k + 1), at(ring - 1, k + 1), at(ring, k), at(ring, k + 1));
        if (ring % EVERY === 0) lines.push(at(ring, k), at(ring, k + 1));
        if (k % (ROUND / SPOKES) === 0) lines.push(ring === 1 ? 0 : at(ring - 1, k), at(ring, k));
      }
    }
    this.places = new THREE.BufferAttribute(new Float32Array(3 * count), 3);
    this.shades = new THREE.BufferAttribute(new Float32Array(4 * count), 4);
    const { r, g, b } = color;
    for (let k = 0; k < count; k++) this.shades.setXYZW(k, r, g, b, 1);
    const part = (index) => new THREE.BufferGeometry().setIndex(index).setAttribute("position", this.places).setAttribute("color", this.shades);
    const seen = { vertexColors: true, transparent: true, depthWrite: false };
    this.group = new THREE.Group();
    this.group.add(
      new THREE.Mesh(part(faces), new THREE.MeshBasicMaterial({ ...seen, side: THREE.DoubleSide, opacity: 0.2 })),
      new THREE.LineSegments(part(lines), new THREE.LineBasicMaterial({ ...seen, opacity: 0.6, blending: isLight() ? THREE.NormalBlending : THREE.AdditiveBlending })),
    );
    this.group.children.forEach((child, k) => Object.assign(child, { frustumCulled: false, renderOrder: order + k }));
  }

  /**
   * bowl: see bowlOf, cost: at the place where it touches the surface,
   * onMap(w0, w1): from -1 to 1, height(cost): how high that is drawn, base: the lowest height there is
   */
  lay(bowl, cost, onMap, height, base) {
    this.group.visible = !!bowl;
    if (!bowl) return;
    const { bottom, drop, axes: [a, b] } = bowl;
    for (let k = 0; k < this.places.count; k++) {
      const ring = k ? Math.floor((k - 1) / ROUND) + 1 : 0, out = (RIM * ring) / RINGS, turn = (2 * Math.PI * ((k - 1) % ROUND)) / ROUND, x = out * Math.cos(turn), y = out * Math.sin(turn);
      const [u, v] = onMap(bottom[0] + x * a[0] + y * b[0], bottom[1] + x * a[1] + y * b[1]), high = height(cost + drop * (out * out - 1));
      this.places.setXYZ(k, u, Math.max(high, base), -v);
      const off = Math.max(Math.abs(u), Math.abs(v));
      this.shades.setW(k, Math.min(Math.max((GONE - off) / (GONE - EDGE), 0), 1) * (high < base ? 0 : 1));
    }
    this.places.needsUpdate = this.shades.needsUpdate = true;
  }
}
