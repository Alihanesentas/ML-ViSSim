// Short words and thin lines over a 3D picture, drawn by the graphics card together with it. Every sign is painted once
// into one picture, and a frame only says where which piece of it goes. So hundreds of signs cost one call, and they can
// stand between two pixels, which lets them glide.
import * as THREE from "three";

const BASE = 12, WIDE = 1024, HIGH = 512; // the size a sign is painted for, and the picture that holds all signs
const MOST = 6000; // signs and lines in one frame
const EDGE = 1.8; // pixels of ground kept around a sign, so that it can be read over anything

export class Letters {
  /** family: the names of the fonts */
  constructor(family) {
    this.family = family;
    this.canvas = Object.assign(document.createElement("canvas"), { width: WIDE, height: HIGH });
    this.pen = this.canvas.getContext("2d", { willReadFrequently: true });
    this.sharp = 2 * Math.min(devicePixelRatio, 2);
    this.picture = new THREE.CanvasTexture(this.canvas);
    Object.assign(this.picture, { flipY: false, colorSpace: THREE.NoColorSpace, minFilter: THREE.LinearMipmapLinearFilter });
    const part = (name, size) => { this[name] = new THREE.InstancedBufferAttribute(new Float32Array(MOST * size), size).setUsage(THREE.DynamicDrawUsage); shape.setAttribute(name, this[name]); };
    const shape = new THREE.InstancedBufferGeometry();
    shape.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], 3));
    shape.setIndex([0, 1, 2, 0, 2, 3]);
    part("place", 4); // a corner, and the way along the lower edge
    part("tall", 2); // the way along the other edge
    part("from", 4); // the piece of the picture
    part("ink", 4);
    const material = new THREE.ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { signs: { value: this.picture }, room: { value: new THREE.Vector2(1, 1) }, stage: { value: new THREE.Color() } },
      vertexShader: `attribute vec4 place; attribute vec2 tall; attribute vec4 from; attribute vec4 ink; uniform vec2 room; varying vec2 vAt; varying vec4 vInk;
void main() {
  vec2 at = place.xy + position.x * place.zw + position.y * tall;
  vAt = from.xy + position.xy * from.zw; vInk = ink;
  gl_Position = vec4(2.0 * at.x / room.x - 1.0, 1.0 - 2.0 * at.y / room.y, 0.0, 1.0);
}`,
      // Red holds the sign itself, green the sign with the ground around it.
      fragmentShader: `uniform sampler2D signs; uniform vec3 stage; varying vec2 vAt; varying vec4 vInk;
void main() {
  vec4 seen = texture2D(signs, vAt);
  float sign = seen.r, all = max(sign, 0.42 * seen.g);
  gl_FragColor = vec4(mix(stage, vInk.rgb, all > 0.0 ? sign / all : 0.0), all * vInk.a);
}`,
    });
    this.mesh = new THREE.Mesh(shape, material);
    this.mesh.frustumCulled = false;
    this.scene = new THREE.Scene();
    this.scene.add(this.mesh);
    this.camera = new THREE.Camera();
    this.#empty();
    // The first signs may be asked for before their font is there.
    document.fonts?.ready.then(() => { this.#empty(); this.onfont?.(); });
  }

  #empty() {
    const { pen } = this;
    this.known = new Map();
    this.count = 0;
    pen.globalCompositeOperation = "source-over";
    pen.fillStyle = "#000";
    pen.fillRect(0, 0, WIDE, HIGH);
    pen.fillStyle = "#f00";
    pen.fillRect(0, 0, 8, 8); // for lines
    Object.assign(this, { x: 12, y: 0, row: 0 });
    this.picture.needsUpdate = true;
  }

  /** A sign, painted when it is asked for the first time. */
  #sign(letter) {
    const known = this.known.get(letter);
    if (known) return known;
    const { pen, sharp } = this, around = Math.ceil((EDGE + 1) * sharp), size = BASE * sharp;
    pen.font = `500 ${size}px ${this.family}`;
    const step = pen.measureText(letter).width, width = Math.ceil(step + 2 * around), height = Math.ceil(1.5 * size + 2 * around);
    if (this.x + width > WIDE) Object.assign(this, { x: 0, y: this.y + this.row + 2, row: 0 });
    const { x, y } = this;
    this.x += width + 2;
    this.row = Math.max(this.row, height);
    Object.assign(pen, { textBaseline: "middle", textAlign: "left", lineJoin: "round", lineWidth: 2 * EDGE * sharp, strokeStyle: "#0f0", fillStyle: "#0f0" });
    pen.globalCompositeOperation = "lighter";
    const at = [x + around, y + height / 2];
    pen.strokeText(letter, ...at);
    pen.fillText(letter, ...at);
    pen.fillStyle = "#f00";
    pen.fillText(letter, ...at);
    const sign = { step: step / size, wide: width / size, high: height / size, before: around / size, from: [x / WIDE, y / HIGH, width / WIDE, height / HIGH] };
    this.known.set(letter, sign);
    this.picture.needsUpdate = true;
    return sign;
  }

  measure(text, size) {
    let wide = 0;
    for (const letter of text) wide += this.#sign(letter).step;
    return wide * size;
  }

  begin() { this.count = 0; }

  /** Writes from the left, in pixels. color: three numbers up to 255 */
  text(text, x, middle, size, color, strong) {
    for (const letter of text) {
      const { step, wide, high, before, from } = this.#sign(letter);
      if (letter !== " ") this.#put(x - before * size, middle - (high * size) / 2, wide * size, 0, 0, high * size, from, color, strong);
      x += step * size;
    }
  }

  line(x, y, toX, toY, width, color, strong) {
    const long = Math.hypot(toX - x, toY - y) || 1, a = ((toX - x) * width) / long, b = ((toY - y) * width) / long;
    this.#put(x + b / 2, y - a / 2, toX - x, toY - y, -b, a, [3 / WIDE, 3 / HIGH, 1 / WIDE, 1 / HIGH], color, strong);
  }

  #put(x, y, alongX, alongY, downX, downY, from, [r, g, b], strong) {
    if (this.count >= MOST) return;
    const k = this.count++;
    this.place.array.set([x, y, alongX, alongY], 4 * k);
    this.tall.array.set([downX, downY], 2 * k);
    this.from.array.set(from, 4 * k);
    this.ink.array.set([r / 255, g / 255, b / 255, strong], 4 * k);
  }

  /** Lays everything since begin() over what the renderer has drawn. */
  draw(renderer, width, height, stage) {
    if (!this.count) return;
    for (const [name, size] of [["place", 4], ["tall", 2], ["from", 4], ["ink", 4]]) {
      this[name].clearUpdateRanges();
      this[name].addUpdateRange(0, size * this.count);
      this[name].needsUpdate = true;
    }
    this.mesh.geometry.instanceCount = this.count;
    const { uniforms } = this.mesh.material;
    uniforms.room.value.set(width, height);
    uniforms.stage.value.setRGB(...stage.map((c) => c / 255), THREE.LinearSRGBColorSpace);
    const { autoClear } = renderer;
    renderer.autoClear = false;
    renderer.render(this.scene, this.camera);
    renderer.autoClear = autoClear;
  }
}
