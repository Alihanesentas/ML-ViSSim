// How a surface is lit. Its colours say how high a place is, and light and shadow say how it bends. Both shadows are worked
// out from the heights themselves: how much of the sky a place sees, and whether a hill stands between it and the sun.
import * as THREE from "three";

/** Where the sun stands: high on the left, a little behind the surface, so that its slopes towards the viewer differ. */
export const SUN = new THREE.Vector3(-2.3, 2.7, -0.5).normalize();
const AROUND = 12; // directions in which a place looks for the horizon
const OUT = [1, 2, 3, 5, 8, 12, 18, 26, 38]; // so many hundredths of the width away
const SOFT = 0.12; // how soft the edge of a shadow is

/**
 * For every place of a square of heights, row by row: how much of the sky it sees and how much of the sun, both from 0 to 1.
 * The square is two units wide, and its first row is the nearest one.
 */
export function daylight(heights) {
  const n = heights.length, cell = 2 / (n - 1), flat = Float32Array.from(heights.flat()), out = new Float32Array(2 * n * n);
  const looks = [];
  for (let k = 0; k < AROUND; k++) {
    const turn = (2 * Math.PI * k) / AROUND, way = [];
    for (const part of OUT) {
      const far = (part / 100) * (n - 1), di = Math.round(far * Math.sin(turn)), dj = Math.round(far * Math.cos(turn));
      if ((di || dj) && !way.some(([i, j]) => i === di && j === dj)) way.push([di, dj, 1 / (cell * Math.hypot(di, dj))]);
    }
    looks.push(way);
  }
  // Along the ground towards the sun: how a step changes the row and the column, and how much higher the ray is then.
  const long = Math.hypot(SUN.x, SUN.z), ahead = [-SUN.z / long, SUN.x / long], rise = (SUN.y / long) * cell;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const at = i * n + j, here = flat[at];
      let seen = 0, sun = 1;
      for (const way of looks) {
        let steep = 0;
        for (const [di, dj, near] of way) {
          const a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= n || b >= n) break;
          steep = Math.max(steep, (flat[a * n + b] - here) * near);
        }
        seen += 1 - steep / Math.sqrt(1 + steep * steep);
      }
      for (let step = 1.5; step < n; step += 1.5) {
        const a = i + step * ahead[0], b = j + step * ahead[1], ray = here + step * rise;
        if (a < 0 || b < 0 || a > n - 1 || b > n - 1 || ray > 1.2) break;
        const row = Math.min(Math.floor(a), n - 2), column = Math.min(Math.floor(b), n - 2), s = a - row, t = b - column, k = row * n + column;
        const ground = (1 - s) * ((1 - t) * flat[k] + t * flat[k + 1]) + s * ((1 - t) * flat[k + n] + t * flat[k + n + 1]);
        sun = Math.min(sun, 0.5 + (ray - ground) / (SOFT * step * cell));
        if (sun <= 0) { sun = 0; break; }
      }
      out[2 * at] = seen / AROUND;
      out[2 * at + 1] = sun;
    }
  }
  return out;
}

/** Light on a slope, for any shader. A flat place in full light keeps its colour as it is. */
export const LIGHT = `
  const vec3 SUN = vec3(${SUN.toArray().map((part) => part.toFixed(4)).join(", ")});
  float lightOn(vec3 up, vec2 day) {
    float sky = (0.34 + 0.16 * up.y) * mix(0.35, 1.0, day.x);
    return sky + 0.5 * max(dot(up, SUN), 0.0) / SUN.y * day.y;
  }
  // The soft shine of a surface that is not quite dull.
  float shineOn(vec3 up, vec3 eye, vec2 day) { return pow(max(dot(up, normalize(SUN + eye)), 0.0), 22.0) * day.y; }`;

/**
 * The paint of a surface whose colour is its height, with lines that join places of the same height.
 * shades: the colours from the lowest to the highest place, tall: the full height, levels: how many lines,
 * calm: a white line is fainter where the paint is dark, or a valley would be the loudest part of the picture
 */
export function relief({ shades, tall, levels, line, strength, opacity, relief: much, calm = false }) {
  const colors = new Uint16Array(shades.length / 3 * 4);
  for (let k = 0; k < shades.length / 3; k++) colors.set([0, 1, 2].map((c) => THREE.DataUtils.toHalfFloat(shades[3 * k + c])).concat(THREE.DataUtils.toHalfFloat(1)), 4 * k);
  const map = new THREE.DataTexture(colors, shades.length / 3, 1, THREE.RGBAFormat, THREE.HalfFloatType);
  Object.assign(map, { magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, needsUpdate: true });
  const material = new THREE.ShaderMaterial({
    uniforms: { map: { value: map }, tall: { value: tall }, levels: { value: levels }, line: { value: line }, strength: { value: strength }, opacity: { value: opacity }, relief: { value: much }, calm: { value: Number(calm) } },
    side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
    vertexShader: `attribute vec2 day; varying vec2 vDay; varying vec3 vUp; varying vec3 vAt;
      void main() { vDay = day; vUp = normal; vAt = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform sampler2D map; uniform vec3 line; uniform float tall, levels, strength, opacity, relief, calm;
      varying vec2 vDay; varying vec3 vUp; varying vec3 vAt;
      ${LIGHT}
      void main() {
        float part = vAt.y / tall;
        vec3 up = normalize(vUp), eye = normalize(isOrthographic ? vec3(0.0, 1.0, 0.0) : cameraPosition - vAt);
        vec3 paint = texture2D(map, vec2((clamp(part, 0.0, 1.0) * 255.0 + 0.5) / 256.0, 0.5)).rgb;
        paint *= mix(1.0, lightOn(up, vDay), relief);
        // A line is as wide on a steep wall as on a flat floor. Where a floor is so flat that it would become a field, it ends.
        float at = part * levels, wide = fwidth(at), off = abs(fract(at - 0.5) - 0.5), which = floor(at + 0.5);
        float drawn = (1.0 - smoothstep(0.1, 0.95, off / max(wide, 1e-6))) * step(0.5, which) * smoothstep(0.0005, 0.003, wide) * (1.0 - smoothstep(0.35, 0.9, wide));
        drawn *= mix(1.0, mix(1.0, smoothstep(0.0, 0.45, dot(paint, vec3(0.2126, 0.7152, 0.0722))), step(0.5, line.g)), calm);
        paint = mix(paint, line, drawn * strength * (mod(which, 4.0) < 0.5 ? 1.4 : 1.0));
        paint += relief * (0.07 * shineOn(up, eye, vDay) + 0.22 * paint * pow(1.0 - abs(dot(up, eye)), 3.0));
        gl_FragColor = vec4(paint, opacity);
        #include <colorspace_fragment>
      }`,
  });
  material.addEventListener("dispose", () => map.dispose());
  return material;
}

/** Once this is drawn, nothing before it hides what comes after: a surface covers its own folds, but not the points and paths on it. */
export function seeThrough(last) {
  last.onAfterRender = (renderer) => {
    renderer.state.buffers.depth.setMask(true);
    renderer.clearDepth();
  };
}

const WIDE = 1.35, SIDE = 72; // of the floor that catches the shadow, and how many points it has

/**
 * What a surface leaves on the floor below it: a shadow with a soft edge, tinted by the colours above it.
 * colorAt(u, v): the colour over a place, both from -1 to 1. dark: the colour of the shadow. tint, much: from 0 to 1
 */
export function shadowOf(colorAt, dark, tint, much) {
  let cover = new Float32Array(SIDE * SIDE);
  const place = (k) => WIDE * ((2 * (k + 0.5)) / SIDE - 1), pixels = new Uint8Array(4 * SIDE * SIDE);
  // The sun pushes the shadow a little to the right.
  for (let i = 0; i < SIDE; i++) for (let j = 0; j < SIDE; j++) cover[i * SIDE + j] = Math.abs(place(j) - 0.05) < 0.97 && Math.abs(place(i)) < 0.97 ? 1 : 0;
  for (const step of [1, SIDE, 1, SIDE]) {
    const from = cover, reach = 5;
    cover = from.map((_, at) => {
      let sum = 0;
      for (let k = -reach; k <= reach; k++) sum += from[at + k * step] ?? 0;
      return sum / (2 * reach + 1);
    });
  }
  const color = new THREE.Color();
  for (let i = 0; i < SIDE; i++) {
    for (let j = 0; j < SIDE; j++) {
      const within = (part) => Math.min(Math.max(part, -1), 1), at = 4 * (i * SIDE + j);
      color.setRGB(...colorAt(within(place(j)), within(place(i)))).lerp(dark, 1 - tint).convertLinearToSRGB();
      pixels.set([color.r, color.g, color.b, much * cover[i * SIDE + j]].map((part) => Math.round(255 * part)), at);
    }
  }
  const map = new THREE.DataTexture(pixels, SIDE, SIDE);
  Object.assign(map, { colorSpace: THREE.SRGBColorSpace, magFilter: THREE.LinearFilter, minFilter: THREE.LinearFilter, needsUpdate: true });
  const material = new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false, side: THREE.DoubleSide });
  material.addEventListener("dispose", () => map.dispose());
  // The first row of the picture is the nearest one, as with the heights.
  return new THREE.Mesh(new THREE.PlaneGeometry(2 * WIDE, 2 * WIDE).rotateX(-Math.PI / 2), material);
}

/** A smooth ball under a broad lamp. Its own colour stays the strongest, because it says whose it is. */
export function polished(color) {
  return new THREE.ShaderMaterial({
    transparent: true, uniforms: { color: { value: new THREE.Color(color) } },
    vertexShader: `varying vec3 vUp; varying vec3 vEye;
      void main() { vec4 at = modelViewMatrix * vec4(position, 1.0); vUp = normalMatrix * normal; vEye = projectionMatrix[3][3] > 0.5 ? vec3(0.0, 0.0, 1.0) : -at.xyz; gl_Position = projectionMatrix * at; }`,
    // The lamp stands beside the viewer, so that the ball looks the same from every side.
    fragmentShader: `uniform vec3 color; varying vec3 vUp; varying vec3 vEye;
      void main() {
        vec3 up = normalize(vUp), eye = normalize(vEye), back = reflect(-eye, up), sun = normalize(vec3(-0.5, 0.75, 0.55));
        float lit = 0.5 + 0.5 * dot(up, sun), edge = pow(1.0 - max(dot(up, eye), 0.0), 3.0);
        float lamp = smoothstep(0.86, 0.95, dot(back, sun));
        vec3 paint = color * (0.34 + 0.72 * lit * lit) + color * edge * 0.3 + vec3(0.75 * lamp + 0.1 * smoothstep(0.2, 1.0, back.y) * edge);
        gl_FragColor = vec4(paint, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}
