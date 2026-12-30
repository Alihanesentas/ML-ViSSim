// Moving through the space of the surface: turning, zooming, flying and following, all without jerks.
import * as THREE from "three";
import { OrbitControls } from "../../vendor/OrbitControls.js";
import { calm } from "./page.js";

const NEAREST = 0.12, FURTHEST = 9;
const ROOM = 1.6; // how far from the middle the camera may look
const FLIGHT = 700; // milliseconds
const SPEED = 1.1; // of a flight by keys, in half widths of the surface per second
const CENTER = [0, 0.36, 0];
const PLACES = {
  whole: { from: [2.42, 4.42, 3.81], to: CENTER },
  w0: { from: [0, 0.75, 5.6], to: CENTER },
  w1: { from: [5.6, 0.75, 0], to: CENTER },
  above: { from: [0, 5.7, 0.004], to: [0, 0, 0] },
};
/** What a key does: to the right, up, and forward. */
const KEYS = { d: [1, 0, 0], a: [-1, 0, 0], e: [0, 1, 0], q: [0, -1, 0], w: [0, 0, 1], s: [0, 0, -1] };

/** How much of the way is left after `ms`, when `pace` ms bring it down to a third. */
export const left = (ms, pace) => (calm() ? 0 : Math.exp(-ms / pace));

const MOST_SMALLER = 1.4; // times that a picture may shrink to fit between the controls

export class Cameras {
  /** `ondraw` asks for a new picture, `under` tells where a point of the screen meets the surface. */
  constructor(canvas, { ondraw, under }) {
    Object.assign(this, { canvas, ondraw, under });
    this.space = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
    this.space.position.set(...PLACES.whole.from);
    this.map = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 50);
    this.map.position.set(0, 5, 0);
    this.map.up.set(0, 0, -1);
    this.turning = this.#controls(this.space, { minDistance: NEAREST, maxDistance: FURTHEST, maxPolarAngle: 1.62, zoomSpeed: 1.2 });
    this.turning.target.set(...CENTER);
    this.sliding = this.#controls(this.map, { enableRotate: false, minZoom: 0.7, maxZoom: 40 });
    this.sliding.mouseButtons.LEFT = THREE.MOUSE.PAN;
    this.sliding.touches.ONE = THREE.TOUCH.PAN;
    this.flat = false;
    this.zoom = 0; // how much of a turn of the wheel is still to come, as a logarithm
    this.pull = 0; // how fast it is coming, so that a zoom starts as softly as it ends
    this.held = new Set();
    this.speed = new THREE.Vector3();
    this.goal = null; // the ball that is followed
    canvas.addEventListener("wheel", (event) => this.#wheel(event), { capture: true, passive: false });
    canvas.addEventListener("pointerdown", () => { this.flight = null; });
    addEventListener("blur", () => this.held.clear());
  }

  #controls(camera, settings) {
    const controls = Object.assign(new OrbitControls(camera, this.canvas), { enableDamping: !calm(), dampingFactor: 0.07, screenSpacePanning: true, zoomToCursor: true, ...settings });
    controls.addEventListener("change", () => { if (!this.leader) this.ondraw(); });
    return controls;
  }

  get camera() { return this.flat ? this.map : this.space; }
  get controls() { return this.flat ? this.sliding : this.turning; }

  /** Change between space and map. The camera flies over the surface first, so that one keeps one's bearings. */
  setFlat(flat, then) {
    const change = () => {
      this.flat = flat;
      this.turning.enabled = !flat;
      this.sliding.enabled = flat;
      then();
    };
    if (flat === this.flat || this.leader) return change();
    if (flat) {
      this.back = { from: this.space.position.toArray(), to: this.turning.target.toArray() };
      this.sliding.target.set(0, 0, 0);
      this.map.position.set(0, 5, 0);
      this.map.zoom = 1;
      this.map.updateProjectionMatrix();
      return this.#fly(PLACES.above, change);
    }
    this.#put(PLACES.above);
    change();
    this.#fly(this.back ?? PLACES.whole);
  }

  /** Fly to a place: "whole", "w0", "w1", "above" or { from, to }. */
  visit(place) {
    if (!this.flat) return this.#fly(PLACES[place] ?? place);
    this.zoom = this.pull = 0;
    this.map.position.set(0, 5, 0);
    this.sliding.target.set(0, 0, 0);
    this.map.zoom = 1;
    this.map.updateProjectionMatrix();
    this.ondraw();
  }

  #put({ from, to }) {
    this.space.position.set(...from);
    this.turning.target.set(...to);
    this.space.lookAt(this.turning.target);
  }

  #fly(place, then) {
    this.zoom = this.pull = 0;
    this.flight?.then?.();
    if (calm()) {
      this.#put(place);
      then?.();
      return this.ondraw();
    }
    const target = this.turning.target.clone(), away = this.space.position.clone().sub(target);
    const goal = new THREE.Vector3(...place.to), end = new THREE.Vector3(...place.from).sub(goal);
    const begin = new THREE.Spherical().setFromVector3(away), last = new THREE.Spherical().setFromVector3(end);
    // Straight above, every direction is the same. Otherwise take the short way round.
    if (last.phi < 0.01) last.theta = 0;
    last.theta = begin.theta + Math.atan2(Math.sin(last.theta - begin.theta), Math.cos(last.theta - begin.theta));
    this.flight = { target, goal, begin, last, since: 0, then };
    this.ondraw();
  }

  /** A key was pressed or let go. Returns whether it means anything here. */
  press(key, down) {
    if (!(key in KEYS)) return false;
    if (down) this.held.add(key);
    else this.held.delete(key);
    if (down) this.flight = null;
    this.ondraw();
    return true;
  }

  #wheel(event) {
    event.preventDefault();
    event.stopImmediatePropagation();
    this.flight = null;
    // A mouse wheel counts in lines, a touch pad in pixels. Two fingers apart come as ctrl + wheel.
    const turn = event.deltaY * (event.deltaMode === 1 ? 24 : 1) * (event.ctrlKey ? 0.012 : 0.0018);
    this.zoom = Math.min(Math.max(this.zoom + turn, -2.5), 2.5);
    this.around = this.under(event);
    this.ondraw();
  }

  /** Look from where other cameras look, now and from now on. Null: move by itself again. */
  imitate(leader) {
    this.leader = leader;
    if (leader) Object.assign(this, { flight: null, zoom: 0, pull: 0 });
  }

  #copy({ space, turning, map, sliding }) {
    this.space.position.copy(space.position);
    this.turning.target.copy(turning.target);
    this.space.lookAt(turning.target);
    this.map.position.copy(map.position);
    this.sliding.target.copy(sliding.target);
    if (this.map.zoom === map.zoom) return;
    this.map.zoom = map.zoom;
    this.map.updateProjectionMatrix();
  }

  /** One frame. Returns whether the picture will go on changing by itself. */
  move(ms) {
    if (this.leader) {
      this.controls.update(); // lets an old turn of its own die away
      this.#copy(this.leader);
      return false;
    }
    if (this.flight) return this.#onward(ms);
    let going = this.controls.update();
    if (Math.abs(this.zoom) > 1e-3 || Math.abs(this.pull) > 1e-5) {
      const now = this.#zooming(ms);
      this.zoom -= now;
      this.#closer(Math.exp(now));
      going = true;
    }
    const wish = [...this.held].reduce((sum, key) => sum.add(new THREE.Vector3(...KEYS[key])), new THREE.Vector3());
    this.speed.lerp(wish, 1 - left(ms, 90));
    if (this.speed.length() > 1e-3 || wish.length()) {
      this.#walk(ms);
      going = true;
    }
    if (this.goal && !this.flat) {
      const step = this.goal().sub(this.turning.target).multiplyScalar(1 - left(ms, 180));
      if (step.length() > 1e-5) {
        this.#shift(step);
        going = true;
      }
    }
    return going;
  }

  /** How much of the zoom comes in this frame: like a mass on a spring that is damped just enough not to swing. */
  #zooming(ms) {
    if (calm()) return this.zoom;
    const fast = 1 / 85, fade = Math.exp(-fast * ms), rest = -this.zoom, speed = this.pull;
    const lead = speed + fast * rest, after = (rest + lead * ms) * fade;
    this.pull = (speed - fast * lead * ms) * fade;
    if (Math.abs(after) < 1e-3 && Math.abs(this.pull) < 1e-5) { this.pull = 0; return this.zoom; }
    return after - rest;
  }

  #onward(ms) {
    const { flight } = this, { target, goal, begin, last } = flight;
    flight.since = Math.min(flight.since + ms, FLIGHT);
    const part = flight.since / FLIGHT, at = part * part * part * (part * (6 * part - 15) + 10);
    const mix = (a, b) => a + (b - a) * at;
    this.turning.target.lerpVectors(target, goal, at);
    this.space.position.setFromSpherical(new THREE.Spherical(mix(begin.radius, last.radius), mix(begin.phi, last.phi), mix(begin.theta, last.theta))).add(this.turning.target);
    this.space.lookAt(this.turning.target);
    if (part === 1) {
      this.flight = null;
      flight.then?.();
    }
    return true;
  }

  /** Zoom by a factor, while the place under the pointer stays where it is. */
  #closer(factor) {
    if (this.flat) {
      const { map, sliding } = this, zoom = Math.min(Math.max(map.zoom / factor, sliding.minZoom), sliding.maxZoom);
      const kept = 1 - map.zoom / zoom, { x, z } = this.around ?? sliding.target;
      const step = new THREE.Vector3((x - map.position.x) * kept, 0, (z - map.position.z) * kept);
      map.position.add(step);
      sliding.target.add(step);
      map.zoom = zoom;
      map.updateProjectionMatrix();
      return;
    }
    const { target } = this.turning, distance = this.space.position.distanceTo(target);
    const real = Math.min(Math.max(distance * factor, NEAREST), FURTHEST) / distance;
    const around = (!this.goal && this.around) || target;
    for (const point of [this.space.position, target]) point.sub(around).multiplyScalar(real).add(around);
    // Far away, the whole surface comes back into the middle.
    if (real > 1) this.#shift(new THREE.Vector3(...CENTER).sub(target).multiplyScalar(Math.min(1, (real - 1) * 1.5)));
    this.#shift(new THREE.Vector3());
  }

  #walk(ms) {
    if (this.flat) {
      const step = new THREE.Vector3(this.speed.x, 0, -this.speed.z).multiplyScalar((SPEED * ms) / 1000 / this.map.zoom);
      this.map.position.add(step);
      this.sliding.target.add(step);
      return;
    }
    const ahead = this.turning.target.clone().sub(this.space.position).setY(0).normalize();
    const right = new THREE.Vector3(-ahead.z, 0, ahead.x);
    // Close up, the same speed would feel much faster.
    const pace = ((SPEED * ms) / 1000) * Math.min(Math.max(this.space.position.distanceTo(this.turning.target) / 4, 0.15), 1.5);
    const step = right.multiplyScalar(this.speed.x).addScaledVector(ahead, this.speed.z);
    step.y = this.speed.y;
    this.#shift(step.multiplyScalar(pace));
  }

  /** Move camera and target together, but never lose the surface. */
  #shift(step) {
    const { target } = this.turning, before = target.clone();
    target.add(step).clamp(new THREE.Vector3(-ROOM, -0.3, -ROOM), new THREE.Vector3(ROOM, ROOM, ROOM));
    this.space.position.add(target.clone().sub(before));
  }

  /**
   * raised: so many pixels the picture stands above the middle, where more is covered below than above
   * room: { top, bottom } of the free part, if known. Then the picture gets as small as it must, and stands in its middle.
   */
  resize(width, height, raised = 0, room = null) {
    this.space.aspect = width / height;
    // A narrow window sees less to the sides, so the camera opens up.
    this.space.fov = Math.min(32 * Math.max(1, 1.3 / this.space.aspect), 70);
    const half = (degrees) => Math.tan((degrees * Math.PI) / 360);
    // How many pixels the whole box with its numbers takes, and how far below the middle it hangs.
    const frame = (camera, tall, hangs) => {
      const small = room ? Math.min(Math.max(tall / Math.max(room.bottom - room.top, 1), 1), MOST_SMALLER) : 1;
      const up = room ? height / 2 + hangs / small - (room.top + room.bottom) / 2 : raised;
      camera.setViewOffset(width, height, ((1 - small) / 2) * width, ((1 - small) / 2) * height + up * small, small * width, small * height);
    };
    const share = height * (half(32) / half(this.space.fov));
    frame(this.space, 0.71 * share, 0.063 * share);
    frame(this.map, 1.07 * (height - 130), 0);
    this.space.updateProjectionMatrix();
    const unit = Math.min(width / 2.6, (height - 130) / 2.2);
    Object.assign(this.map, { left: -width / 2 / unit, right: width / 2 / unit, top: height / 2 / unit, bottom: -height / 2 / unit });
    this.map.updateProjectionMatrix();
  }
}
