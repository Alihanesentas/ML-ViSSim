// What somebody does to a picture besides turning it: a thing in it is taken and moved, a free place is clicked, or something is pointed at.
// A finger that strokes sideways goes on turning the slides. It takes a thing by moving up or down, or by resting on it for a moment.
const REST = 170, TREMBLE = 7;

/**
 * grab(x, y, far): the thing at a place of the frame, no further away than that many pixels, or null
 * move(thing, x, y), drop(thing): what happens to it. click(x, y): a free place. point(x, y): where the mouse is, or nothing when it has gone.
 * Each only where the picture has it
 */
export function hands(host, { grab = () => null, move, drop, click, point }) {
  let held = null;
  const at = ({ clientX, clientY }) => { const { left, top } = host.getBoundingClientRect(); return [clientX - left, clientY - top]; };
  const take = () => { held.moving = true; host.dataset.held = ""; point?.(); };
  const leave = () => { clearTimeout(held?.waits); held = null; delete host.dataset.held; };
  const stop = () => { const { moving, thing } = held; leave(); if (moving) drop?.(thing); };
  // This comes before the picture is turned, see view.js.
  host.addEventListener("pointerdown", (event) => {
    if (held) { if (!event.isPrimary) stop(); return; } // a second finger turns the picture
    if (event.button || event.shiftKey || !event.isPrimary) return;
    const finger = event.pointerType === "touch", [x, y] = at(event), thing = grab(x, y, finger ? 28 : 12);
    held = { id: event.pointerId, thing, x, y, since: event.timeStamp, finger };
    if (thing === null) return;
    if (finger) held.waits = setTimeout(take, REST);
    else { event.stopPropagation(); event.stopImmediatePropagation(); event.preventDefault(); host.setPointerCapture(event.pointerId); }
  }, true);
  host.addEventListener("pointermove", (event) => {
    const [x, y] = at(event), mouse = event.pointerType !== "touch";
    if (!held) {
      if (mouse) { host.toggleAttribute("data-over", grab(x, y, 12) !== null); if (!event.buttons) point?.(x, y); }
      return;
    }
    if (event.pointerId !== held.id) return;
    const right = Math.abs(x - held.x), down = Math.abs(y - held.y);
    if (!held.far && Math.hypot(right, down) > (held.finger ? TREMBLE : 3)) {
      held.far = true;
      if (mouse) point?.();
      if (held.thing !== null && !held.moving) { clearTimeout(held.waits); if (mouse || down > right) take(); else held.thing = null; }
    }
    if (held.moving) move(held.thing, x, y);
  });
  host.addEventListener("pointerup", (event) => {
    if (event.pointerId !== held?.id) return;
    const { moving, far, x, y, since } = held, short = !moving && !far && event.timeStamp - since < 500;
    stop();
    if (short) click?.(x, y);
  });
  host.addEventListener("pointercancel", (event) => { if (event.pointerId === held?.id) stop(); });
  host.addEventListener("pointerleave", (event) => { if (event.pointerType !== "touch") point?.(); });
  // Once a finger has something, the slides stay.
  host.addEventListener("touchmove", (event) => { if (held?.moving && event.cancelable) event.preventDefault(); }, { passive: false });
}

/** The thing nearest to a place, if it is near enough: its number in a list of places in pixels, or null. */
export function nearestTo(places, x, y, far) {
  let best = null, least = far * far;
  places.forEach(([a, b], k) => { const off = (a - x) ** 2 + (b - y) ** 2; if (off < least) [best, least] = [k, off]; });
  return best;
}

/** The pair of numbers that is seen at a place of the frame, at a height of the picture. `at` is that of spaceOf or axes in picture.js. */
export function placeOf(at, x, y, height = 0) {
  const [ox, oy] = at(0, 0, height), [ax, ay] = at(1, 0, height), [bx, by] = at(0, 1, height), [a, b, c, d] = [ax - ox, bx - ox, ay - oy, by - oy], whole = a * d - b * c;
  // Seen exactly from the side, a plane is a line.
  if (Math.abs(whole) < 0.02 * (Math.hypot(a, c) * Math.hypot(b, d) || 1)) return null;
  return [(d * (x - ox) - b * (y - oy)) / whole, (a * (y - oy) - c * (x - ox)) / whole];
}
/** The same on a hilly field: the place of it that is seen there, in front of all others. */
export function hillOf(at, x, y, heightOf) {
  for (let height = 1; height >= 0; height -= 1 / 80) { const place = placeOf(at, x, y, height); if (place && heightOf(...place) >= height) return place; }
  return placeOf(at, x, y, 0);
}
