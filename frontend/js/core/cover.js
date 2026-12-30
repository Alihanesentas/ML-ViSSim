// The switches, buttons and tables that lie over a picture: where it has free room, and which words of it they would hide.

const PARTS = "#view, #about-cut, #places, #stages, #player, #depth-scale, #company .keys-of, #company ul";
const SOFT = 14; // pixels in which a word fades that comes near to a control

/** The boxes that lie over a canvas, in its own pixels. */
export function coversOf(canvas) {
  const own = canvas.getBoundingClientRect();
  return [...(canvas.closest("#stage")?.querySelectorAll(PARTS) ?? [])].map((part) => {
    const { left, right, top, bottom } = part.getBoundingClientRect();
    return { id: part.id, left: left - own.left, right: right - own.left, top: top - own.top, bottom: bottom - own.top };
  }).filter(({ left, right, top, bottom }) => right > left && bottom > top && left < own.width && top < own.height && right > 0 && bottom > 0);
}

/** How much of the height is left between what lies above and below. Null where nothing does. */
export function roomOf(covers, width, height) {
  // What only stands at a side leaves the middle free.
  const across = covers.filter(({ left, right }) => right - left > width / 2), above = across.filter(({ bottom }) => bottom < height / 2), below = across.filter(({ top }) => top > height / 2);
  if (!above.length || !below.length) return null;
  return { top: Math.max(...above.map(({ bottom }) => bottom)), bottom: Math.min(...below.map(({ top }) => top)) };
}

/** How strong a word at this place may be: 0 on a control, 1 away from all of them. */
export function clearOf(covers, x, y, wide = 16, high = 9) {
  const far = covers.map(({ left, right, top, bottom }) => Math.max(left - x - wide, x - wide - right, top - y - high, y - high - bottom));
  return Math.min(Math.max(Math.min(...far, SOFT) / SOFT, 0), 1);
}
