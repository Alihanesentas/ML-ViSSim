const DRAWN = 40;

/** A curve drawn by hand replaces what was there before, at the places it goes over. */
export function bendCurve(added, path, box, limits) {
  const [left, , right] = box, [low, high] = limits;
  const wide = (right - left) / DRAWN, spot = ([x]) => Math.min(Math.max(Math.round((x - left) / wide), 0), DRAWN);
  const kept = new Map(added.map((one) => [spot(one), one[1]]));
  let before = null;
  for (const one of path) {
    const now = spot(one), y = Math.min(Math.max(one[1], low), high);
    // A quick hand leaves gaps, which are filled with a straight line.
    const [from, height] = before ?? [now, y];
    kept.set(now, y);
    for (let k = 1; k < Math.abs(now - from); k++) kept.set(from + Math.sign(now - from) * k, height + ((y - height) * k) / Math.abs(now - from));
    before = [now, y];
  }
  return [...kept].sort(([a], [b]) => a - b).map(([k, y]) => [left + k * wide, y].map((v) => Number(v.toFixed(3))));
}
