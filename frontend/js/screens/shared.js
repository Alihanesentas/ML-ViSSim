// Small things that several screens need.

/** The heights a chart of y goes over, with some room. */
export function heights(ys) {
  const low = ys.reduce((a, b) => Math.min(a, b), Infinity), high = ys.reduce((a, b) => Math.max(a, b), -Infinity), room = 0.06 * (high - low || 1);
  return [low - room, high + room];
}
