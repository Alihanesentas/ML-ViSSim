// Small things that several screens need.

/** The heights a chart of y goes over, with some room. */
export function heights(ys) {
  const low = ys.reduce((a, b) => Math.min(a, b), Infinity), high = ys.reduce((a, b) => Math.max(a, b), -Infinity), room = 0.06 * (high - low || 1);
  return [low - room, high + room];
}

const known = new WeakMap();

/** The middle and the width of every column of the table itself. Whatever compares columns first takes both away, as the backend does. */
export function widths(table) {
  if (!known.has(table)) known.set(table, Object.fromEntries(table.own.map((name) => [name, table.columns[name]]).map(([name, xs]) => {
    const middle = xs.reduce((a, b) => a + b, 0) / xs.length, wide = Math.sqrt(xs.reduce((sum, v) => sum + (v - middle) ** 2, 0) / xs.length);
    return [name, { middle, wide: wide || 1 }];
  })));
  return known.get(table);
}

/** One row in these units. */
export const evenRow = (table, row) => Object.entries(widths(table)).map(([name, { middle, wide }]) => [name, (table.columns[name][row] - middle) / wide]);
