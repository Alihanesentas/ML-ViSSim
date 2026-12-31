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

/**
 * How good answers are. With numbers it is R², the share of the ups and downs of y that is explained: 1 - left / all.
 * With two classes it is the share that is right, if everything above one half counts as a 1.
 */
export function goodness(ys, said, classes) {
  if (classes) return { share: ys.reduce((sum, v, i) => sum + ((said[i] > 0.5) === (v === 1) ? 1 : 0), 0) / ys.length };
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length, left = ys.reduce((sum, v, i) => sum + (v - said[i]) ** 2, 0), all = ys.reduce((sum, v) => sum + (v - mean) ** 2, 0);
  return { left, all, share: 1 - left / all };
}

/** The same in words. */
export const goodnessOf = (share, classes) => (classes ? `${(100 * share).toFixed(1)} % right` : `R² ${share < -9 ? "far below 0" : (Math.round(100 * share) / 100 || 0).toFixed(2).replace("-", "−")}`);

/** Where the rows lie in two dimensions. One column needs no projection: its rows are drawn as y over x. */
export async function placesOf(desk, table, kind) {
  if (table.own.length > 1) return desk.ask("map_rows", { kind });
  const xs = table.columns[table.own[0]];
  return { places: table.y.map((y, i) => [xs[i], y]), names: [table.own[0], "y"] };
}

/** The first rows as the backend has sent them. */
export const firstOf = (list, some) => (list.length > some.length ? list.slice(0, some.length) : list);
