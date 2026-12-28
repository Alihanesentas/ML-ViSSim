// A solution that was calculated on a grid, between its places as well.

/** Gives the values of a table for lists of columns, like a program of formula.js. */
export function between({ axes, values }) {
  const steps = axes.map((_, k) => axes.slice(k + 1).reduce((size, axis) => size * axis.values.length, 1));
  return (given, count) => Float64Array.from({ length: count }, (_, i) => {
    let corners = [[0, 1]];
    axes.forEach(({ name, values: places }, k) => {
      const x = typeof given[name] === "number" ? given[name] : given[name][i], last = places.length - 1;
      const at = Math.min(last, Math.max(0, ((x - places[0]) / (places[last] - places[0])) * last)), low = Math.min(last - 1, Math.floor(at)), part = at - low;
      corners = corners.flatMap(([place, weight]) => [[place + low * steps[k], weight * (1 - part)], [place + (low + 1) * steps[k], weight * part]]);
    });
    return corners.reduce((sum, [place, weight]) => sum + (weight ? weight * values[place] : 0), 0);
  });
}
