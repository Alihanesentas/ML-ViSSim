// Completed runs are immutable. Weak keys let the browser release discarded runs.
const cache = new WeakMap();

function append(chart, name, step, point) {
  let line = chart.lines.get(name);
  if (!line) {
    line = { name, points: [] };
    chart.lines.set(name, line);
  }
  if (Number.isFinite(point)) line.points.push([step, point]);
}

export function seriesFor(frames) {
  const cached = cache.get(frames);
  if (cached) return cached;
  const charts = new Map();
  for (const {step, marks} of frames) {
    for (const title in marks) {
      if (!Object.hasOwn(marks, title)) continue;
      let chart = charts.get(title);
      if (!chart) {
        chart = {title, several:false, lines:new Map()};
        charts.set(title, chart);
      }
      const value = marks[title];
      if (value == null) continue;
      if (typeof value === "object") {
        chart.several = true;
        for (const name in value) {
          if (Object.hasOwn(value, name)) append(chart, name, step, value[name]);
        }
      } else append(chart, title, step, value);
    }
  }
  const result = Array.from(charts.values(), ({title, several, lines}) =>
    ({title, several, lines:[...lines.values()]}));
  cache.set(frames, result);
  return result;
}
