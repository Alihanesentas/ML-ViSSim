// The displayed x values may be fractional, irregular or missing in some series.
export function samples(lines) {
  const byX = new Map();
  for (const {name, color, points} of lines) {
    for (const point of points) {
      const [x,y] = point;
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (!byX.has(x)) byX.set(x, []);
      byX.get(x).push({name,color,point});
    }
  }
  const xs = [...byX.keys()].sort((a,b)=>a-b);
  return value => {
    let lo=0, hi=xs.length;
    while (lo < hi) {
      const mid = (lo+hi) >>> 1;
      if (xs[mid] < value) lo=mid+1;
      else hi=mid;
    }
    const at = lo && (lo === xs.length || value-xs[lo-1] <= xs[lo]-value) ? xs[lo-1] : xs[lo];
    return {at, rows:byX.get(at) ?? []};
  };
}
