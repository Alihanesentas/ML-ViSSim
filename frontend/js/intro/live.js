// The methods of the slides, calculated here as soon as somebody changes what they are given. The steps are those of the backend:
// backend/tests/browser/test_intro_live.py compares them.

/** The same chances every time, from 0 to 1. */
export function chances(seed = 1) {
  let at = seed >>> 0;
  return () => {
    at = (at + 0x6d2b79f5) >>> 0;
    let v = Math.imul(at ^ (at >>> 15), 1 | at);
    v = (v + Math.imul(v ^ (v >>> 7), 61 | v)) ^ v;
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  };
}

/** Adam: moves the weights w by one step against a slope. */
export function adam(rate, count) {
  const mean = new Float64Array(count), size = new Float64Array(count);
  let step = 0;
  return (w, slope) => {
    step++;
    const a = 1 - 0.9 ** step, b = 1 - 0.999 ** step;
    for (let k = 0; k < count; k++) {
      mean[k] = 0.9 * mean[k] + 0.1 * slope[k];
      size[k] = 0.999 * size[k] + 0.001 * slope[k] ** 2;
      w[k] -= (rate * mean[k]) / a / (Math.sqrt(size[k] / b) + 1e-8);
    }
  };
}

// ---- A formula with weights

/** What the prediction at x changes with each weight. */
const SLOPES = {
  sine: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x)],
  shifted: ([a, b], x) => [Math.sin(b * x), a * x * Math.cos(b * x), 1],
  line: (w, x) => [x, 1],
};
export const costOf = (rows, predict, w) => rows.reduce((sum, [x, y]) => sum + (predict(w, x) - y) ** 2 / 2, 0) / rows.length;
export function slopeOf(rows, name, predict, w) {
  const slope = w.map(() => 0);
  for (const [x, y] of rows) { const off = (predict(w, x) - y) / rows.length; SLOPES[name](w, x).forEach((v, k) => { slope[k] += off * v; }); }
  return slope;
}

/** Adam from a place on: { path, cost, slope }, with the place itself first. */
export function descend(rows, name, predict, from, steps, rate = 0.05) {
  const w = [...from], move = adam(rate, w.length), path = [], cost = [], slope = [];
  for (let k = 0; k <= steps; k++) {
    if (k) move(w, slope.at(-1));
    path.push([...w]); cost.push(costOf(rows, predict, w)); slope.push(slopeOf(rows, name, predict, w));
  }
  return { path, cost, slope };
}

/** A particle swarm that begins around a place: { path of the best place, cost, slope, birds: where all are after every step }. */
export function swarm(rows, name, predict, from, steps, { count = 12, reach = 2, inertia = 0.72, pull = 1.5, seed = 1 } = {}) {
  const rnd = chances(seed), cost = (w) => costOf(rows, predict, w), anywhere = (far) => far * (2 * rnd() - 1);
  let birds = Array.from({ length: count }, (_, n) => from.map((v) => (n ? v + anywhere(reach) : v)));
  const ways = birds.map((one) => one.map(() => anywhere(0.3 * reach))), best = birds.map((one) => [...one]), lowest = best.map(cost), all = [[...from]], places = [birds.map((one) => one.map(() => NaN))];
  for (let step = 0; step < steps; step++) {
    const leader = [...best[lowest.indexOf(Math.min(...lowest))]];
    birds = birds.map((one, n) => one.map((v, k) => v + (ways[n][k] = inertia * ways[n][k] + pull * rnd() * (best[n][k] - v) + pull * rnd() * (leader[k] - v))));
    birds.forEach((one, n) => { const now = cost(one); if (now < lowest[n]) { lowest[n] = now; best[n] = [...one]; } });
    all.push([...best[lowest.indexOf(Math.min(...lowest))]]);
    places.push(birds);
  }
  return { path: all, cost: all.map(cost), slope: all.map((w) => slopeOf(rows, name, predict, w)), places };
}

// ---- A network with tanh that tells two classes apart

/** One pass over all points in groups of 32, as in the backend: cross-entropy, backpropagation, Adam. Changes the weights w. */
export function learner(sizes, x, y, w, rate = 0.01, batch = 32) {
  const move = adam(rate, w.length), rnd = chances(3), slope = new Float64Array(w.length), order = x.map((_, n) => n), layers = [];
  let at = 0;
  for (let k = 1; k < sizes.length; k++) { layers.push({ into: sizes[k - 1], out: sizes[k], from: at, shifts: at + sizes[k - 1] * sizes[k] }); at += (sizes[k - 1] + 1) * sizes[k]; }
  const given = sizes.map((n) => new Float64Array(n)), pulls = sizes.map((n) => new Float64Array(n)), end = layers.length;
  return () => {
    for (let n = order.length - 1; n > 0; n--) { const m = Math.floor(rnd() * (n + 1)); [order[n], order[m]] = [order[m], order[n]]; }
    for (let begin = 0; begin < order.length; begin += batch) {
      const some = order.slice(begin, begin + batch);
      slope.fill(0);
      for (const n of some) {
        given[0].set(x[n]);
        layers.forEach(({ into, out, from, shifts }, l) => {
          for (let j = 0; j < out; j++) { let sum = w[shifts + j]; for (let i = 0; i < into; i++) sum += given[l][i] * w[from + i * out + j]; given[l + 1][j] = l === end - 1 ? sum : Math.tanh(sum); }
        });
        pulls[end][0] = (1 / (1 + Math.exp(-given[end][0])) - y[n]) / some.length;
        for (let l = end - 1; l >= 0; l--) {
          const { into, out, from, shifts } = layers[l];
          pulls[l].fill(0);
          for (let j = 0; j < out; j++) {
            const pull = pulls[l + 1][j];
            slope[shifts + j] += pull;
            for (let i = 0; i < into; i++) { slope[from + i * out + j] += pull * given[l][i]; pulls[l][i] += pull * w[from + i * out + j]; }
          }
          if (l) for (let i = 0; i < into; i++) pulls[l][i] *= 1 - given[l][i] ** 2;
        }
      }
      move(w, slope);
    }
  };
}

// ---- Groups of points

/** Where the centres go next: to the middle of the points that are nearest to them. */
export function centresOf(points, centres, nearest) {
  const sums = centres.map(() => [0, 0, 0]);
  for (const [x, y] of points) { const one = sums[nearest(centres, x, y)]; one[0] += x; one[1] += y; one[2]++; }
  return sums.map(([x, y, count], k) => (count ? [x / count, y / count] : centres[k]));
}

/** One step of expectation and maximization for Gaussians of any shape. */
export function gaussiansOf(points, { centres, spreads, shares }, narrowest = 1e-3) {
  const shapes = spreads.map(([[a, b], [, c]], k) => { const det = a * c - b * b; return { a: a / det, b: b / det, c: c / det, lead: shares[k] / Math.sqrt(det) }; });
  const sums = centres.map(() => [0, 0, 0, 0, 0, 0]);
  for (const [x, y] of points) {
    const much = shapes.map(({ a, b, c, lead }, k) => { const u = x - centres[k][0], v = y - centres[k][1]; return lead * Math.exp(-(c * u * u - 2 * b * u * v + a * v * v) / 2); }), whole = much.reduce((p, q) => p + q, 0) || 1;
    much.forEach((v, k) => { const part = v / whole, one = sums[k]; one[0] += part; one[1] += part * x; one[2] += part * y; one[3] += part * x * x; one[4] += part * x * y; one[5] += part * y * y; });
  }
  const found = sums.map(([n, x, y, xx, xy, yy], k) => {
    if (n < 1e-6) return [centres[k], spreads[k]];
    const [mx, my] = [x / n, y / n], b = xy / n - mx * my;
    return [[mx, my], [[Math.max(xx / n - mx * mx, narrowest), b], [b, Math.max(yy / n - my * my, narrowest)]]];
  });
  return { centres: found.map(([one]) => one), spreads: found.map(([, one]) => one), shares: sums.map(([n]) => n / points.length) };
}

/** DBSCAN. events: [point, group] in the order in which they are found, and -1 for a point with too few neighbours */
export function groupsOf(points, near, enough) {
  const close = points.map(([x, y]) => points.flatMap(([a, b], n) => ((a - x) ** 2 + (b - y) ** 2 <= near * near ? [n] : []))), found = points.map(() => -1), events = [];
  let groups = 0;
  points.forEach((_, first) => {
    if (found[first] >= 0) return;
    if (close[first].length < enough) return void events.push([first, -1]);
    const waiting = [first];
    found[first] = groups;
    events.push([first, groups]);
    for (const at of waiting) for (const n of close[at]) if (found[n] < 0) { found[n] = groups; events.push([n, groups]); if (close[n].length >= enough) waiting.push(n); }
    groups++;
  });
  return { near, enough, events, groups };
}

// ---- A damped spring, u'' + 0.6 u' + 4 u = 0 with u(0) = 1 and u'(0) = 0, as a network with one layer of tanh

/** What the network says at a time. The times are scaled to -1 ... 1, and the answer to the measurements. */
export function springAt(theta, { middle, size }, t) {
  const many = (theta.length - 1) / 3, x = t / 3 - 1;
  let sum = theta[3 * many];
  for (let j = 0; j < many; j++) sum += theta[2 * many + j] * Math.tanh(theta[j] * x + theta[many + j]);
  return sum * size + middle;
}
/** The measurements alone, or with the equation at some places and both conditions. Gives loss(theta, slope), which also fills in the slope. */
export function springLoss([times, values], places, equation) {
  const middle = values.reduce((a, b) => a + b, 0) / values.length, size = Math.sqrt(values.reduce((sum, v) => sum + (v - middle) ** 2, 0) / values.length) || 1;
  // Every row is a time, how much u, u' and u'' count there, what should come out, and how much the row counts.
  const rows = times.map((t, k) => [t / 3 - 1, 1, 0, 0, values[k], 1 / times.length]);
  if (equation) rows.push(...places.map((t) => [t / 3 - 1, 4, 0.6, 1, 0, 1 / places.length]), [-1, 1, 0, 0, 1, 1], [-1, 0, 1, 0, 0, 1]);
  const loss = (theta, slope) => {
    const many = (theta.length - 1) / 3, parts = (loss.parts ??= new Float64Array(3 * many));
    let total = 0;
    slope.fill(0);
    for (const [x, much, first, second, goal, share] of rows) {
      let off = much * (theta[3 * many] * size + middle) - goal;
      for (let j = 0; j < many; j++) {
        // tanh(w x + b) with its first three slopes, and with them the row as a function of v, b and w.
        const w = theta[j], v = theta[2 * many + j], h = Math.tanh(w * x + theta[many + j]), d1 = 1 - h * h, d2 = -2 * h * d1, d3 = d1 * (4 * h * h - 2 * d1), a = (first * w) / 3, b = (second * w * w) / 9;
        const of_v = size * (much * h + a * d1 + b * d2), of_b = size * v * (much * d1 + a * d2 + b * d3);
        off += v * of_v;
        parts[j] = x * of_b + size * v * ((first * d1) / 3 + (2 * second * w * d2) / 9); parts[many + j] = of_b; parts[2 * many + j] = of_v;
      }
      total += share * off * off;
      const pull = 2 * share * off;
      for (let k = 0; k < 3 * many; k++) slope[k] += pull * parts[k];
      slope[3 * many] += pull * much * size;
    }
    return total;
  };
  return Object.assign(loss, { middle, size });
}

/** L-BFGS as in services/physics/training.py: gives the numbers after every one of some steps. */
export function lbfgs(loss, start, steps) {
  const count = start.length, dot = (a, b) => { let sum = 0; for (let k = 0; k < count; k++) sum += a[k] * b[k]; return sum; };
  let theta = Float64Array.from(start), slope = new Float64Array(count), value = loss(theta, slope), memory = [];
  const found = new Map([[0, theta]]), last = steps.at(-1);
  for (let step = 1, alive = true; step <= last; step++) {
    if (alive) {
      // The slope times the inverse curvature that the last steps have shown.
      const way = slope.slice(), sizes = [];
      for (const { move, turn, over } of memory.toReversed()) { const much = over * dot(move, way); sizes.unshift(much); for (let k = 0; k < count; k++) way[k] -= much * turn[k]; }
      const newest = memory.findLast(({ over }) => over > 0), scale = newest ? 1 / (newest.over * dot(newest.turn, newest.turn)) : 1;
      for (let k = 0; k < count; k++) way[k] *= scale;
      memory.forEach(({ move, turn, over }, n) => { const much = sizes[n] - over * dot(turn, way); for (let k = 0; k < count; k++) way[k] += much * move[k]; });
      for (let k = 0; k < count; k++) way[k] *= -1;
      let falls = dot(way, slope), length = memory.length ? 1 : Math.min(1, 1 / slope.reduce((sum, v) => sum + Math.abs(v), 0)), next = null;
      const plain = falls >= 0;
      if (plain) { way.set(slope.map((v) => -v)); falls = -dot(slope, slope); }
      // A step that does not go down enough becomes shorter: to the lowest point of the parabola through what is known.
      for (let tries = 0; tries < 14 && falls < 0 && !next; tries++) {
        const tried = theta.map((v, k) => v + length * way[k]), down = new Float64Array(count), now = loss(tried, down);
        if (now <= value + 1e-4 * length * falls) next = { tried, down, now };
        else { const best = (-falls * length) / (2 * (now - value - length * falls)); length *= Number.isFinite(now) && Number.isFinite(best) ? Math.min(Math.max(best, 0.1), 0.5) : 0.1; }
      }
      if (next) {
        const move = next.tried.map((v, k) => v - theta[k]), turn = next.down.map((v, k) => v - slope[k]), both = dot(move, turn);
        memory.push({ move, turn, over: both > 1e-10 * Math.max(dot(turn, turn), 1e-300) ? 1 / both : 0 });
        ({ tried: theta, down: slope, now: value } = next);
      } else {
        // Whoever has found nothing better begins anew with the slope, and then gives up.
        if (!memory.length || plain) alive = false;
        memory = memory.map((one) => ({ ...one, over: 0 }));
        memory.push({ move: new Float64Array(count), turn: new Float64Array(count), over: 0 });
      }
      if (memory.length > 20) memory.shift();
    }
    if (steps.includes(step)) found.set(step, theta);
  }
  return steps.map((step) => found.get(step));
}

// ---- The network that has learned to see the noise in a point

/** The way of some points from noise to the shape: DDIM, as in services/diffusion. Gives the places after every step, two numbers for a point. */
export function walked({ sizes, numbers, levels, left, steps, most }, begin) {
  const layers = [], path = [Float64Array.from(begin)], count = begin.length / 2, given = sizes.map((n) => new Float64Array(n));
  let at = 0;
  for (let k = 1; k < sizes.length; k++) { layers.push([sizes[k - 1], sizes[k], at, at + sizes[k - 1] * sizes[k]]); at += (sizes[k - 1] + 1) * sizes[k]; }
  const seen = (x, y, time) => {
    const first = given[0];
    let n = 0;
    first[n++] = x; first[n++] = y;
    // Waves of the time, and then of the place.
    for (let k = 0; k < 6; k++) { const turn = time * (Math.PI / 2) * 2 ** k; first[n] = Math.sin(turn); first[6 + n++] = Math.cos(turn); }
    n += 6;
    for (const place of [x, y]) for (let k = 0; k < 3; k++) { const wave = place * 1.5 * 2 ** k; first[n] = Math.sin(wave); first[6 + n++] = Math.cos(wave); }
    layers.forEach(([into, out, weights, shifts], l) => {
      const from = given[l], to = given[l + 1];
      for (let j = 0; j < out; j++) to[j] = numbers[shifts + j];
      for (let i = 0; i < into; i++) { const v = from[i], row = weights + i * out; for (let j = 0; j < out; j++) to[j] += v * numbers[row + j]; }
      if (l < layers.length - 1) for (let j = 0; j < out; j++) to[j] /= 1 + Math.exp(-Math.max(to[j], -80));
    });
    return given.at(-1);
  };
  for (let k = 0; k < levels.length - 1; k++) {
    const [now, then] = [left[k], left[k + 1]], before = path[k], after = new Float64Array(2 * count);
    for (let n = 0; n < count; n++) {
      const noise = seen(before[2 * n], before[2 * n + 1], levels[k] / steps);
      for (const axis of [0, 1]) {
        const x = before[2 * n + axis], guess = Math.min(Math.max((x - Math.sqrt(1 - now) * noise[axis]) / Math.sqrt(now), -most), most);
        after[2 * n + axis] = Math.sqrt(then) * guess + Math.sqrt((1 - then) / (1 - now)) * (x - Math.sqrt(now) * guess);
      }
    }
    path.push(after);
  }
  return path;
}

// ---- The shortest way through all cities

/** An ant system after Dorigo, with the settings of the slide: twenty ants, and eight more for the best tour. round() sends all ants once. */
export function colony(cities, { ants = 20, near = 5, fade = 0.5, elite = 8, seed = 1 } = {}) {
  const n = cities.length, rnd = chances(seed), table = cities.map(([x, y]) => cities.map(([a, b]) => Math.hypot(a - x, b - y))), lure = table.map((row, i) => row.map((far, j) => (i === j ? 0 : (1 / (far + 1e-9)) ** near)));
  const length = (tour) => tour.reduce((sum, a, k) => sum + table[a][tour[(k + 1) % n]], 0);
  const greedy = [0], left = new Set(cities.keys());
  left.delete(0);
  while (left.size) { const here = table[greedy.at(-1)]; let next = -1; for (const k of left) if (next < 0 || here[k] < here[next]) next = k; greedy.push(next); left.delete(next); }
  const rough = length(greedy), scent = table.map((row) => row.map(() => ants / rough)), wish = new Float64Array(n);
  const found = { best: greedy, tall: Infinity, rough, tours: 0, scent };
  const lay = (tour, much) => tour.forEach((a, k) => { const b = tour[(k + 1) % n]; scent[a][b] += much; scent[b][a] += much; });
  found.round = () => {
    const tours = Array.from({ length: ants }, () => {
      const free = new Uint8Array(n).fill(1), tour = [Math.floor(rnd() * n)];
      free[tour[0]] = 0;
      while (tour.length < n) {
        const here = tour.at(-1);
        let whole = 0, next = -1;
        for (let k = 0; k < n; k++) whole += wish[k] = free[k] ? scent[here][k] * lure[here][k] : 0;
        let much = rnd() * whole;
        for (let k = 0; k < n; k++) if (free[k]) { next = k; if ((much -= wish[k]) <= 0) break; }
        tour.push(next); free[next] = 0;
      }
      return tour;
    });
    const tall = tours.map(length), first = tall.indexOf(Math.min(...tall));
    if (tall[first] < found.tall) { found.best = tours[first]; found.tall = tall[first]; }
    for (const row of scent) for (let k = 0; k < n; k++) row[k] *= 1 - fade;
    tours.forEach((tour, k) => lay(tour, 1 / tall[k]));
    lay(found.best, elite / found.tall);
    found.tours += ants;
  };
  return found;
}

/** The ways with more pheromone than most, as the lab draws them: [from, to, width, how dark]. */
export function strongWays(scent) {
  const ways = scent.flatMap((row, a) => row.flatMap((much, b) => (b > a ? [[a, b, much]] : []))), sorted = ways.map(([, , much]) => much).sort((p, q) => p - q);
  const usual = (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2, room = Math.max(sorted.at(-1) - sorted[0], 1e-3 * usual);
  return ways.map(([a, b, much]) => [a, b, (much - usual) / room]).filter(([, , strong]) => strong > 0.03).sort((p, q) => p[2] - q[2]).map(([a, b, strong]) => [a, b, 0.4 + 6 * strong ** 0.8, 0.1 + 0.55 * strong]);
}
