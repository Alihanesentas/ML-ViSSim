// An ant colony on 52 places in Berlin: the pheromone on the ways, and the best tour so far. A place can be dragged, and the colony goes on from the
// pheromone it has. All of it is calculated here, see live/ants.js.
import { short } from "../../core/format.js";
import { begun, Chance, chancesOf, distances, iterate, lengthOf, wishes } from "../live/ants.js";
import { cage, flat, ink, inside, spaceOf } from "../picture.js";

// As the lab does it: 20 ants, 150 iterations, and the best tour counts as eight more ants
const ANTS = 20, ROUNDS = 150, MORE = 60, ELITE = 8, SEED = 3, FIRST = { fade: 0.5, beta: 5 };
const UNIT = 480; // so many metres of the map are one unit
const PATIENCE = 9, GLIMPSE = 10; // ms of calculating at once, and the iterations for the colours of a slider

export const hold = { up: "z", height: "Height: pheromone on a way" };

export default async function ants({ frame, data, redraw, renew, view }) {
  const { cities, shortest } = await data("ants"), sheet = flat(frame, redraw, view), n = cities.length;
  const sides = [0, 1].map((axis) => [Math.min(...cities.map((one) => one[axis])), Math.max(...cities.map((one) => one[axis]))]), middle = sides.map(([a, b]) => (a + b) / 2), size = sides.map(([a, b]) => b - a);
  const chance = new Chance([7, SEED, n]), chances = [];
  const chancesAt = (k) => { while (chances.length <= k) chances.push(chancesOf(chance, n, ANTS)); return chances[k]; };
  // moves: from which iteration on the places are others
  let given = { ...FIRST }, moves = [{ round: 0, places: cities }], rounds = [], total = ROUNDS, before = null, picked = 28, lit = null, now = 0, room = null, scale = 1, working = 0;
  const placesAt = (round) => moves.findLast((one) => one.round <= round), tableOf = (one) => (one.table ??= distances(one.places));
  const kept = () => Array.from({ length: total + 1 }, (_, k) => (rounds[k]?.best ? rounds[k].tall * UNIT : NaN));
  /** Calculates on from the last iteration that is there, a little at a time. */
  function work() {
    const mine = ++working;
    const some = () => {
      for (const start = performance.now(); rounds.length <= total && performance.now() - start < PATIENCE;) rounds.push(iterate(rounds.at(-1), tableOf(placesAt(rounds.length - 1)), chancesAt(rounds.length - 1), { ...given, elite: ELITE }));
      if (rounds.length <= total) setTimeout(() => { if (mine === working) { some(); renew(); } });
    };
    some();
  }
  function again() { rounds = [begun(moves[0].places, ANTS)]; total = Math.max(ROUNDS, moves.at(-1).round + MORE); work(); }
  /** The places are others from this iteration on. The pheromone stays, and the best tour has another length. */
  function move(round, places) {
    moves = [...moves.filter((one) => one.round < round), { round, places }];
    const last = rounds[round];
    working++;
    rounds.length = round;
    rounds.push(round ? { ...last, tall: last.best ? lengthOf(tableOf(moves.at(-1)), last.best) : Infinity } : begun(places, ANTS));
  }
  again();

  const roundAt = (part) => Math.min(Math.round(part * total), rounds.length - 1);
  /** Where an ant that stands at the chosen place goes next, the likeliest first. */
  function nexts() {
    const wish = wishes(rounds[now].scent, tableOf(placesAt(now)), given.beta).subarray(picked * n, picked * n + n), sum = wish.reduce((a, b) => a + b, 0);
    return Array.from(wish, (v, to) => ({ to, p: v / sum, sum })).filter(({ to }) => to !== picked).sort((a, b) => b.p - a.p);
  }
  /** The ways with more pheromone than most, as the lab draws them. */
  function strong(one) {
    if (one.strong) return one.strong;
    const all = [];
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) all.push([a, b, one.scent[a * n + b]]);
    all.sort((a, b) => a[2] - b[2]);
    const usual = (all[(all.length >> 1) - 1][2] + all[all.length >> 1][2]) / 2, wide = Math.max(all.at(-1)[2] - all[0][2], 1e-3 * usual);
    return (one.strong = all.map(([a, b, v]) => [a, b, (v - usual) / wide]).filter(([, , v]) => v > 0.03).slice(-400));
  }
  const placeAt = (x, y, near) => (room?.flat ? room.places.reduce((best, [a, b], k) => { const far = Math.hypot(a - x, b - y); return far < best[1] ? [k, far] : best; }, [-1, near])[0] : -1);
  const percent = (v) => `${(100 * v).toFixed(v < 0.0995 ? 1 : 0)} %`;

  return {
    seconds: 7.5, hint: "Drag a place, or click one to see where an ant goes next.",
    get steps() { return total; },
    get knobs() { return [{ name: "fade", label: "Evaporation ρ", low: 0.01, high: 0.99, value: given.fade }, { name: "beta", label: "Weight of the distance β", low: 0, high: 8, value: given.beta }]; },
    set(name, value) { before = kept(); given = { ...given, [name]: value }; again(); },
    effects: `the best tour after ${GLIMPSE} iterations`,
    effect(name, value) {
      const table = tableOf(moves[0]), other = { ...given, [name]: value, elite: ELITE };
      let one = begun(moves[0].places, ANTS);
      for (let k = 0; k < GLIMPSE; k++) one = iterate(one, table, chancesAt(k), other);
      return one.tall;
    },
    at(part) {
      now = roundAt(part);
      const one = rounds[now], { places } = placesAt(now), { pen, wide, high, top } = sheet;
      scale = Math.min((wide - 44) / size[0], (high - top - 44) / size[1]);
      room = spaceOf(sheet);
      const { bold, flat: front } = room, spots = places.map(([x, y]) => [(x - middle[0]) * scale, (y - middle[1]) * scale]), on = (room.places = spots.map(([x, y]) => room.at(x, y)));
      sheet.clear();
      if (!front) cage(sheet, room, [...size.map((v) => ({ ends: [(-v * scale) / 2 - 14, (v * scale) / 2 + 14], marks: [] })), { ends: [0, 1], marks: [] }]);
      pen.lineCap = pen.lineJoin = "round";
      const tour = () => { if (!one.best) return; pen.strokeStyle = ink("--run-3"); pen.lineWidth = (lit === "L" ? 5 : 3) * bold; pen.beginPath(); [...one.best, one.best[0]].forEach((k, m) => pen[m ? "lineTo" : "moveTo"](on[k][0], on[k][1])); pen.stroke(); };
      if (!front) tour();
      for (const [a, b, much] of strong(one)) {
        pen.strokeStyle = ink("--run-5", 0.1 + 0.55 * much); pen.lineWidth = 1.3 * (0.4 + 6 * much ** 0.8) * (front ? bold : 0.7);
        pen.beginPath(); pen.moveTo(on[a][0], on[a][1]);
        // From the side a way is an arch, as high as its pheromone is strong.
        if (!front) for (let m = 1; m < 12; m++) { const t = m / 12, [x, y] = room.at(spots[a][0] + (spots[b][0] - spots[a][0]) * t, spots[a][1] + (spots[b][1] - spots[a][1]) * t, 4 * t * (1 - t) * much); pen.lineTo(x, y); }
        pen.lineTo(on[b][0], on[b][1]); pen.stroke();
      }
      if (front) tour();
      // The chosen place, and where an ant that stands there goes next
      const likely = nexts().slice(0, 4).filter(({ p }) => p > 0.01);
      for (const { to, p } of likely) { pen.strokeStyle = ink("--run-1", 0.9); pen.lineWidth = 1 + 6 * p; pen.beginPath(); pen.moveTo(...on[picked].slice(0, 2)); pen.lineTo(...on[to].slice(0, 2)); pen.stroke(); }
      pen.fillStyle = ink("--ink");
      for (const [x, y] of on) sheet.dot(x, y, 4 * bold);
      pen.strokeStyle = ink("--ink"); pen.lineWidth = 1.5; pen.beginPath(); pen.arc(on[picked][0], on[picked][1], 9 * bold, 0, 7); pen.stroke();
      pen.font = "500 13px Barlow, sans-serif"; pen.textAlign = "center"; pen.textBaseline = "middle";
      for (const { to, p } of likely) {
        const word = percent(p), [x, y] = on[to], half = pen.measureText(word).width / 2 + 4, up = y > on[picked][1] ? y + 17 : y - 17;
        pen.fillStyle = ink("--stage", 0.82); pen.fillRect(x - half, up - 9, 2 * half, 18); pen.fillStyle = ink("--ink"); pen.fillText(word, x, up);
      }
      pen.textBaseline = "alphabetic";
    },
    course: () => ({ what: "the length of the best tour so far", rows: [(part) => rounds[Math.max(roundAt(part), 1)]?.tall ?? rounds.at(-1).tall] }),
    told() {
      const { best, tall } = rounds[now], same = placesAt(now).places === cities;
      return best ? `Iteration ${now}, length ${Math.round(tall * UNIT)}${same ? `, ${percent(tall / shortest - 1)} above the shortest` : ""}` : "Before the first iteration";
    },

    // ---- The calculation: the next way of an ant at the chosen place, the pheromone on the likeliest one, and the tour
    sum() {
      const table = tableOf(placesAt(now)), one = rounds[now], [first, second] = nexts(), at = picked * n + first.to, old = rounds[now - 1], n3 = (v) => short(v, 3);
      const chanceOf = ({ to, p, sum }) => ({ key: "p", text: "p = τ · (1/d)ᵝ / Σ", numbers: `to place ${to + 1}: ${n3(one.scent[picked * n + to])} · (1/${n3(table[picked * n + to])})^${n3(given.beta)} / ${n3(sum)}`, value: p });
      return [
        chanceOf(first), chanceOf(second),
        ...(old ? [{ key: "t", text: "τ ← (1 − ρ) τ + Δ", numbers: `${n3(1 - given.fade)} · ${n3(old.scent[at])} + ${n3(one.scent[at] - (1 - given.fade) * old.scent[at])}, left there by the tours of this iteration`, value: one.scent[at] }] : []),
        ...(one.best ? [{ key: "L", text: "L = Σ d", numbers: `${n} ways of the best tour, in metres of the map`, value: one.tall * UNIT }] : []),
      ];
    },
    lit(key) { lit = key; redraw(); },
    chart: () => ({ title: "Length", across: "Iteration", lines: [
      ...(before ? [{ name: "Before", color: "--soft", values: before.slice(0, total + 1), before: true }] : []),
      { name: "Mean of the ants", color: "--run-5", values: Array.from({ length: total + 1 }, (_, k) => (rounds[k]?.mean ?? NaN) * UNIT) }, { name: "Best tour", color: "--run-3", values: kept() },
    ] }),

    // ---- The hand
    grab(x, y, near) {
      const k = placeAt(x, y, near);
      if (k < 0) return null;
      const round = now, held = kept();
      return {
        move(a, b) {
          const [ox, oy] = room.at(0, 0), to = [(a - ox) / room.size / scale + middle[0], (oy - b) / room.size / scale + middle[1]].map((v, axis) => inside(v, sides[axis][0] - 0.1, sides[axis][1] + 0.1));
          before = held;
          picked = k;
          move(round, placesAt(round).places.with(k, to));
          renew();
        },
        // The ants go on from here, with the pheromone they have.
        drop() { total = Math.max(ROUNDS, round + MORE); work(); renew({ from: round / total }); },
      };
    },
    click(x, y) { const k = placeAt(x, y, 18); if (k >= 0) { picked = k; renew(); } },
    state: () => ({ given, moves: moves.map(({ round, places }) => ({ round, places: places === cities ? null : places })), picked }),
    restore(state) { before = kept(); given = { ...state.given }; moves = state.moves.map(({ round, places }) => ({ round, places: places ?? cities })); ({ picked } = state); again(); },
  };
}
