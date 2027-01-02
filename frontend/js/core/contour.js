// Where a picture of numbers has one value.

/** Pieces of the line on which the scores have one value, between the places of the picture. */
export function contour(scores, side, level) {
  const pieces = [], cut = (a, b) => (level - a) / (b - a);
  for (let row = 0; row < side - 1; row++) {
    for (let column = 0; column < side - 1; column++) {
      const i = row * side + column, [a, b, c, d] = [scores[i], scores[i + 1], scores[i + side + 1], scores[i + side]], ends = [];
      if (a > level !== b > level) ends.push([column + cut(a, b), row]);
      if (b > level !== c > level) ends.push([column + 1, row + cut(b, c)]);
      if (d > level !== c > level) ends.push([column + cut(d, c), row + 1]);
      if (a > level !== d > level) ends.push([column, row + cut(a, d)]);
      for (let e = 0; e + 1 < ends.length; e += 2) pieces.push([ends[e], ends[e + 1]]);
    }
  }
  return pieces;
}

/** These pieces put together into lines that are as long as they can be, for whoever wants to dash them. */
export function joined(pieces) {
  const sign = ([a, b]) => `${a.toFixed(6)} ${b.toFixed(6)}`, at = new Map(), left = new Set(pieces), lines = [];
  for (const piece of pieces) for (const end of piece) (at.get(sign(end)) ?? at.set(sign(end), []).get(sign(end))).push(piece);
  const loose = (end) => at.get(sign(end)).length === 1, follow = (line) => {
    for (let next; (next = at.get(sign(line.at(-1))).find((piece) => left.has(piece))); ) { left.delete(next); line.push(sign(next[0]) === sign(line.at(-1)) ? next[1] : next[0]); }
    lines.push(line);
  };
  // Lines with an end begin there. What is left afterwards are rings.
  for (const piece of pieces) if (left.has(piece) && piece.some(loose)) { left.delete(piece); follow(loose(piece[0]) ? [...piece] : [...piece].reverse()); }
  for (const piece of pieces) if (left.delete(piece)) follow([...piece]);
  return lines;
}
