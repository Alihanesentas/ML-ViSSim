// What the Attention page starts with, for every task, and its examples. A new example is one more entry.

const STORY = `The old lighthouse stands on the hill above the harbour. Every evening the keeper climbs the stairs, one hundred and twelve of them, and lights the lamp. The lamp turns, the light runs over the water, and the ships know where the harbour is. In the morning the keeper climbs the stairs again and puts out the lamp. Then he makes tea, writes the weather into the book and looks at the water. When the wind comes from the west, the water is grey and the ships stay in the harbour. When the wind comes from the east, the water is green and the ships sail out before the sun is up. The keeper knows every ship by the sound of its bell. One evening the wind came from the north, and the water was black. The keeper climbed the stairs and lit the lamp, but the lamp did not turn. So he turned the lamp by hand, all night, until the morning came. In the morning the ships were in the harbour, every one of them, and the bells were ringing. Now the keeper is old, and his daughter climbs the stairs. Every evening she lights the lamp, the lamp turns, and the light runs over the water. Then she makes tea, writes the weather into the book and listens to the bells of the ships in the harbour.`;

/** Settings that suit a task. `longest` and `symbols` are the ends of its sliders. */
export const TASKS = {
  reverse: { plan: { length: 8, symbols: 8, layers: 1, heads: 2, network: false, steps: 300 }, lengths: [3, 12], symbols: [2, 12] },
  copy: { plan: { length: 8, symbols: 8, layers: 1, heads: 2, network: false, steps: 300 }, lengths: [3, 12], symbols: [2, 12] },
  sort: { plan: { length: 8, symbols: 10, layers: 1, heads: 2, network: true, steps: 500 }, lengths: [3, 12], symbols: [2, 10] },
  repeat: { plan: { length: 10, symbols: 12, layers: 2, heads: 2, network: false, steps: 600 }, lengths: [4, 12], symbols: [4, 12] },
  brackets: { plan: { length: 10, symbols: 8, layers: 1, heads: 2, network: true, steps: 300 }, lengths: [6, 16] },
  text: { plan: { length: 24, symbols: 8, layers: 1, heads: 4, network: true, steps: 500 }, lengths: [8, 32] },
};

export const USUAL = { task: "reverse", ...TASKS.reverse.plan, width: 32, positions: true, rate: 0.003, seed: 0, text: STORY };

export const FIRST = { reverse: "badcafeh", text: "The keeper cl" };

export const EXAMPLES = [
  ["Read it backwards", "One head is enough. At the arrow it looks at the last symbol, then at the one before, and so on: the lines cross like in a mirror.", { task: "reverse", heads: 1 }],
  ["An induction head", "The last symbol was there before. A head in layer 2 finds the place right behind it, with the help of layer 1. Turn the heads of layer 2 off one by one: one does the work, the other is hardly missed.", { task: "repeat" }],
  ["One layer is too few", "The same task with one layer. No head can look for “the symbol behind this one”, so far fewer whole answers are right.", { task: "repeat", layers: 1 }],
  ["Sort digits", "At every place the heads look mostly at the digits that may come next. Open “Symbols as points” to see where the digits went.", { task: "sort" }],
  ["Without positions", "Without positions all symbols lie in one heap: it knows which ones there were, not in which order. Turn positions on again and it learns the task in a few dozen steps.", { task: "reverse", positions: false }],
  ["Count brackets", "The answer is one number. No single place holds it, so the heads spread their weight over all brackets and count that way.", { task: "brackets" }],
  ["Learn a text", "Now it guesses characters. The last fifth of the text is kept back to see what it can do with sentences it has not read. Put in a text of your own.", { task: "text" }],
];
