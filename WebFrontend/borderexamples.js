// What the page begins with, and what to look at first. The tests check what the texts say.
export const USUAL = {
  kind: "moons", rows: 200, noise: 0.2, wrong: 0, data_seed: 0, apart: 0.3, added: [],
  method: "tree", seed: 0, rounds: 20, kernel: "round", cost: 1, narrow: 1, degree: 3, neighbours: 5, depth: 4, least: 1, trees: 50, axes: 1, rate: 0.3,
};
/** The first thing to be seen: a border that bends itself between two moons. */
export const FIRST = { method: "street", cost: 10, narrow: 2 };

/** Name, what there is to see, the settings, and maybe which tab to open. */
export const EXAMPLES = [
  ["A line that never rests", "The perceptron turns its line whenever a point is on the wrong side. No line can part the ring from its core, so it goes on turning and never settles.",
    { kind: "circles", method: "perceptron" }],
  ["The same points, a round border", "Support vectors with a round kernel close the border around the core. Only the points that glow hold it: all others could be taken away and nothing would change.",
    { kind: "circles", method: "street", cost: 10, narrow: 2 }],
  ["Learned by heart", "One neighbour is asked, and some points carry the wrong label. Every one of them gets an island of its own: all is right on the points it has learned, and much less on the squares, which it has never seen. Below, more neighbours do better.",
    { method: "nearest", neighbours: 1, wrong: 0.12, noise: 0.15 }, "setting"],
  ["A tree that cuts too much", "The first few cuts find the two moons. The later ones fence in single points: the line of the learned points goes up to 100 %, and the one of the test does not follow.",
    { method: "tree", depth: 12, noise: 0.3, wrong: 0.05, rows: 300 }],
  ["The same points, a forest", "A hundred trees, each from points drawn anew. Their mistakes differ, so the vote of all is better than that one tree.",
    { method: "forest", depth: 12, trees: 100, noise: 0.3, wrong: 0.05, rows: 300 }],
  ["Hard points grow heavy", "Each step of AdaBoost is one straight cut. The points it gets wrong grow, and the next cut has to care for them. Together the cuts follow a curve that none of them has.",
    { method: "ada", trees: 60, noise: 0.15 }],
  ["Too naive for four corners", "Naive Bayes looks at each direction for itself. In each of them the two classes look the same here, so it is hardly better than guessing. Choose “A shape for each”, which sees how the directions go together.",
    { kind: "squares", noise: 0.08, method: "naive" }],
  ["All ten on two spirals", "The same points for every method. Those with a straight line or one simple shape have no chance, and the others differ in what their border is made of. Choose a picture to watch that method learn.",
    { kind: "spirals", noise: 0.06, rows: 400, method: "nearest", neighbours: 3 }, "all"],
];
