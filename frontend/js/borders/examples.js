// What the page begins with, and what to look at first. The tests check what the texts say.
export const USUAL = {
  kind: "moons", rows: 200, noise: 0.2, wrong: 0, data_seed: 0, apart: 0.3, added: [],
  method: "tree", seed: 0, rounds: 20, kernel: "round", cost: 1, narrow: 1, degree: 3, neighbours: 5, depth: 4, least: 1, trees: 50, axes: 1, rate: 0.3,
};
/** The first thing to be seen: a border that bends itself between two moons. */
export const FIRST = { method: "street", cost: 10, narrow: 2 };

/** Name, what there is to see, the settings, and maybe which tab to open. */
export const EXAMPLES = [
  ["Perceptron on non-separable data", "The perceptron updates its line whenever a point is misclassified. No line separates the ring from the disc, so it never converges.",
    { kind: "circles", method: "perceptron" }],
  ["The same data with an RBF kernel", "A support vector machine with an RBF kernel closes the boundary around the disc. Only the highlighted points, the support vectors, define it. All others could be removed without any change.",
    { kind: "circles", method: "street", cost: 10, narrow: 2 }],
  ["Overfitting with k = 1", "With one neighbour, every mislabelled point gets its own island. The training accuracy is 100 %, the accuracy on the test points (squares) is much lower. In the chart below, a larger k does better.",
    { method: "nearest", neighbours: 1, wrong: 0.12, noise: 0.15 }, "setting"],
  ["A decision tree without a depth limit", "The first few splits capture the two moons. The later ones isolate single points: the training accuracy rises to 100 %, the test accuracy does not.",
    { method: "tree", depth: 12, noise: 0.3, wrong: 0.05, rows: 300 }],
  ["The same data, random forest", "A hundred trees, each trained on a bootstrap sample. Their errors differ, so the majority vote is better than the single tree.",
    { method: "forest", depth: 12, trees: 100, noise: 0.3, wrong: 0.05, rows: 300 }],
  ["AdaBoost with decision stumps", "Every step adds one straight split. Misclassified points get a higher weight (drawn larger), so the next split focuses on them. Together the splits approximate a curve.",
    { method: "ada", trees: 60, noise: 0.15 }],
  ["Naive Bayes on XOR", "Naive Bayes treats the two features as independent. For each feature alone the two classes look the same here, so it is hardly better than guessing. QDA (“A shape for each”) also models the covariance.",
    { kind: "squares", noise: 0.08, method: "naive" }],
  ["All ten on two spirals", "The same data for every method. Linear and Gaussian models cannot fit it, and the others differ in the shape of their decision boundary. Click a picture to open that method.",
    { kind: "spirals", noise: 0.06, rows: 400, method: "nearest", neighbours: 3 }, "all"],
];
