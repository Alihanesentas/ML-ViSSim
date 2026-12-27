// What the page begins with, and what to look at first.
export const USUAL = {
  kind: "blobs", rows: 300, noise: 0.08, blobs: 4, spread: 0.2, uneven: 0, unlike: 0, stretch: 1, strays: 0, data_seed: 0, added: [],
  method: "means", groups: 4, start: "spread", seed: 0, centres: [], shape: "full", narrowest: 0.03, near: 0.2, enough: 5, most: 100,
};
/** The first thing to be seen: a start that takes many steps and ends well. */
export const FIRST = { blobs: 5, data_seed: 3, groups: 5, start: "random", seed: 8 };

/** Every example says what differs from the usual settings, and maybe which tab to open. */
export const EXAMPLES = [
  ["A bad start gets stuck", "Six clear groups, and k-means still ends wrong: two centres share one group while a third has to serve two. No single point wants to change, so it stays that way. Below, 200 starts show how often that happens.",
    { blobs: 6, spread: 0.12, data_seed: 0, groups: 6, start: "random", seed: 4 }, "starts"],
  ["Stretched groups, k-means", "k-means only knows distances, so it cuts long groups across. Choose “Mixture” above and it finds them.",
    { blobs: 3, spread: 0.13, stretch: 12, data_seed: 7, groups: 3 }],
  ["Stretched groups, mixture", "The same points. Every group of the mixture can stretch and turn, so its ellipses lie down along the points within a few steps.",
    { blobs: 3, spread: 0.13, stretch: 12, data_seed: 7, method: "mixture", groups: 3 }],
  ["Two moons, k-means", "A straight border cannot separate two moons that reach around each other.",
    { kind: "moons", noise: 0.08, groups: 2 }],
  ["Two moons, DBSCAN", "DBSCAN knows no centres. It walks from neighbour to neighbour, and so follows any shape. Points it can reach from nowhere belong to no group.",
    { kind: "moons", noise: 0.08, strays: 0.05, method: "density", near: 0.2, enough: 6 }],
  ["How many groups?", "Nobody told the method that there are four. The inertia falls with every further group and only bends at four; BIC and silhouette have their best value there. Choose a point of a chart to try that number.",
    { blobs: 4, spread: 0.17, data_seed: 0, method: "mixture", groups: 2 }, "counts"],
  ["Points between two groups", "Two groups that overlap. The mixture does not decide for the points in between: point at one to see how much it belongs to each. Open “Surface” for the density.",
    { kind: "clouds", noise: 0.33, rows: 400, method: "mixture", groups: 2, start: "random", seed: 1 }],
  ["Too different for DBSCAN", "Narrow and wide groups together. A “near” that suits the narrow ones breaks the wide ones into pieces, and a larger one joins groups that are apart: move the slider and look for one that fits. The mixture has no trouble with 5 groups.",
    { blobs: 5, rows: 400, spread: 0.15, unlike: 1, data_seed: 33, method: "density", near: 0.11, enough: 5, groups: 5 }],
];
