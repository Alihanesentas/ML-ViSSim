// What the page begins with, and what to look at first.
export const USUAL = {
  kind: "blobs", rows: 300, noise: 0.08, blobs: 4, spread: 0.2, uneven: 0, unlike: 0, stretch: 1, strays: 0, data_seed: 0, added: [],
  method: "means", groups: 4, start: "spread", seed: 0, centres: [], shape: "full", narrowest: 0.03, near: 0.2, enough: 5, most: 100,
};
/** The first thing to be seen: a start that takes many steps and ends well. */
export const FIRST = { blobs: 5, data_seed: 3, groups: 5, start: "random", seed: 8 };

/** Every example says what differs from the usual settings, and maybe which tab to open. */
export const EXAMPLES = [
  ["A local minimum of k-means", "Six clearly separated clusters, but k-means ends wrong: two centroids share one cluster while a third covers two. No reassignment lowers the inertia, so it is stuck. The tab Many starts shows how often this happens over 200 starts.",
    { blobs: 6, spread: 0.12, data_seed: 0, groups: 6, start: "random", seed: 4 }, "starts"],
  ["Elongated clusters, k-means", "k-means uses Euclidean distance only and splits elongated clusters across. Choose “Mixture” above for comparison.",
    { blobs: 3, spread: 0.13, stretch: 12, data_seed: 7, groups: 3 }],
  ["Elongated clusters, Gaussian mixture", "The same points. Every component has its own covariance matrix, so the ellipses align with the clusters within a few EM steps.",
    { blobs: 3, spread: 0.13, stretch: 12, data_seed: 7, method: "mixture", groups: 3 }],
  ["Two moons, k-means", "k-means boundaries are straight lines, which cannot separate the two moons.",
    { kind: "moons", noise: 0.08, groups: 2 }],
  ["Two moons, DBSCAN", "DBSCAN has no centroids. It expands clusters from neighbour to neighbour and can follow any shape. Points that cannot be reached are noise.",
    { kind: "moons", noise: 0.08, strays: 0.05, method: "density", near: 0.2, enough: 6 }],
  ["Choosing k with the elbow", "There are four clusters, but the algorithm is not told. The inertia falls with every additional cluster and has its elbow at four. BIC and the silhouette score have their optimum there. Click a point in a chart to use that number.",
    { blobs: 4, spread: 0.17, data_seed: 0, method: "mixture", groups: 2 }, "counts"],
  ["Soft assignment", "Two overlapping clusters. The mixture assigns probabilities instead of labels: point at a dot in between to see its responsibilities. Open “Surface” for the density.",
    { kind: "clouds", noise: 0.33, rows: 400, method: "mixture", groups: 2, start: "random", seed: 1 }],
  ["Clusters of different density", "Tight and wide clusters together. A radius ε that fits the tight ones breaks up the wide ones, and a larger one merges separate clusters. Move the slider to see this. The Gaussian mixture handles the data with 5 components.",
    { blobs: 5, rows: 400, spread: 0.15, unlike: 1, data_seed: 33, method: "density", near: 0.11, enough: 5, groups: 5 }],
];
