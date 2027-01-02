// Which data a page of the site takes from the desk, and what it says if they do not fit. Whoever is missing here has no use for a
// table, such as a maze, and stays a page of its own: the library does not offer it.
const many = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;
const TIME = /^(t|time|date|day|days|year|month|hour|zaman|tarih|yil|ay|gun)$/i, MOST = 2000;

const ownOf = ({ table }) => table.own, pairs = (list) => list.flatMap((a, i) => list.slice(i + 1).map((b) => [a, b]));
const named = (choices) => Object.fromEntries(choices.map((names) => [names.join(" "), names.join(", ")]));
const two = (y) => y.every((v) => v === 0 || v === 1) && new Set(y).size === 2;
const valuesOf = ({ table }, name) => (name === "y" && !table.own.includes("y") ? table.y : table.columns[name]);
/** Some rows of many, spread over all of them. */
const some = (count) => (count <= MOST ? Array.from({ length: count }, (_, k) => k) : Array.from({ length: MOST }, (_, k) => Math.floor((k * count) / MOST)));

const rowsOf = (board, names, withY) => {
  const columns = names.map((name) => valuesOf(board, name)), at = some(board.table.y.length);
  return { names, rows: at.map((i) => columns.map((values) => values[i])), ...(withY ? { target: board.target ?? "y", y: at.map((i) => board.table.y[i]) } : {}) };
};

/** All rows in their order, also of a table whose rows were mixed for the split. */
function series(board) {
  const { sheet, table } = board;
  if (!sheet) {
    const names = [...table.own, "y"], all = Object.fromEntries(names.map((name) => [name, Array.from(valuesOf(board, name))])), when = names.find((name) => TIME.test(name)) ?? table.own[0];
    const order = all[when].map((_, i) => i).sort((a, b) => all[when][a] - all[when][b]);
    return { when, names, all: Object.fromEntries(names.map((name) => [name, order.map((i) => all[name][i])])) };
  }
  const lines = sheet.content.trimEnd().split("\n").slice(-sheet.kept.length).map((line) => line.split(",").map(Number)), names = sheet.columns.map(({ name }) => name);
  return { when: names.slice(0, -1).find((name) => TIME.test(name)), names, all: Object.fromEntries(names.map((name, k) => [name, lines.map((line) => line[k])])) };
}

/** The kinds of need: what is missing in two words for the library and in a sentence for the screen, or nothing, the columns to choose from, and the data themselves. */
const KINDS = {
  curve: {
    lacks: () => null, words: "one feature and y",
    options: (board) => ownOf(board).map((name) => [name]), give: (board, names) => rowsOf(board, names, true), says: (names) => `y by ${names[0]}, scaled`,
  },
  plane: {
    lacks: () => null, words: "two columns",
    // With one feature the points are those of the curve: the feature and y.
    options: (board) => { const own = ownOf(board).slice(0, 8); return own.length < 2 ? [[own[0], "y"]] : [...pairs(own), ...own.map((name) => [name, "y"])]; }, give: (board, names) => rowsOf(board, names), says: (names) => `${names.join(", ")}, scaled`,
  },
  classes: {
    lacks: (board) => (ownOf(board).length < 2 ? ["two features", `two features, and there is ${many(ownOf(board).length, "feature")}`] : two(board.table.y) ? null : ["two classes", "a target y of 0 and 1, and y has other values"]), words: "two features and two classes",
    options: (board) => pairs(ownOf(board).slice(0, 8)), give: (board, names) => rowsOf(board, names, true), says: (names) => `classes of y by ${names.join(", ")}, scaled`,
  },
  many: {
    lacks: (board) => (ownOf(board).length < 3 ? ["three features", `at least three features, and there ${ownOf(board).length === 1 ? "is 1" : "are 2"}`] : null), words: "three or more features",
    options: (board) => [ownOf(board).slice(0, 12)], give: (board, names) => rowsOf(board, names, true), says: (names) => many(names.length, "feature"),
  },
  series: {
    lacks: (board) => (series(board).all[board.table.own[0]].length < 48 ? ["48 rows", "a series of at least 48 rows"] : null), words: "rows in the order of time",
    options: (board) => { const { when, names } = series(board), free = names.filter((name) => name !== when); return [free.at(-1), ...free.slice(0, -1)].filter(Boolean).map((name) => [name]); },
    give: (board, [name]) => ({ names: [name], rows: series(board).all[name].map((v) => [v]) }), says: (names) => `${names[0]} in row order, season of 12 rows`,
  },
  motion: {
    lacks: (board) => { const { when, all } = series(board); return !when ? ["a time column", "a column with the time"] : all[when].some((v, i) => i && v === all[when][i - 1]) ? ["one row per time", "one row for each time, and some times have several"] : null; }, words: "a time column and up to three measured ones",
    options: (board) => { const { when, names } = series(board), free = names.filter((name) => name !== when); return [free.slice(-3), ...(free.length > 1 ? free.map((name) => [name]) : [])]; },
    give: (board, names) => { const { when, all } = series(board); return { names: [when, ...names], rows: all[when].map((t, i) => [t, ...names.map((name) => all[name][i])]) }; }, says: (names) => `${names.join(", ")} over time`,
  },
};

const PAGES = { curves: "curve", twice: "curve", formula: "curve", borders: "classes", network: "classes", asking: "classes", flow: "classes", clusters: "plane", nearness: "plane", unusual: "plane", making: "plane", diffusion: "plane", gan: "plane", dimensions: "many", forecast: "series", law: "motion" };

/** So many rows at most are learned from by those that cannot take all: MOST_GIVEN of each in the backend, which spreads them over the whole table. */
const LIMITS = { clusters: 600, nearness: 300, dimensions: 500, unusual: 500, formula: 60, forecast: 240 };
/** How many of `all` rows a page uses, in words, if it is not every one of them. */
export function shareOf(name, sent, all) {
  const used = Math.min(sent, LIMITS[name] ?? Infinity);
  return used < all ? `, ${name === "forecast" ? "the newest " : ""}${used.toLocaleString("en")} of ${all.toLocaleString("en")} rows` : "";
}

/** What each of them measures, in a line for the library. */
export const ABOUT = {
  curves: "Gaussian process, Bayesian regression, ridge, lasso, SVR or boosting, with the error on held-out rows.", twice: "Training and held-out error against the number of neurons.", formula: "Genetic programming: the formula with the lowest error.",
  borders: "Decision boundary, margin and held-out accuracy of ten classifiers.", network: "An MLP on your classes: activations, gradients and loss per epoch.", asking: "Accuracy against the number of labels, by query strategy.", flow: "Trajectories of your rows through a neural ODE or a residual network.",
  clusters: "k-means, Gaussian mixture or DBSCAN step by step, with inertia and silhouette.", nearness: "Agglomerative, mean-shift and spectral clustering.", unusual: "Outlier scores: isolation forest, local outlier factor, robust Gaussian.",
  making: "Density of your rows: normalizing flow, VAE or kernels, with the log-likelihood.", diffusion: "A diffusion model trained on your rows, and samples from it.", gan: "A GAN trained on your rows, and samples from it.",
  dimensions: "t-SNE, UMAP, PCA, a self-organizing map or an autoencoder, with the share of neighbours kept.", forecast: "ARIMA, exponential smoothing or regression, with the error of every forecast.", law: "Sparse regression on derivatives: the differential equation behind a series.",
};
const FITS = { classes: "Logistic regression", many: "Friedman function, ten features", series: "Damped oscillation", motion: "Damped oscillation" };
/** Those whose method learns y from the features, as the model of the lab does. They show its line beside their own: core/mine.js. */
export const LEARNS = ["curves", "twice", "formula", "borders", "network", "asking"];

/** The example with data for a page, for whoever opens the page before there are any, or with others than it needs. */
export const exampleFor = (name) => FITS[PAGES[name]] ?? "Sine model, Adam and particle swarm";

/** What a page needs, or nothing if no table could help it. */
export const useOf = (name) => KINDS[PAGES[name]] ?? null;
export const columnsOf = (use, board) => named(use.options(board));
