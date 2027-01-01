// Terms a student might use even when a page title describes the larger topic.
const optimizers = "gradient descent adam adamw adagrad rmsprop sgd momentum cma-es";
const aliases = {
  "index.html": optimizers+" linear regression cost loss landscape",
  "race.html": optimizers+" race optimizer comparison",
  "compare-surfaces.html": "cost surface comparison",
  "network.html":"multilayer perceptron artificial neural network",
  "clusters.html":"kmeans db scan",
  "maze.html":"reinforcement learning qlearning rl",
  "lab.html?page=genes":"genetic algorithm ga",
  "attention.html":"transformers self attention",
};

function normalize(value) {
  return value.toLowerCase().normalize("NFD").replace(/\p{M}/gu,"").replace(/[^a-z0-9]+/g," ").trim();
}

export function matchesExperiment(query,[url,title,,description],topic="") {
  const words = normalize(query).split(" ").filter(Boolean);
  const text = normalize([title,topic,description,aliases[url],url].join(" "));
  return words.every(word=>text.includes(word));
}
