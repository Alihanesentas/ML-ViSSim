// Settings of the two rivals that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  shape: "heart", text: "GAN", thickness: 0.03, loss: "classic", penalty: 1, momentum: 0.5, steps: 2000, batch: 64, seed: 0,
  noise: 2, g_layers: 3, g_neurons: 48, g_rate: 0.001, d_layers: 3, d_neurons: 48, d_waves: 1, d_rate: 0.001, d_steps: 1,
};
const RING = { shape: "ring", thickness: 0.05, batch: 128, d_waves: 0 };

/** Name, what there is to see, the settings, and how to look at them. */
export const EXAMPLES = [
  ["Stable training", "The generator starts with a small cluster and learns the heart from the gradient of the discriminator alone. In the end the discriminator cannot separate real from generated points and outputs about 0.5 everywhere.", {}],
  ["Mode collapse", "The real data are eight clusters, but the generator covers only a few of them, which is enough to fool the discriminator. “Modes covered” counts them.", { ...RING, g_rate: 0.005, d_rate: 0.005, momentum: 0.9 }],
  ["The same data with WGAN-GP", "The critic outputs a score instead of a probability, and a penalty keeps its gradient norm near 1. So the generator gets a useful gradient everywhere and covers all eight clusters.", { ...RING, loss: "wgan", g_rate: 0.003, d_rate: 0.003, d_steps: 2 }, { look: "hills" }],
  ["Vanishing generator gradient", "The original minimax loss, with a discriminator that has ten times the learning rate and five steps per generator step. It soon separates the points perfectly, its output saturates, and the generator gets no gradient. Switch to the classic loss for comparison.", { ...RING, loss: "saturating", d_rate: 0.01, d_steps: 5, steps: 1000 }, { show: ["arrows"] }],
  ["Oscillation", "The generator moves to where the discriminator predicts real, the discriminator adapts, and the generator moves on. The pale trail is the mean of the generated points: it circles without converging.", { ...RING, g_rate: 0.005, momentum: 0.9, d_layers: 2 }, { show: ["trail"] }],
  ["From a square to a spiral", "The noise is a point in a square, drawn as a grid. The generator bends and folds this grid until it covers the spiral. As a continuous map it cannot tear it.", { shape: "spiral", steps: 3000, d_waves: 2, g_neurons: 64 }, { show: ["sheet"] }],
  ["Generating a word", "The gaps between the letters are difficult: a continuous generator has to stretch the noise across them, so some points lie in between, and a whole letter may stay almost empty. The background turns blue where points are missing.", { shape: "text", text: "GAN", steps: 4000, d_waves: 2, g_neurons: 64, d_neurons: 64 }],
];
