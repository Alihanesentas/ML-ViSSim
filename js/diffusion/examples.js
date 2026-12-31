// Settings of the diffusion model that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  shape: "spiral", text: "HELLO", thickness: 0.02, rows: 4000, data_seed: 0, kind: "ddim", walk_steps: 100, points: 1000, walk_seed: 1,
  schedule: "linear", noise_steps: 100, layers: 3, neurons: 64, waves: 3, steps: 3000, batch: 256, rate: 0.01, seed: 0,
};

/** Name, what there is to see, the settings, and how to look at them. */
export const EXAMPLES = [
  ["Generating a heart", "Points start as Gaussian noise and end on the heart. At every step the network only predicts the noise contained in the points.", { shape: "heart" }],
  ["DDIM trajectories", "The same sampling with the noise step as the third axis. DDIM is deterministic, so every path is smooth and its end depends only on its start.", { shape: "butterfly" }, "time"],
  ["DDPM sampling", "DDPM, the original method, adds new noise in every step. The paths are irregular, but the points end on the same shape.", { shape: "butterfly", kind: "ddpm" }, "time"],
  ["Generating a word", "A word is a shape like any other. Type your own under “Text”.", { shape: "text", text: "HELLO", steps: 4000, waves: 4 }],
  ["Memorization", "Only twenty training points. The training loss is low and the test loss high: instead of the whole heart, the samples cluster around those twenty points.", { shape: "heart", rows: 20 }],
  ["Network too small", "Two layers of eight neurons without Fourier features. It captures the rough location of the rings, but not their shape.", { shape: "rings", layers: 2, neurons: 8, waves: 0 }],
  ["10 sampling steps instead of 100", "The same network with ten steps. Sampling is ten times faster, but the steps are too large and the flower is lost. Set the steps back to 100 for comparison.", { shape: "flower", walk_steps: 10 }],
];
