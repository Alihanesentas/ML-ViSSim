// Settings of the diffusion model that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  shape: "spiral", text: "HELLO", thickness: 0.02, rows: 4000, data_seed: 0, kind: "ddim", walk_steps: 100, points: 1000, walk_seed: 1,
  schedule: "linear", noise_steps: 100, layers: 3, neurons: 64, waves: 3, steps: 3000, batch: 256, rate: 0.01, seed: 0,
};

/** Name, what there is to see, the settings, and how to look at them. */
export const EXAMPLES = [
  ["Out of noise, a heart", "A cloud without any order finds its way into a heart. Nobody tells a point where to go: in every step the network only says which noise it sees.", { shape: "heart" }],
  ["Paths through time", "The same walk with the noise step as the third axis. DDIM adds no new noise, so every path is smooth, and its start alone decides where it ends.", { shape: "butterfly" }, "time"],
  ["Fresh noise in every step", "DDPM, the original method, shakes every point again in each step. The paths are wild, and yet they end on the same shape.", { shape: "butterfly", kind: "ddpm" }, "time"],
  ["Write a word", "The word is a shape like any other. Type your own under “Text”.", { shape: "text", text: "HELLO", steps: 4000, waves: 4 }],
  ["Learned by heart", "Only twenty points to learn from. The loss on its own points is low, on new ones high: instead of the whole heart, it fills the places around those twenty.", { shape: "heart", rows: 20 }],
  ["Too small a network", "Two layers of eight neurons without waves of the position. It finds the rough place of the rings, not the rings.", { shape: "rings", layers: 2, neurons: 8, waves: 0 }],
  ["Ten steps instead of a hundred", "The same network, asked only ten times. It is ten times as fast, but its strides are too long: the flower is lost. Set the steps back to 100 to see it.", { shape: "flower", walk_steps: 10 }],
];
