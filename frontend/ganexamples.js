// Settings of the two rivals that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  shape: "heart", text: "GAN", thickness: 0.03, loss: "classic", penalty: 1, momentum: 0.5, steps: 2000, batch: 64, seed: 0,
  noise: 2, g_layers: 3, g_neurons: 48, g_rate: 0.001, d_layers: 3, d_neurons: 48, d_waves: 1, d_rate: 0.001, d_steps: 1,
};
const RING = { shape: "ring", thickness: 0.05, batch: 128, d_waves: 0 };

/** Name, what there is to see, the settings, and how to look at them. */
export const EXAMPLES = [
  ["A good game", "The generator begins with one small lump and learns the heart without ever seeing it: it only feels where the discriminator pushes. In the end the discriminator cannot tell real from made and answers about one half everywhere.", {}],
  ["Mode collapse", "Eight dots are real, but the generator finds out that a few are enough to fool the discriminator, and leaves out the others. “Parts of the shape” counts them.", { ...RING, g_rate: 0.005, d_rate: 0.005, momentum: 0.9 }],
  ["The same dots with WGAN", "This discriminator gives scores instead of a verdict, and a penalty keeps its slope near 1. So it pushes everywhere, and the generator finds all eight dots.", { ...RING, loss: "wgan", g_rate: 0.003, d_rate: 0.003, d_steps: 2 }, { look: "hills" }],
  ["Too strong a discriminator", "With the first loss, and a discriminator that learns ten times as fast and five times as often, it is soon sure of everything. Where it is sure its answer is flat, so it pushes nowhere and the generator stands still. Now choose the classic loss.", { ...RING, loss: "saturating", d_rate: 0.01, d_steps: 5, steps: 1000 }, { show: ["arrows"] }],
  ["Round in circles", "The generator runs to where the discriminator believes it, the discriminator finds out, and it runs on. The pale trail is the middle of the made points: it goes round and round, and nobody wins.", { ...RING, g_rate: 0.005, momentum: 0.9, d_layers: 2 }, { show: ["trail"] }],
  ["How a square becomes a spiral", "The noise is a point of a square, and the net is that square with its rules. The generator bends and folds it until it lies on the spiral. It cannot tear it.", { shape: "spiral", steps: 3000, d_waves: 2, g_neurons: 64 }, { show: ["sheet"] }],
  ["Write a word", "The gaps between the letters are the hard part: the generator can only stretch its noise over them, so some points lie in between, and a whole letter may stay nearly empty. The ground turns blue where points are missing.", { shape: "text", text: "GAN", steps: 4000, d_waves: 2, g_neurons: 64, d_neurons: 64 }],
];
