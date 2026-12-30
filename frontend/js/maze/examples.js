// Settings of the learning agent that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  kind: "rooms", size: 11, pits: 3, maze_seed: 0, changed: [], slip: 0, goal: 10, pit: 10, cost: 0.05,
  rules: ["q"], rate: 0.5, discount: 0.97, guess: 0, explore: 0.5, explore_end: 0.05, decay: 0.99, episodes: 300, limit: 300, seed: 0,
};
const PRIZES = { kind: "prizes", pits: 0, maze_seed: 1, cost: 0, explore: 0, explore_end: 0 };

export const EXAMPLES = [
  ["Cliff walking: Q-learning and SARSA", "Both agents explore with ε = 0.1. Q-learning finds the shortest path along the edge and keeps falling off it during training. SARSA includes its own exploration in the values and learns a longer, safer path: its reward during training is higher.",
    { kind: "cliff", size: 12, pits: 0, goal: 0, pit: 100, cost: 1, discount: 0.999, rules: ["q", "sarsa"], explore: 0.1, explore_end: 0.1, episodes: 500 }],
  ["No exploration gets stuck", "With ε = 0 the agent finds the small reward close to the start, always returns to it, and never discovers the goal, which is worth four times as much.", PRIZES],
  ["Optimistic initial values", "The same maze, again with ε = 0, but all values start at 10. Every action turns out worse than expected, so the agent tries all of them and finds the path to the goal.", { ...PRIZES, guess: 10 }],
  ["Slippery floor", "One move in five slides to the side. Switch to “True”: at the start the optimal action is left, against the wall. From there only a slip can move the agent, and never into a pit. The agent has learned this too.",
    { kind: "cliff", size: 12, pits: 0, slip: 0.2, rate: 0.1, episodes: 1000, seed: 3 }],
  ["Value propagation in a maze", "Nothing is learned until the goal is found for the first time. After that every episode propagates the value one step further back until it reaches the start. Cells beside the path stay almost unknown.", { kind: "maze", size: 15, pits: 0, episodes: 300 }],
  ["Learning rate too high", "With a learning rate of 1 every update overwrites the previous value. On a floor that slips three times in ten, one bad outcome ruins a good estimate, and the policy never settles: open “Learned policy”. A rate of 0.1 comes much closer to the optimum.",
    { kind: "field", pits: 4, maze_seed: 2, slip: 0.3, rate: 1, episodes: 800 }],
];
