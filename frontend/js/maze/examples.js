// Settings of the learning agent that show one thing each. The browser tests check what the texts say.

export const USUAL = {
  kind: "rooms", size: 11, pits: 3, maze_seed: 0, changed: [], slip: 0, goal: 10, pit: 10, cost: 0.05,
  rules: ["q"], rate: 0.5, discount: 0.97, guess: 0, explore: 0.5, explore_end: 0.05, decay: 0.99, episodes: 300, limit: 300, seed: 0,
};
const PRIZES = { kind: "prizes", pits: 0, maze_seed: 1, cost: 0, explore: 0, explore_end: 0 };

export const EXAMPLES = [
  ["The cliff: Q-learning, SARSA", "Both agents move at random once in ten times. Q-learning finds the shortest way, right along the edge, and keeps falling off it while it learns. SARSA reckons with its own random moves and learns a longer way at a distance: its reward while learning is higher.",
    { kind: "cliff", size: 12, pits: 0, goal: 0, pit: 100, cost: 1, discount: 0.999, rules: ["q", "sarsa"], explore: 0.1, explore_end: 0.1, episodes: 500 }],
  ["No exploration gets stuck", "This agent never moves at random once it knows something. It finds the small prize close to the start, goes there for ever, and never sees the goal, which gives four times as much.", PRIZES],
  ["Great expectations", "The same maze and again no random moves, but the agent expects 10 of every move it has not tried. Every try disappoints it a little, so it looks everywhere else first, and finds the best way to the goal.", { ...PRIZES, guess: 10 }],
  ["Slippery floor", "One move in five slides to a side. Switch to “True”: at the start the best move is to the left, against the rim of the maze. Only the floor can take the agent away from there, and never into a pit. This agent has learned it, too.",
    { kind: "cliff", size: 12, pits: 0, slip: 0.2, rate: 0.1, episodes: 1000, seed: 3 }],
  ["Backwards through a maze", "Nothing is known until the goal is found for the first time. From then on every walk carries its value a little further back, until the way reaches the start. The places beside it stay almost unknown.", { kind: "maze", size: 15, pits: 0, episodes: 300 }],
  ["Believing only the last try", "With a learning rate of 1 every move wipes out all earlier ones. On a floor that slides three times in ten, one bad slip then spoils a good place, and the learned way never settles: open “Learned way”. A rate of 0.1 comes much closer to the best one.",
    { kind: "field", pits: 4, maze_seed: 2, slip: 0.3, rate: 1, episodes: 800 }],
];
