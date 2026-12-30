// What the page of slides shows, one entry for each slide. Take a slide out, or change the order, and the rest follows.
//   tab: its word in the row below, title and text: what is said
//   page: the address the slide leads to. Its name and the others of its category come from the list of all pages
//   picture: what is played, see walk.js for its form
//   formula: a line of mathematics below the text
export const SLIDES = [
  {
    tab: "Optimization", title: "Interactive simulations of machine learning",
    text: "Gradient descent, Momentum and Adam on the same cost surface, from the same start. Click the surface to set another one.",
    page: "index.html", picture: () => import("./walk.js"),
  },
  {
    tab: "Neural networks", title: "Neural networks",
    text: "This network has learned to separate two spirals. Each layer bends the plane of the data, until one flat cut separates the classes.",
    page: "network.html", picture: () => import("./fold.js"),
  },
  {
    tab: "Generative models", title: "Generative models",
    text: "A diffusion model starts from noise. At every step the network predicts the noise in each point, and part of it is removed.",
    page: "diffusion.html", picture: () => import("./noise.js"),
  },
  {
    tab: "Evolution and swarms", title: "Evolutionary and swarm algorithms",
    text: "An ant colony searches for the shortest round trip through 52 locations in Berlin. Short tours leave more pheromone, and later ants follow it.",
    page: "lab.html?page=ants", picture: () => import("./ants.js"),
  },
  {
    tab: "PINN", title: "Physics-informed neural networks",
    text: "Two equal networks learn a damped spring from the same twelve measurements. One of them also has to satisfy the differential equation.",
    formula: [["u″ + 0.6 u′ + 4 u = 0"]],
    page: "physics.html", picture: () => import("./spring.js"),
  },
  {
    tab: "Your own model", title: "Build and test your own model",
    text: "Type a model as a formula, load a CSV, choose the loss and the optimizers, and check the result on rows it has not seen.",
    formula: [["h", ["i"], " = tanh(a", ["i"], " x + b", ["i"], ")"], ["p = v", ["1"], " h", ["1"], " + v", ["2"], " h", ["2"], " + v", ["3"], " h", ["3"], " + c"]],
    page: "playground.html", picture: () => import("./own.js"),
  },
  { tab: "All pages", title: "All simulations by category", list: true },
];
