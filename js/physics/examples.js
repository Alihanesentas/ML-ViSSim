// What the page can begin with. Each is only what somebody could type and choose here: a name, what is to be seen, and the plan.
const range = (name, low, high) => ({ name, low, high });

export const USUAL = {
  text: "", world: "", columns: [], small: 0, sought: {}, terms: null, shown: "",
  data: { kind: "made", count: 12, noise: 0.05, sensors: 0, seed: 0, until: null, gap: null, share: 0.2 },
  network: { neurons: 12, layers: 1, seed: 0, steps: 400, algorithm: "L-BFGS", rate: 0.01 },
};

export const EXAMPLES = [
  ["Damped spring with a gap", "Twelve measurements, none in the gap and none after t = 3.5. All networks interpolate well between the measurements. In the gap and beyond, only the one with the equation is right.", {
    text: "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0", columns: [range("t", 0, 6)], data: { until: 3.5, gap: [1.2, 2.2] },
  }],
  ["Wrong equation", "The data comes from a pendulum with friction, but the equation in the loss is a spring without friction. With a hundred measurements the equation makes the fit worse. For extrapolation even a wrong equation can be better than none.", {
    text: "u'' + 4u = 0\nu(0) = 2\nu'(0) = 0", world: "u'' + 0.4u' + 4 sin(u) = 0\nu(0) = 2\nu'(0) = 0", columns: [range("t", 0, 8)], data: { count: 100, until: 6 },
  }],
  ["Newton cooling with unknown parameters", "Newton's law of cooling. The rate k and the room temperature are unknown and are trained together with the network. The extrapolation is only as good as these estimates.", {
    text: "u' = -k (u - room)\nk = 0.35\nroom = 21", columns: [range("t", 0, 12)], sought: { k: 1, room: 10 }, data: { count: 10, until: 5, noise: 0.03 }, world: "u' = -k (u - room)\nk = 0.35\nroom = 21\nu(0) = 88",
  }],
  ["Lotka–Volterra, only the prey observed", "Two coupled equations, but only the prey u was measured. The measurements alone say nothing about the predators v. The equations do, because the prey depends on them.", {
    text: "u' = u - u v\nv' = u v - v\nu(0) = 1.5\nv(0) = 0.5\nu = yu", columns: [range("t", 0, 6)], data: { count: 15, until: 4 }, shown: "v",
  }],
  ["Logistic growth", "Only the early, exponential phase was measured. The equation adds the saturation, and the measurements determine when it sets in.", {
    text: "u' = r u (1 - u/K)\nr = 1.4\nK = 8", world: "u' = r u (1 - u/K)\nr = 1.4\nK = 8\nu(0) = 0.4", columns: [range("t", 0, 6)], data: { count: 12, until: 2.4, noise: 0.02 },
  }],
  ["Nonlinear heat conduction", "The conductivity K(u) depends on the temperature and is defined as a custom function. The rod is heated periodically (q) at the left end. Thirty measurements at four positions.", {
    text: "K(u) = 0.1 + 0.3 u\nq = 0.15 (1 + sin(4 t))\nu_t = diff(K(u) u_x, x)\n-K(u(0,t)) u_x(0,t) = q\nu(1, t) = 0\nu(x, 0) = 0", columns: [range("x", 0, 1), range("t", 0, 2)], data: { count: 30, sensors: 4, until: 1.2 },
  }],
  ["Burgers equation", "A simple model of a flow in which high values move faster than low ones, so the front becomes steep.", {
    text: "u_t + u u_x = 0.1 u_xx\nu(0, t) = 0\nu(1, t) = 0\nu(x, 0) = sin(pi x)", columns: [range("x", 0, 1), range("t", 0, 1)], data: { count: 20, until: 0.6 },
  }],
  ["Richards equation (flow in soil)", "A difficult problem: the hydraulic conductivity changes by several powers of ten with the water content. Two soil curves, a varying inflow, a sink term and a flux boundary condition are all typed in. Gauss–Newton solves it, the other optimizers take very long.", {
    text: "dry = 0.078\nfull = 0.43\na = 3.6\nn = 1.56\nfast = 0.25\nwet(u) = (1 + (a abs(u))^n)^(1/n - 1)\nW(u) = dry + (full - dry) wet(u)\nK(u) = fast sqrt(wet(u)) (1 - (1 - wet(u)^(n/(n - 1)))^(1 - 1/n))^2\nq = 0.008 (1 + sin(2 t - 1))\nS = 0.01 exp(-x/0.2)/(1 + (u/5)^2)\ndiff(W(u), t) = diff(K(u) (u_x - 1), x) - S\n-K(u(0,t)) (u_x(0,t) - 1) = q\nu_x(0.5, t) = 0\nu(x, 0) = -2",
    columns: [range("x", 0, 0.5), range("t", 0, 4)], data: { count: 24, sensors: 4, until: 2.5, gap: [1, 1.6] }, network: { layers: 2, steps: 100, algorithm: "Gauss-Newton" },
  }],
];
