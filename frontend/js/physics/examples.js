// What the page can begin with. Each is only what somebody could type and choose here: a name, what is to be seen, and the plan.
const range = (name, low, high) => ({ name, low, high });

export const USUAL = {
  text: "", world: "", columns: [], small: 0, sought: {}, terms: null, shown: "",
  data: { kind: "made", count: 12, noise: 0.05, sensors: 0, seed: 0, until: null, gap: null, share: 0.2 },
  network: { neurons: 12, layers: 1, seed: 0, steps: 400, algorithm: "L-BFGS", rate: 0.01 },
};

export const EXAMPLES = [
  ["A spring, seen for a short time", "Twelve measurements, none in the gap and none after 3.5. Between them every network does well. Where nothing was measured, only the one that knows the equation is right.", {
    text: "u'' + 0.6u' + 4u = 0\nu(0) = 1\nu'(0) = 0", columns: [range("t", 0, 6)], data: { until: 3.5, gap: [1.2, 2.2] },
  }],
  ["The wrong equation", "A pendulum with friction swings. The networks are told of a spring without friction. A hundred measurements know better, so among them the equation does harm. After the last one even a wrong equation can be better than none.", {
    text: "u'' + 4u = 0\nu(0) = 2\nu'(0) = 0", world: "u'' + 0.4u' + 4 sin(u) = 0\nu(0) = 2\nu'(0) = 0", columns: [range("t", 0, 8)], data: { count: 100, until: 6 },
  }],
  ["A cup that cools, with an unknown rate", "The law of Newton: the hotter, the faster it cools. Nobody knows k or the temperature of the room. Both are learned with the curve, and the forecast is only as good as they are.", {
    text: "u' = -k (u - room)\nk = 0.35\nroom = 21", columns: [range("t", 0, 12)], sought: { k: 1, room: 10 }, data: { count: 10, until: 5, noise: 0.03 }, world: "u' = -k (u - room)\nk = 0.35\nroom = 21\nu(0) = 88",
  }],
  ["Hunters and prey, only the prey is counted", "Two equations with two unknown functions, and nobody has ever seen the hunters v. Measurements alone say nothing about them. The equations do, because the prey is eaten by them.", {
    text: "u' = u - u v\nv' = u v - v\nu(0) = 1.5\nv(0) = 0.5\nu = yu", columns: [range("t", 0, 6)], data: { count: 15, until: 4 }, shown: "v",
  }],
  ["Growth to a limit", "Seen only while it is small, growth looks endless. The equation knows of the limit, and the measurements say when it comes.", {
    text: "u' = r u (1 - u/K)\nr = 1.4\nK = 8", world: "u' = r u (1 - u/K)\nr = 1.4\nK = 8\nu(0) = 0.4", columns: [range("t", 0, 6)], data: { count: 12, until: 2.4, noise: 0.02 },
  }],
  ["Heat that changes its own way", "A rod conducts better where it is warmer: K(u) is a function of your own. It is heated on the left by a rhythm q. Thirty measurements at four places.", {
    text: "K(u) = 0.1 + 0.3 u\nq = 0.15 (1 + sin(4 t))\nu_t = diff(K(u) u_x, x)\n-K(u(0,t)) u_x(0,t) = q\nu(1, t) = 0\nu(x, 0) = 0", columns: [range("x", 0, 1), range("t", 0, 2)], data: { count: 30, sensors: 4, until: 1.2 },
  }],
  ["A wave that becomes steep", "The equation of Burgers, a small model of a flow. High places move faster than low ones.", {
    text: "u_t + u u_x = 0.1 u_xx\nu(0, t) = 0\nu(1, t) = 0\nu(x, 0) = sin(pi x)", columns: [range("x", 0, 1), range("t", 0, 1)], data: { count: 20, until: 0.6 },
  }],
  ["Flow through a porous ground", "A hard one: the ground lets more through the wetter it is, over several powers of ten. All of it is typed in: two curves, a changing inflow, a sink, and a flow through the upper edge. Gauss–Newton can do it where the others take very long.", {
    text: "dry = 0.078\nfull = 0.43\na = 3.6\nn = 1.56\nfast = 0.25\nwet(u) = (1 + (a abs(u))^n)^(1/n - 1)\nW(u) = dry + (full - dry) wet(u)\nK(u) = fast sqrt(wet(u)) (1 - (1 - wet(u)^(n/(n - 1)))^(1 - 1/n))^2\nq = 0.008 (1 + sin(2 t - 1))\nS = 0.01 exp(-x/0.2)/(1 + (u/5)^2)\ndiff(W(u), t) = diff(K(u) (u_x - 1), x) - S\n-K(u(0,t)) (u_x(0,t) - 1) = q\nu_x(0.5, t) = 0\nu(x, 0) = -2",
    columns: [range("x", 0, 0.5), range("t", 0, 4)], data: { count: 24, sensors: 4, until: 2.5, gap: [1, 1.6] }, network: { layers: 2, steps: 100, algorithm: "Gauss-Newton" },
  }],
];
