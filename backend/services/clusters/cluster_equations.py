"""The equations of a step for the page of the clusters, with the numbers of that step."""

import numpy as np

from core.told import about, equation, line, note


def _far(a, b, value, name, letters="xc", tail=""):
    """The squared distance between two places."""
    p, q = letters
    names = {f"{p}_1": a[0], f"{p}_2": a[1], f"{q}_1{tail}": b[0], f"{q}_2{tail}": b[1]}
    return line(f"{name} = ({p}_1 - {q}_1{tail})^2 + ({p}_2 - {q}_2{tail})^2", value, **names)


def joined(x, centres, labels, i):
    """The nearest centroid of one point."""
    squares = ((x[i] - centres) ** 2).sum(axis=1)
    rows = [
        about(_far(x[i], c, far, f"d_{k}", tail=f"{'abcdefgh'[k - 1]}"), x[i], c, group=k - 1)
        for k, (c, far) in enumerate(zip(centres, squares, strict=True), 1)
    ]
    lead = f"Point {i + 1}: squared distance to every centroid, the nearest one is {labels[i] + 1}"
    return equation(lead, rows, best=int(labels[i]))


def moved(x, centres, old, labels):
    """The centroid that has moved furthest is now the mean of its points."""
    k = int(((centres - old) ** 2).sum(axis=1).argmax())
    held = x[labels == k]
    if not len(held):
        return []
    rows = [
        line(
            f"m_{j + 1} = S_{j + 1}/n",
            centres[k, j],
            **{f"S_{j + 1}": held[:, j].sum(), "n": len(held)},
        )
        for j in (0, 1)
    ]
    lead = f"Centroid {k + 1} moves furthest: S sums the coordinates of its n points"
    return [about(equation(lead, rows), centres[k], old[k], group=k)]


def inertia(x, centres, labels, score):
    """The sum of the squared distances, cluster by cluster."""
    own = ((x - centres[labels]) ** 2).sum(axis=1)
    rows = [
        about(line(f"J_{k + 1}", own[labels == k].sum()), centres[k], group=k)
        for k in range(len(centres))
    ]
    lead = "Inertia: squared distances of the points to their centroids, by cluster"
    told = equation(lead, rows, total=("J", score))
    return told | {"total": about(told["total"], line="inertia")}


def belongs(x, mixture, parts, logs, i):
    """How much of one point belongs to each Gaussian."""
    shares, centres, spreads = mixture
    rows = []
    for k in range(len(shares)):
        if shares[k] <= 0:
            rows.append(line(f"g_{k + 1}", 0.0))
            continue
        (p, q), (_, r) = np.linalg.inv(spreads[k])
        (u, v), size = x[i] - centres[k], np.linalg.det(spreads[k])
        far = p * u * u + 2 * q * u * v + r * v * v
        names = {f"π_{k + 1}": shares[k], f"D_{k + 1}": far, f"V_{k + 1}": size}
        text = f"π_{k + 1}*exp(-D_{k + 1}/2)/(2*pi*sqrt(V_{k + 1}))"
        row = line(text, parts[i, k] * np.exp(logs[i]), **names)
        rows.append(about(row, x[i], centres[k], group=k))
    best = int(parts[i].argmax())
    own = rows[best]["value"]
    return [
        equation(
            f"Density at point {i + 1}: weight π of each component, "
            "squared Mahalanobis distance D, determinant V of its covariance",
            rows,
            total=("g", np.exp(logs[i])),
        ),
        equation(
            f"E-step: probability that it belongs to component {best + 1}",
            about(line("r = h/g", parts[i, best], h=own, g=np.exp(logs[i])), x[i], group=best),
        ),
    ]


def fitted(x, before, mixture, old):
    """The component that has moved furthest, from the memberships of the step before."""
    shares, centres, _ = mixture
    k = int(((centres - old) ** 2).sum(axis=1).argmax())
    size = before[:, k].sum()
    if size <= 0:
        return []
    sums = before[:, k] @ x
    rows = [
        line(f"m_{j + 1} = S_{j + 1}/N", centres[k, j], **{f"S_{j + 1}": sums[j], "N": size})
        for j in (0, 1)
    ]
    lead = f"M-step, component {k + 1}: N sums its memberships, S the points weighted by them"
    told = equation(lead, rows, line("w = N/n", shares[k], N=size, n=len(x)))
    return [about(told, centres[k], old[k], group=k)]


def likely(logs, score):
    lead = "Log-likelihood per point: S sums the logarithm of the density at every point"
    own = line("L = S/n", score, S=logs.sum(), n=len(logs))
    return equation(lead, about(own, line="log-likelihood"))


def visited(x, event, counts, near, enough, order):
    """Why DBSCAN calls a point a core point, a border point or noise."""
    point, reached_from, _group, _what = event
    place = min(enough, len(x)) - 1
    k = int(order[point, place])
    count = int(counts[point])

    def apart(i, name, letter):
        a, b = x[point], x[i]
        names = {"x_1": a[0], "x_2": a[1], f"{letter}_1": b[0], f"{letter}_2": b[1]}
        text = f"{name} = sqrt((x_1 - {letter}_1)^2 + (x_2 - {letter}_2)^2)"
        return about(line(text, np.hypot(*(a - b)), **names), a, b)

    found = []
    if reached_from >= 0:
        lead = f"Distance of point {point + 1} to point {reached_from + 1}, at most ε"
        found.append(equation(lead, apart(reached_from, "e", "b"), note("ε", near)))
    sign = "core point" if count >= enough else "no core point"
    lead = f"Distance to its neighbour number {place + 1}. {count} points lie within ε: {sign}"
    return [*found, equation(lead, apart(k, "d", "a"))]
