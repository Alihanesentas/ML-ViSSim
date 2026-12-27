"""Algorithms that follow the slope, each written out as one short function.

They are written a second time on purpose, without anything of the app: a notebook holds the same
lines, the page shows them with their numbers, and the tests compare them with the app.
Every function gives back one position after the other.
"""

from itertools import count

import numpy as np

TINY = 1e-8


def gradient_descent(w, slope, rate):
    for t in count(1):
        g = slope(w)
        w = w - rate(t) * g
        yield w


def stochastic_gradient_descent(w, slope_of, rows, rate):
    for t in count(1):
        g = slope_of(rows(t), w)  # the slope of a few rows alone
        w = w - rate(t) * g
        yield w


def averaged_sgd(w, slope_of, rows, rate, begin):
    v = w
    for t in count(1):
        g = slope_of(rows(t), v)  # the slope of a few rows alone
        v = v - rate(t) * g  # the small ball
        n = max(t - begin, 1)  # how many places the mean holds
        w = w + (v - w) / n  # the mean of them
        yield w


def momentum_descent(w, slope, rate, momentum):
    v = np.zeros(2)
    for t in count(1):
        g = slope(w)
        v = momentum * v - rate(t) * g  # a part of the last step stays
        w = w + v
        yield w


def nesterov(w, slope, rate, momentum):
    v = np.zeros(2)
    for t in count(1):
        g = slope(w + momentum * v)  # where the last step alone would lead
        v = momentum * v - rate(t) * g
        w = w + v
        yield w


def sharpness_aware(w, slope, rate, reach):
    for t in count(1):
        g = slope(w)
        u = w + reach * g / (np.linalg.norm(g) or 1.0)  # a little uphill
        h = slope(u)
        w = w - rate(t) * h
        yield w


def adagrad(w, slope, rate):
    s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        s = s + g**2
        w = w - rate(t) * g / (np.sqrt(s) + TINY)
        yield w


def rmsprop(w, slope, rate, decay):
    s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        s = decay * s + (1 - decay) * g**2
        w = w - rate(t) * g / (np.sqrt(s) + TINY)
        yield w


def adadelta(w, slope, rate, decay, first):
    s = d = np.zeros(2)
    for t in count(1):
        g = slope(w)
        s = decay * s + (1 - decay) * g**2
        step = -np.sqrt(d + first) / np.sqrt(s + first) * g
        d = decay * d + (1 - decay) * step**2
        w = w + rate(t) * step
        yield w


def rprop(w, slope, first, grow, shrink, longest):
    before, length = np.zeros(2), np.full(2, first)
    for _t in count(1):
        g = slope(w)
        same = np.sign(g) * np.sign(before)  # 1: the same way as before, −1: it has turned
        length = length * np.where(same > 0, grow, np.where(same < 0, shrink, 1.0))
        length = np.minimum(length, longest)
        before = np.where(same < 0, 0.0, g)  # after a turn it waits for one step
        w = w - length * np.sign(before)
        yield w


def adam(w, slope, rate, beta1, beta2):
    m = s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)  # both means begin at 0 and are too small at first
        s_hat = s / (1 - beta2**t)
        w = w - rate(t) * m_hat / (np.sqrt(s_hat) + TINY)
        yield w


def adamw(w, slope, rate, beta1, beta2, weight_decay):
    m = s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        s_hat = s / (1 - beta2**t)
        w = w - rate(t) * (m_hat / (np.sqrt(s_hat) + TINY) + weight_decay * w)
        yield w


def nadam(w, slope, rate, beta1, beta2):
    m = s = np.zeros(2)
    product = 1.0
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        now = beta1 * (1 - 0.5 * 0.96 ** (0.004 * t))  # the memory grows slowly
        later = beta1 * (1 - 0.5 * 0.96 ** (0.004 * (t + 1)))
        product = product * now
        ahead = (1 - now) * g / (1 - product) + later * m / (1 - product * later)
        s_hat = s / (1 - beta2**t)
        w = w - rate(t) * ahead / (np.sqrt(s_hat) + TINY)
        yield w


def amsgrad(w, slope, rate, beta1, beta2):
    m = s = largest = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        largest = np.maximum(largest, s)  # never forgets the steepest place
        m_hat = m / (1 - beta1**t)
        s_hat = largest / (1 - beta2**t)
        w = w - rate(t) * m_hat / (np.sqrt(s_hat) + TINY)
        yield w


def adamax(w, slope, rate, beta1, beta2):
    m = u = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        u = np.maximum(beta2 * u, np.abs(g))
        m_hat = m / (1 - beta1**t)
        w = w - rate(t) * m_hat / (u + TINY)
        yield w


def radam(w, slope, rate, beta1, beta2):
    m = s = np.zeros(2)
    most = 2 / (1 - beta2) - 1
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        known = most - 2 * t * beta2**t / (1 - beta2**t)  # how much s can be trusted
        if known <= 5:
            w = w - rate(t) * m_hat  # not yet: it walks without s
        else:
            trust = np.sqrt((known - 4) / (most - 4) * (known - 2) / (most - 2) * most / known)
            s_hat = s / (1 - beta2**t)
            w = w - rate(t) * trust * m_hat / (np.sqrt(s_hat) + TINY)
        yield w


def adabelief(w, slope, rate, beta1, beta2):
    m = s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * (g - m) ** 2 + TINY**2  # how much the slope surprises
        m_hat = m / (1 - beta1**t)
        s_hat = s / (1 - beta2**t)
        w = w - rate(t) * m_hat / (np.sqrt(s_hat) + TINY)
        yield w


def lion(w, slope, rate, beta1, beta2, weight_decay):
    m = np.zeros(2)
    for t in count(1):
        g = slope(w)
        way = np.sign(beta1 * m + (1 - beta1) * g)
        m = beta2 * m + (1 - beta2) * g
        w = w - rate(t) * (way + weight_decay * w)
        yield w


def lamb(w, slope, rate, beta1, beta2):
    m = s = np.zeros(2)
    for t in count(1):
        g = slope(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        s_hat = s / (1 - beta2**t)
        u = m_hat / (np.sqrt(s_hat) + TINY)
        size = np.linalg.norm(w) / (np.linalg.norm(u) or 1.0) or 1.0  # the step fits w
        w = w - rate(t) * size * u
        yield w


def ftrl(w, slope, learning_rate, steady, l1, l2):
    n, z = np.zeros(2), -w * (steady / learning_rate + l2)
    for _t in count(1):
        g = slope(w)
        z = z + g - (np.sqrt(n + g**2) - np.sqrt(n)) / learning_rate * w
        n = n + g**2
        over = np.maximum(np.abs(z) - l1, 0.0)  # what is left after the L1 penalty
        w = -np.sign(z) * over / ((steady + np.sqrt(n)) / learning_rate + l2)
        yield w
