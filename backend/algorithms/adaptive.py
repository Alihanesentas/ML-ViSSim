"""Algorithms that choose the length of the step for each variable on its own."""

import numpy as np

from algorithms.base_algorithm import EACH, BaseAlgorithm, Hyperparameter, rated

NOTHING = 0.0
TINY = 1e-8
DECAY = Hyperparameter("weight_decay", "Weight decay", 0.01, 0, 1)


class Adaptive(BaseAlgorithm):
    """One slope per step, and then every variable is treated alike but on its own."""

    family = EACH
    side_by_side = True


class EvenBowl(Adaptive):
    """Steps against the slope of this place alone, so each one ends at the bottom of a bowl."""

    def bowl(self, model, data, w, slope, after, iteration):
        # As wide in every direction as the length of the step says.
        step = after - w
        return np.diag(-slope / step) if step.all() and slope.all() else None


class AdaGrad(EvenBowl):
    name = "AdaGrad"
    label = "AdaGrad"
    formula = "s ← s + g²\nw ← w − η · g / √s"
    description = (
        "Divides by the sum of all squared gradients so far. The effective learning rate "
        "only decreases."
    )
    hyperparameters = rated(0.5)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        memory["squares"] = memory.get("squares", NOTHING) + slope**2
        return current_w - self.rate(iteration) * slope / (np.sqrt(memory["squares"]) + TINY)


class RMSProp(EvenBowl):
    name = "RMSProp"
    label = "RMSProp"
    formula = "s ← ρ · s + (1 − ρ) · g²\nw ← w − η · g / √s"
    description = (
        "Divides by a running average of the gradient size, so steep and flat directions get "
        "similar steps."
    )
    hyperparameters = rated(
        0.05,
        Hyperparameter("decay", "Decay ρ", 0.9, 0, 0.9999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        decay = self.settings["decay"]
        squares = decay * memory.get("squares", NOTHING) + (1 - decay) * slope**2
        memory["squares"] = squares
        return current_w - self.rate(iteration) * slope / (np.sqrt(squares) + TINY)


class Adadelta(EvenBowl):
    name = "Adadelta"
    label = "Adadelta"
    formula = (
        "s ← ρ · s + (1 − ρ) · g²\nstep = −√(d + ε) / √(s + ε) · g\nd ← ρ · d + (1 − ρ) · "
        "step²\nw ← w + η · step"
    )
    description = (
        "Scales the step with the size of the previous steps. No learning rate to tune, but "
        "a slow start."
    )
    hyperparameters = rated(
        1.0,
        Hyperparameter("decay", "Decay ρ", 0.95, 0, 0.9999),
        Hyperparameter("first", "Initial step size ε", 1e-4, 1e-12, 1),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        decay, first = self.settings["decay"], self.settings["first"]
        squares = decay * memory.get("squares", NOTHING) + (1 - decay) * slope**2
        before = memory.get("steps", NOTHING)
        step = -np.sqrt(before + first) / np.sqrt(squares + first) * slope
        memory.update(squares=squares, steps=decay * before + (1 - decay) * step**2)
        return current_w + self.rate(iteration) * step


class RProp(EvenBowl):
    name = "RProp"
    label = "Rprop"
    formula = (
        "same sign as before: length · 1.2\nsign change: length · 0.5, and no step\nw ← w − "
        "length · sign(g)"
    )
    description = (
        "Uses only the sign of the gradient. Steps grow while the sign stays the same and "
        "shrink when it changes."
    )
    hyperparameters = (
        Hyperparameter("first", "Initial step size", 0.1, 1e-6, 100),
        Hyperparameter("grow", "Increase factor", 1.2, 1, 3),
        Hyperparameter("shrink", "Decrease factor", 0.5, 0.01, 1),
        Hyperparameter("longest", "Maximum step size", 50, 1e-6, 1e6),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        settings = self.settings
        same = np.sign(slope) * np.sign(memory.get("slope", NOTHING))
        change = np.where(same > 0, settings["grow"], np.where(same < 0, settings["shrink"], 1.0))
        length = np.clip(memory.get("length", settings["first"]) * change, 0, settings["longest"])
        # After a turn the slope is forgotten, so that the next step goes ahead again.
        slope = np.where(same < 0, 0.0, slope)
        memory.update(slope=slope, length=length)
        return current_w - length * np.sign(slope)


class Moments(Adaptive):
    """What Adam and its relatives share: running means of the slope and of its size."""

    rule: str
    hyperparameters = rated(
        0.2,
        Hyperparameter("beta1", "β₁ (momentum)", 0.9, 0, 0.9999),
        Hyperparameter("beta2", "β₂ (squared gradient)", 0.999, 0, 0.99999),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        beta1, beta2 = self.settings["beta1"], self.settings["beta2"]
        mean = beta1 * memory.get("mean", NOTHING) + (1 - beta1) * slope
        size = self.size(slope, mean, memory.get("squares", NOTHING), beta2)
        # Counted from the first step with an empty memory, not from the start of the run.
        taken = memory.get("taken", np.zeros(1)) + 1
        memory.update(mean=mean, squares=size, taken=taken)
        step = self.direction(slope, mean, size, float(taken[0]), memory)
        return current_w - self.rate(iteration) * self.pulled(step, current_w)

    def size(self, slope, mean, before, beta2):
        """The running mean of the squares."""
        return beta2 * before + (1 - beta2) * slope**2

    def direction(self, slope, mean, size, taken, memory):
        """Where to go for a learning rate of 1. Both averages start at 0 and are too small at
        first, which is made up for here."""
        beta1, beta2 = self.settings["beta1"], self.settings["beta2"]
        return mean / (1 - beta1**taken) / (np.sqrt(size / (1 - beta2**taken)) + TINY)

    def pulled(self, step, w):
        return step


class Adam(Moments):
    name = "Adam"
    label = "Adam"
    formula = "m, s ← running averages of g and g²\nw ← w − η · m / √s"
    description = "Momentum combined with RMSProp. The default choice for neural networks."


class AdamW(Moments):
    name = "AdamW"
    label = "AdamW"
    formula = "m, s ← as in Adam\nw ← w − η · (m / √s + λ · w)"
    description = (
        "Adam with weight decay applied directly to the weights. It converges where decay "
        "and gradient balance, not exactly at the minimum. Used to train most large language "
        "models."
    )
    hyperparameters = (*Moments.hyperparameters[:3], DECAY, *Moments.hyperparameters[3:])

    def pulled(self, step, w):
        return step + self.settings["weight_decay"] * w


class Nadam(Moments):
    name = "Nadam"
    label = "Nadam"
    formula = "m, s ← as in Adam\nw ← w − η · (μ · m + (1 − μ) · g) / √s"
    description = "Adam with Nesterov momentum: the newest gradient has a higher weight."

    def direction(self, slope, mean, size, taken, memory):
        beta2 = self.settings["beta2"]
        # As its author has it: the weight of the memory grows slowly from half its value.
        now, next_one = (
            self.settings["beta1"] * (1 - 0.5 * 0.96 ** (t * 0.004)) for t in (taken, taken + 1)
        )
        product = float(memory.get("product", np.ones(1))[0]) * now
        memory["product"] = np.array([product])
        ahead = (1 - now) * slope / (1 - product) + next_one * mean / (1 - product * next_one)
        return ahead / (np.sqrt(size / (1 - beta2**taken)) + TINY)


class AMSGrad(Moments):
    name = "AMSGrad"
    label = "AMSGrad"
    formula = "m, s ← as in Adam\nt ← max(t, s)\nw ← w − η · m / √t"
    description = (
        "Adam with the maximum of all past s instead of the current one, so the effective "
        "learning rate cannot grow again."
    )

    def direction(self, slope, mean, size, taken, memory):
        largest = np.maximum(memory.get("largest", NOTHING), size)
        memory["largest"] = largest
        return super().direction(slope, mean, largest, taken, memory)


class Adamax(Moments):
    name = "Adamax"
    label = "Adamax"
    formula = "m ← as in Adam\nu ← max(β · u, |g|)\nw ← w − η · m / u"
    description = "Adam with a running maximum of the gradient size instead of the running average."

    def size(self, slope, mean, before, beta2):
        return np.maximum(beta2 * before, np.abs(slope))

    def direction(self, slope, mean, size, taken, memory):
        return mean / (1 - self.settings["beta1"] ** taken) / (size + TINY)


class RAdam(Moments):
    name = "RAdam"
    label = "RAdam"
    formula = "m, s ← as in Adam\nw ← w − η · r · m / √s"
    description = (
        "In the first steps Adam’s estimate of the gradient size is unreliable. RAdam leaves "
        "it out at first and then phases it in, which acts like a built-in warm-up."
    )
    hyperparameters = (rated(0.05)[0], *Moments.hyperparameters[1:])

    def direction(self, slope, mean, size, taken, memory):
        beta1, beta2 = self.settings["beta1"], self.settings["beta2"]
        most = 2 / (1 - beta2) - 1
        known = most - 2 * taken * beta2**taken / (1 - beta2**taken)
        if known <= 5:
            return mean / (1 - beta1**taken)
        trust = (known - 4) / (most - 4) * (known - 2) / (most - 2) * most / known
        return np.sqrt(trust) * super().direction(slope, mean, size, taken, memory)


class AdaBelief(Moments):
    name = "AdaBelief"
    label = "AdaBelief"
    formula = "m ← as in Adam\ns ← running average of (g − m)²\nw ← w − η · m / √s"
    description = (
        "Divides by the deviation of the gradient from its running mean. Large steps where "
        "the gradient is predictable, small ones where it is not."
    )

    def size(self, slope, mean, before, beta2):
        return beta2 * before + (1 - beta2) * (slope - mean) ** 2 + TINY**2


class Lion(Adaptive):
    name = "Lion"
    label = "Lion"
    formula = "w ← w − η · sign(β₁ · m + (1 − β₁) · g)\nm ← β₂ · m + (1 − β₂) · g"
    description = (
        "Found by an automated program search. Every weight changes by exactly the learning "
        "rate, so the path runs along the axes and diagonals."
    )
    hyperparameters = rated(
        0.03,
        Hyperparameter("beta1", "β₁ (weight of the momentum)", 0.9, 0, 0.9999),
        Hyperparameter("beta2", "β₂ (momentum decay)", 0.99, 0, 0.99999),
        Hyperparameter("weight_decay", "Weight decay", 0, 0, 1),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        beta1, beta2 = self.settings["beta1"], self.settings["beta2"]
        before = memory.get("mean", NOTHING)
        memory["mean"] = beta2 * before + (1 - beta2) * slope
        step = np.sign(beta1 * before + (1 - beta1) * slope)
        return current_w - self.rate(iteration) * (step + self.settings["weight_decay"] * current_w)


class LAMB(Moments):
    name = "LAMB"
    label = "LAMB"
    formula = "u = m / √s, as in Adam\nw ← w − η · |w| / |u| · u"
    description = (
        "Adam with step lengths proportional to the norm of the weights. Designed for very "
        "large batches."
    )
    hyperparameters = (
        rated(0.1)[0],
        *Moments.hyperparameters[1:],
    )

    def pulled(self, step, w):
        # Both numbers are one layer here. At 0 there is no length to go by.
        length, long = np.linalg.norm(w, axis=0), np.linalg.norm(step, axis=0)
        usable = (length > 0) & (long > 0)
        return step * np.where(usable, length / np.where(long > 0, long, 1.0), 1.0)


class FTRL(Adaptive):
    name = "FTRL"
    label = "FTRL-Proximal"
    formula = (
        "z ← z + g − (√(n + g²) − √n) / η · w\nn ← n + g²\nw = minimizer of all past "
        "gradients plus the penalties"
    )
    description = (
        "Follow the regularized leader: minimizes the sum of all past linearized losses. "
        "With an L1 penalty, unimportant weights become exactly 0. Known from click "
        "prediction for ads."
    )
    hyperparameters = (
        Hyperparameter("learning_rate", "Learning rate", 0.5, 1e-6, 1e6),
        Hyperparameter("steady", "β (initial damping)", 1.0, 1e-6, 1e6),
        Hyperparameter("l1", "L1 penalty", 0, 0, 1000),
        Hyperparameter("l2", "L2 penalty", 0, 0, 1000),
    )

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        rate, steady, l1, l2 = (self.settings[h.name] for h in self.hyperparameters)
        squares = memory.get("squares", np.zeros_like(slope))
        # It begins as if the slopes so far had led to the start. The L1 penalty is no part of that,
        # or it could never bring a number to 0.
        begun = -current_w * (steady / rate + l2)
        z, more = memory.get("z", begun), squares + slope**2
        z = z + slope - (np.sqrt(more) - np.sqrt(squares)) / rate * current_w
        memory.update(z=z, squares=more)
        over = np.maximum(np.abs(z) - l1, 0.0)
        return -np.sign(z) * over / ((steady + np.sqrt(more)) / rate + l2)
