"""Algorithms that choose the length of the step for each variable on its own."""

import numpy as np

from algorithms.base_algorithm import EACH, BaseAlgorithm, Hyperparameter, rated

NOTHING = 0.0
TINY = 1e-8
DECAY = Hyperparameter("weight_decay", "Pull towards 0", 0.01, 0, 1)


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
    formula = "s ← s + slope²\nw ← w − rate · slope / √s"
    description = "Adds up all slopes it has met. Where it was steep, the steps get ever shorter."
    hyperparameters = rated(0.5)

    def step(self, model, data, current_w, iteration, memory):
        slope = model.calculate_gradient_at_point(data, current_w)
        memory["squares"] = memory.get("squares", NOTHING) + slope**2
        return current_w - self.rate(iteration) * slope / (np.sqrt(memory["squares"]) + TINY)


class RMSProp(EvenBowl):
    name = "RMSProp"
    label = "RMSProp"
    formula = "s ← decay · s + (1 − decay) · slope²\nw ← w − rate · slope / √s"
    description = "Divides each step by the usual slope, so steep and flat directions move alike."
    hyperparameters = rated(
        0.05,
        Hyperparameter("decay", "Decay", 0.9, 0, 0.9999),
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
        "s ← decay · s + (1 − decay) · slope²\nstep = −√(d + first) / √(s + first) · slope\n"
        "d ← decay · d + (1 − decay) · step²\nw ← w + rate · step"
    )
    description = (
        "Takes the length of its steps from the steps before. It needs no learning rate, but time "
        "to gather speed."
    )
    hyperparameters = rated(
        1.0,
        Hyperparameter("decay", "Decay", 0.95, 0, 0.9999),
        Hyperparameter("first", "Size of the first steps", 1e-4, 1e-12, 1),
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
        "same sign as before: length · 1.2\nother sign: length · 0.5, and no step\n"
        "w ← w − length · sign(slope)"
    )
    description = (
        "Looks only at the sign of the slope. While it stays, the steps grow; when it turns, the "
        "walk went too far, and they shrink."
    )
    hyperparameters = (
        Hyperparameter("first", "First length", 0.1, 1e-6, 100),
        Hyperparameter("grow", "Longer by", 1.2, 1, 3),
        Hyperparameter("shrink", "Shorter by", 0.5, 0.01, 1),
        Hyperparameter("longest", "Longest step", 50, 1e-6, 1e6),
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
        Hyperparameter("beta1", "Memory of the slope", 0.9, 0, 0.9999),
        Hyperparameter("beta2", "Memory of its size", 0.999, 0, 0.99999),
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
    formula = "m, s ← running means of slope and slope²\nw ← w − rate · m / √s"
    description = "Momentum and RMSProp together. The usual choice for neural networks."


class AdamW(Moments):
    name = "AdamW"
    label = "AdamW"
    formula = "m, s ← as Adam\nw ← w − rate · (m / √s + pull · w)"
    description = (
        "Adam, and in every step the numbers shrink a little towards 0. It comes to rest where "
        "both forces are equal, not at the lowest point. Trains most large language models."
    )
    hyperparameters = (*Moments.hyperparameters[:3], DECAY, *Moments.hyperparameters[3:])

    def pulled(self, step, w):
        return step + self.settings["weight_decay"] * w


class Nadam(Moments):
    name = "Nadam"
    label = "Nadam"
    formula = "m, s ← as Adam\nw ← w − rate · (μ · m + (1 − μ) · slope) / √s"
    description = "Adam that looks ahead as Nesterov does: the newest slope counts twice."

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
    formula = "m, s ← as Adam\nt ← larger of t and s\nw ← w − rate · m / √t"
    description = "Adam that never forgets the steepest slope, so its steps cannot grow again."

    def direction(self, slope, mean, size, taken, memory):
        largest = np.maximum(memory.get("largest", NOTHING), size)
        memory["largest"] = largest
        return super().direction(slope, mean, largest, taken, memory)


class Adamax(Moments):
    name = "Adamax"
    label = "Adamax"
    formula = "m ← as Adam\nu ← larger of β · u and |slope|\nw ← w − rate · m / u"
    description = "Adam that divides by the largest slope of late instead of the usual one."

    def size(self, slope, mean, before, beta2):
        return np.maximum(beta2 * before, np.abs(slope))

    def direction(self, slope, mean, size, taken, memory):
        return mean / (1 - self.settings["beta1"] ** taken) / (size + TINY)


class RAdam(Moments):
    name = "RAdam"
    label = "RAdam"
    formula = "m, s ← as Adam\nw ← w − rate · trust · m / √s"
    description = (
        "At first Adam knows too little about the size of the slopes. RAdam walks without it for "
        "some steps, and then trusts it more and more: a warm-up of its own."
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
    formula = "m ← as Adam\ns ← running mean of (slope − m)²\nw ← w − rate · m / √s"
    description = (
        "Measures how far the slope is from what it expected. Long steps where the ground is as "
        "expected, short ones where it surprises."
    )

    def size(self, slope, mean, before, beta2):
        return beta2 * before + (1 - beta2) * (slope - mean) ** 2 + TINY**2


class Lion(Adaptive):
    name = "Lion"
    label = "Lion"
    formula = "w ← w − rate · sign(β₁ · m + (1 − β₁) · slope)\nm ← β₂ · m + (1 − β₂) · slope"
    description = (
        "Found by a computer search. Both numbers always move by exactly the learning rate, so it "
        "walks along the axes and the diagonals."
    )
    hyperparameters = rated(
        0.03,
        Hyperparameter("beta1", "Weight of the memory", 0.9, 0, 0.9999),
        Hyperparameter("beta2", "Memory of the slope", 0.99, 0, 0.99999),
        Hyperparameter("weight_decay", "Pull towards 0", 0, 0, 1),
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
    formula = "u = m / √s, as Adam\nw ← w − rate · |w| / |u| · u"
    description = (
        "Adam whose steps are a part of the length of w itself: long ones far from 0, short ones "
        "near it. Made for networks that read thousands of rows per step."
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
        "z ← z + slope − (√(n + slope²) − √n) / rate · w\nn ← n + slope²\n"
        "w = the lowest point of all slopes so far, plus the penalties"
    )
    description = (
        "Looks back at all slopes and takes the place that would have been best. With an L1 "
        "penalty a number that hardly helps becomes exactly 0. Known from predicting clicks on ads."
    )
    hyperparameters = (
        Hyperparameter("learning_rate", "Learning rate", 0.5, 1e-6, 1e6),
        Hyperparameter("steady", "Steadiness at first", 1.0, 1e-6, 1e6),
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
