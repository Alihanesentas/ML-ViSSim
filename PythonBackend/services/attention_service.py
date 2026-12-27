"""Trains a small transformer on a task and reads out what it looks at, symbol by symbol."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from models.transformer import Shape, Transformer, surprise
from services.sequence_tasks import TASKS, Batch, Text

BATCH = 64
MOST_MOMENTS = 40


@dataclass(frozen=True)
class Plan:
    """Everything that decides how a training goes. The same plan gives the same numbers."""

    task: str = "reverse"
    length: int = 8
    symbols: int = 8
    layers: int = 1
    heads: int = 2
    width: int = 32
    network: bool = False
    positions: bool = True
    rate: float = 0.003
    steps: int = 300
    seed: int = 0
    text: str = ""


class Course:
    """A plan with its task, its sequences and its transformer."""

    def __init__(self, plan: Plan):
        self.plan = plan
        kind = TASKS[plan.task]
        self.task = kind(plan.length, plan.text if kind is Text else plan.symbols)
        self.net = Transformer(
            Shape(
                len(self.task.alphabet),
                self.task.places,
                plan.layers,
                plan.heads,
                plan.width,
                plan.network,
                plan.positions,
            )
        )

    @cached_property
    def lessons(self):
        return self.task.lessons(self.plan.seed)

    @property
    def work(self) -> float:
        """About how many multiplications the training needs."""
        plan, places = self.plan, self.task.places
        tables = self.net.count + plan.layers * plan.width * places
        return plan.steps * BATCH * places * tables

    def train(
        self, go_on: Callable[[float], bool], keep: Callable[[int, np.ndarray], None]
    ) -> bool:
        """Adam, with a rate that rises at first and fades out at the end. False if it diverged."""
        plan, net, rng = self.plan, self.net, np.random.default_rng(self.plan.seed)
        numbers = net.begin(rng).astype(np.float32)
        speed, size = np.zeros_like(numbers), np.zeros_like(numbers)
        moments = set(moments_of(plan.steps))
        keep(0, numbers.copy())
        for step in range(1, plan.steps + 1):
            drawn = self.lessons.draw(rng, BATCH)
            with np.errstate(over="ignore", invalid="ignore"):
                loss, slope = net.slope(numbers, drawn.tokens, drawn.asked)
                speed = 0.9 * speed + 0.1 * slope
                size = 0.999 * size + 0.001 * slope**2
                even = np.sqrt(size / (1 - 0.999**step)) + 1e-8
                numbers = numbers - rate_at(plan, step) * speed / (1 - 0.9**step) / even
            if not np.isfinite(loss) or not np.isfinite(numbers).all():
                return False
            if step in moments:
                keep(step, numbers.copy())
            if not go_on(loss):
                break
        return True

    def exam(self, numbers: np.ndarray, heads=None) -> dict:
        """How it does on the sequences it has never seen. `heads` weighs every head: 0 is off."""
        batch = self.lessons.kept_back
        given, wanted = batch.tokens[:, :-1], batch.tokens[:, 1:]
        logits = self.net.read(numbers, given, heads).logits
        right = logits.argmax(axis=-1) == wanted
        whole = bool(batch.asked.all())
        return {
            "loss": float(surprise(logits, wanted)[batch.asked].mean()),
            "right": float(right[batch.asked].mean()),
            # An answer counts if every symbol of it is right. A text has no answers.
            "answers": None if whole else float((right | ~batch.asked).all(axis=1).mean()),
        }

    def heads(self, numbers: np.ndarray) -> list[list[dict]]:
        """For every head of every layer: where it looks, and what happens without it."""
        batch: Batch = self.lessons.kept_back
        given, wanted = batch.tokens[:, :-1], batch.tokens[:, 1:]
        attention = self.net.read(numbers, given).attention
        holds_answer = given[:, None, :] == wanted[:, :, None]
        places, shape = np.arange(1, given.shape[1]), self.net.shape
        found = []
        for k, weights in enumerate(attention):
            row = []
            for h in range(shape.heads):
                on = np.ones((shape.layers, shape.heads))
                on[k, h] = 0
                looks = weights[:, h]
                row.append(
                    {
                        # Mean weight on the places that hold the symbol to be written next.
                        "answer": float((looks * holds_answer).sum(axis=-1)[batch.asked].mean()),
                        "before": float(looks[:, places, places - 1].mean()),
                        "without": self.exam(numbers, on),
                    }
                )
            found.append(row)
        return found

    def write(self, numbers: np.ndarray, given: np.ndarray, heads=None) -> dict:
        """Let it write behind `given`, always the likeliest symbol, and keep all it looked at."""
        numbers, tokens = numbers.astype(np.float64), list(map(int, given))
        while len(tokens) <= self.task.places:
            reading = self.net.read(numbers, np.array([tokens]), heads)
            tokens.append(int(reading.logits[0, -1].argmax()))
        # A place never looks ahead, so the last pass holds what was seen in every one before.
        logits = reading.logits[0]
        chances = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return {
            "written": tokens[len(given) :],
            "chances": chances / chances.sum(axis=-1, keepdims=True),  # (reading, symbols)
            "attention": np.concatenate(reading.attention),  # (layers, heads, reading, read)
        }

    def map_of_symbols(self, all_numbers: list[np.ndarray]) -> dict:
        """The symbols and the places as points, along the two main directions of the last ones."""
        maps = {}
        for name in ("symbols", "places") if self.plan.positions else ("symbols",):
            tables = [self.net.parts(n)[name].astype(np.float64) for n in all_numbers]
            if name == "symbols" and self.task.unread:
                tables = [table[: -self.task.unread] for table in tables]
            tables = [table - table.mean(axis=0) for table in tables]
            directions = np.linalg.svd(tables[-1], full_matrices=False)[2][:2]
            points = [table @ directions.T for table in tables]
            maps[name] = {
                "points": [p.tolist() for p in points],
                # The share of the squared distances from the middle that this plane shows.
                "explained": [
                    float((p**2).sum() / (t**2).sum()) for p, t in zip(points, tables, strict=True)
                ],
            }
        return maps


def rate_at(plan: Plan, step: int) -> np.float32:
    rise = min(1.0, step / max(1, plan.steps // 20))
    fade = 0.5 + 0.5 * np.cos(np.pi * (step - 1) / plan.steps)
    return np.float32(plan.rate * rise * fade)


def moments_of(steps: int) -> Iterator[int]:
    """When to keep the numbers. Most happens early, so the first steps are not left out."""
    if steps < MOST_MOMENTS:
        return iter(range(steps + 1))
    early = np.geomspace(1, steps, MOST_MOMENTS // 2)
    even = np.linspace(0, steps, MOST_MOMENTS // 2)
    return iter(sorted({*np.concatenate([early, even]).round().astype(int).tolist()}))
