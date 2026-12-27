"""Reads values out of a JSON request and says clearly what is wrong with them."""

import math

import numpy as np
from flask import request

from core.errors import InvalidInput


def json_body() -> dict:
    """The object in the request that is being answered."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise InvalidInput("The request must be a JSON object")
    return body


def text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value:
        raise InvalidInput(f"{key} must be a name")
    return value


def optional_text(body: dict, key: str) -> str:
    value = body.get(key) or ""
    if not isinstance(value, str):
        raise InvalidInput(f"{key} must be text")
    return value


def point(body: dict, key: str) -> np.ndarray:
    value = body.get(key)
    if not isinstance(value, list) or len(value) != 2 or not all(map(_is_number, value)):
        raise InvalidInput(f"{key} must be a list of two numbers")
    return np.array(value, dtype=np.float64)


def points(body: dict, key: str, most: int) -> np.ndarray:
    """A list of points, at least one: the shape is (points, 2)."""
    value = body.get(key)
    if not isinstance(value, list) or not 1 <= len(value) <= most:
        raise InvalidInput(f"{key} must be a list of 1 to {most} points")
    return np.array([point({key: one}, key) for one in value])


def whole_number(body: dict, key: str, default: int, low: int, high: int) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise InvalidInput(f"{key} must be a whole number between {low} and {high}")
    return value


def argument(arguments, key: str, kind: type, default, low, high):
    """A number from the query string."""
    try:
        value = kind(arguments.get(key, default))
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        word = "whole number" if kind is int else "number"
        raise InvalidInput(f"{key} must be a {word} between {low} and {high}")
    return value


def flag(body: dict, key: str, default: bool) -> bool:
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise InvalidInput(f"{key} must be true or false")
    return value


def number(body: dict, key: str, default: float, low: float, high: float) -> float:
    value = body.get(key, default)
    if not _is_number(value) or not low <= value <= high:
        raise InvalidInput(f"{key} must be a number between {low:g} and {high:g}")
    return float(value)


def table(body: dict, key: str) -> dict:
    value = body.get(key) or {}
    if not isinstance(value, dict):
        raise InvalidInput(f"{key} must be an object")
    return value


def one_of(body: dict, key: str, default: str, known) -> str:
    value = body.get(key, default)
    if not isinstance(value, str) or value not in known:
        raise InvalidInput(f"{key} must be one of {', '.join(known)}")
    return value


def some_of(body: dict, key: str, default: tuple, known) -> tuple[str, ...]:
    """At least one of the known names, each at most once, in the order of the known ones."""
    value = body.get(key, list(default))
    good = isinstance(value, list) and all(isinstance(name, str) for name in value)
    if not good or not value or len(set(value)) < len(value) or not set(value) <= set(known):
        raise InvalidInput(f"{key} must hold some of {', '.join(known)}")
    return tuple(name for name in known if name in value)


def sizes(body: dict, key: str, default: tuple, most: int, largest: int) -> tuple[int, ...]:
    """The number of neurons of every hidden layer."""
    value = body.get(key, list(default))
    good = isinstance(value, list) and 1 <= len(value) <= most
    if not good or not all(type(n) is int and 1 <= n <= largest for n in value):
        raise InvalidInput(f"{key} must hold 1 to {most} whole numbers from 1 to {largest}")
    return tuple(value)


def _is_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
