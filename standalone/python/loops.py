"""Gives NumPy quicker loops inside a browser, where it comes without a fast matrix product.

They are written in `loops.c`, and `loops.wasm` is what `clang` makes of it with the line at the top of that
file. NumPy itself offers the way to put them in: `PyUFunc_ReplaceLoopBySignature`. From then on every
`a @ b`, `np.exp(a)` and `np.tanh(a)` of real numbers takes them. No other file has to know about it.
"""

import ctypes
from pathlib import Path

import numpy as np
from numpy._core import _multiarray_umath as inside

LOOPS = Path(__file__).with_name("loops.wasm")
REPLACE = 30  # the place of the function in NumPy's list for other programs, which never changes


def use_quick_loops() -> bool:
    """Whether it worked. If not, everything is as before, only slower."""
    try:
        loops, python = ctypes.CDLL(str(LOOPS)), ctypes.pythonapi
        python.PyCapsule_GetPointer.restype = ctypes.c_void_p
        python.PyCapsule_GetPointer.argtypes = ctypes.py_object, ctypes.c_char_p
        listed = python.PyCapsule_GetPointer(inside._UFUNC_API, None)
        address = ctypes.cast(listed, ctypes.POINTER(ctypes.c_void_p))[REPLACE]
        takes = ctypes.py_object, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p
        replace = ctypes.PYFUNCTYPE(ctypes.c_int, *takes)(address)
        for ufunc, name, numbers in ((np.matmul, "product", 3), (np.exp, "exponent", 2), (np.tanh, "bend", 2)):
            for kind in (np.float32, np.float64):
                kinds = (ctypes.c_int * numbers)(*[np.dtype(kind).num] * numbers)
                loop = getattr(loops, f"{name}{8 * kind().nbytes}")
                if replace(ufunc, ctypes.cast(loop, ctypes.c_void_p), kinds, None):
                    return False
        return _right()
    except (AttributeError, OSError, ValueError):
        return False


def _right() -> bool:
    """Whole numbers have only one right product."""
    a, b = np.arange(35.0).reshape(5, 7), np.arange(63.0).reshape(7, 9) % 5
    right = [[sum(x * y for x, y in zip(row, column, strict=True)) for column in b.T] for row in a]
    return all((a.astype(kind) @ b.astype(kind) == right).all() for kind in (np.float32, float))
