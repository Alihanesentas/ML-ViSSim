"""Gives NumPy quicker loops inside a browser, where it comes without a fast matrix product.

They are written in `loops.c`, and `loops.wasm` is what `clang` makes of it with the line at the top
of that file. NumPy itself offers the way to put them in: `PyUFunc_ReplaceLoopBySignature`. From
then on every `a @ b`, `np.exp(a)` or `a + b` of real numbers takes them, and no other file has to
know about it.
"""

import ctypes
from pathlib import Path

import numpy as np
from numpy._core import _multiarray_umath as inside

LOOPS = Path(__file__).with_name("loops.wasm")
REPLACE = 30  # the place of the function in NumPy's list for other programs, which never changes
# The loops of `loops.c`, with how many numbers go in and out. Those of the signs also need the
# loops that NumPy had.
NEW = ((np.matmul, "product", 3), (np.exp, "exponent", 2), (np.tanh, "bend", 2))
SIGNS = (
    (np.add, "sum", 3),
    (np.subtract, "minus", 3),
    (np.multiply, "times", 3),
    (np.divide, "over", 3),
    (np.sqrt, "root", 2),
)


def use_quick_loops() -> bool:
    """Whether it worked. If not, everything is as before, only slower."""
    try:
        loops, python = ctypes.CDLL(str(LOOPS)), ctypes.pythonapi
        python.PyCapsule_GetPointer.restype = ctypes.c_void_p
        python.PyCapsule_GetPointer.argtypes = ctypes.py_object, ctypes.c_char_p
        listed = python.PyCapsule_GetPointer(inside._UFUNC_API, None)
        address = ctypes.cast(listed, ctypes.POINTER(ctypes.c_void_p))[REPLACE]
        pointer = ctypes.POINTER(ctypes.c_void_p)
        takes = ctypes.py_object, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), pointer
        replace = ctypes.PYFUNCTYPE(ctypes.c_int, *takes)(address)
        loops.keep.argtypes, loops.keep.restype = (
            (ctypes.c_int, ctypes.c_int, ctypes.c_void_p),
            None,
        )

        def put(ufunc, loop, kinds):
            """Puts a loop in its place and gives back the one that was there."""
            old = ctypes.c_void_p()
            if replace(ufunc, loop, kinds, ctypes.byref(old)) or not old.value:
                raise ValueError(f"{ufunc} has no such loop")
            return old

        for wide, kind in enumerate((np.float32, np.float64)):
            for sign, (ufunc, name, numbers) in enumerate((*SIGNS, *NEW)):
                kinds = (ctypes.c_int * numbers)(*[np.dtype(kind).num] * numbers)
                loop = ctypes.cast(getattr(loops, f"{name}{32 << wide}"), ctypes.c_void_p)
                if sign < len(SIGNS):
                    # Nothing is added up in between, so the new loop always knows the old one.
                    old = put(ufunc, loop, kinds)
                    loops.keep(wide, sign, old)
                else:
                    put(ufunc, loop, kinds)
        return _right()
    except (AttributeError, OSError, ValueError):
        return False


def _right() -> bool:
    """Whole numbers have only one right product, and only one sum on the way."""
    a, b = np.arange(35.0).reshape(5, 7), np.arange(63.0).reshape(7, 9) % 5
    right = [[sum(x * y for x, y in zip(row, column, strict=True)) for column in b.T] for row in a]
    way = [sum(range(k + 1)) for k in range(35)]
    return all(
        (a.astype(kind) @ b.astype(kind) == right).all()
        and (np.cumsum(a.ravel().astype(kind)) == way).all()
        for kind in (np.float32, float)
    )
