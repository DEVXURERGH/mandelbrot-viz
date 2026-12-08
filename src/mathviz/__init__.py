"""mathviz — визуализация математических структур.

Сейчас внутри одна структура: множество Мандельброта.
"""

from .mandelbrot import (
    ESCAPE_RADIUS,
    iteration_grid,
    iterations,
    smooth_iteration_grid,
)
from .viewport import Viewport

__all__ = [
    "ESCAPE_RADIUS",
    "iterations",
    "iteration_grid",
    "smooth_iteration_grid",
    "Viewport",
]

__version__ = "0.1.0"
