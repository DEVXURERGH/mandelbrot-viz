"""Пример использования библиотеки без командной строки.

Рисует три картинки в examples/ — те же, что описаны в README:

    py -3.12 examples/make_examples.py
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mathviz.cli import render, save_png  # noqa: E402
from mathviz.viewport import Viewport  # noqa: E402

OUT = ROOT / "examples"


def make(name, viewport, width_px, height_px, axes=True, **kwargs):
    rgb, stats = render(viewport, width_px, height_px, **kwargs)
    path = save_png(rgb, viewport, str(OUT / name), axes=axes)
    print(f"{name}: внутри {stats['inside_share'] * 100:.1f}% пикселей")
    return path


def main():
    OUT.mkdir(exist_ok=True)

    # 1. Общий вид множества
    make("mandelbrot.png", Viewport(width=3.5, aspect=667 / 1000), 1000, 667,
         max_iter=200)

    # 2. Фрактальная деталь «морской конёк» и плавная раскраска
    make("seahorse.png", Viewport(x_center=-0.7435, y_center=0.1314,
                                  width=0.002, aspect=667 / 1000),
         1000, 667, max_iter=600, smooth=True, cmap="inferno", axes=False)

    # 3. Быстрый черновик — маленькая картинка без осей
    make("small_fast.png", Viewport(width=3.5, aspect=1.0), 400, 400,
         max_iter=80, cmap="viridis", axes=False)


if __name__ == "__main__":
    main()
