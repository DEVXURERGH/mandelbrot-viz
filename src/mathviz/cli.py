"""Командная строка: собрать картинку множества Мандельброта по параметрам.

Примеры:

    py -3.12 main.py -o examples/mandelbrot.png
    py -3.12 main.py --center -0.7435 0.1314 --width 0.001 --max-iter 800 \\
                     --smooth --cmap inferno -o examples/seahorse.png
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from .colors import image
from .mandelbrot import ESCAPE_RADIUS, iteration_grid, smooth_iteration_grid
from .viewport import DEFAULT_ASPECT, DEFAULT_CENTER, DEFAULT_WIDTH, Viewport


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mandelbrot-viz",
        description="Визуализация множества Мандельброта с настраиваемыми параметрами.",
    )
    p.add_argument("--center", nargs=2, type=float, metavar=("X", "Y"),
                   default=list(DEFAULT_CENTER),
                   help="центр кадра на комплексной плоскости (по умолчанию -0.75 0)")
    p.add_argument("--width", type=float, default=DEFAULT_WIDTH,
                   help="ширина кадра в математических единицах (меньше = ближе)")
    p.add_argument("--size", default="1200x800", metavar="WxH",
                   help="размер картинки в пикселях, например 1200x800")
    p.add_argument("--max-iter", type=int, default=200,
                   help="максимальное число итераций на точку")
    p.add_argument("--escape-radius", type=float, default=ESCAPE_RADIUS,
                   help="радиус вылета R")
    p.add_argument("--smooth", action="store_true",
                   help="плавная раскраска (убирает полосы на границе)")
    p.add_argument("--cmap", default="magma", help="палитра matplotlib")
    p.add_argument("--interior-color", default="black",
                   help="цвет точек внутри множества")
    p.add_argument("-o", "--output", default="mandelbrot.png",
                   help="файл с картинкой (PNG)")
    p.add_argument("--no-axes", action="store_true",
                   help="не рисовать оси и подписи координат")
    return p


def parse_size(text):
    try:
        w, h = text.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise SystemExit("--size ожидает формат WxH, например 1200x800")
    if w < 1 or h < 1:
        raise SystemExit("--size: ширина и высота должны быть >= 1")
    return w, h


def render(viewport, width_px, height_px, max_iter=200, escape_radius=ESCAPE_RADIUS,
           smooth=False, cmap="magma", interior_color="black"):
    """Посчитать картинку: возвращает RGB-массив и статистику."""
    grid = viewport.complex_grid(width_px, height_px)
    if smooth:
        values = smooth_iteration_grid(grid, max_iter=max_iter,
                                       escape_radius=escape_radius)
    else:
        counts = iteration_grid(grid, max_iter=max_iter, escape_radius=escape_radius)
        values = np_where_inside(counts, max_iter)
    rgb = image(values, cmap=cmap, max_iter=max_iter, interior_color=interior_color)
    inside = float(np.mean(np.isnan(np.asarray(values, dtype=float))))
    return rgb, {"inside_share": inside, "width": viewport.width, "max_iter": max_iter}


def np_where_inside(counts, max_iter):
    """Точки, не вылетевшие за max_iter шагов, помечаем nan (внутри множества)."""
    values = np.asarray(counts, dtype=float)
    values[counts >= max_iter] = np.nan
    return values


def save_png(rgb, viewport, path, dpi=100, axes=True):
    """Сохранить RGB-массив в PNG с осями в математических координатах."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    height_px, width_px = rgb.shape[:2]
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi,
                     facecolor="#101014")
    ax = fig.add_axes([0.075, 0.09, 0.91, 0.85] if axes else [0, 0, 1, 1])
    ax.imshow(rgb, extent=viewport.bounds, origin="upper", interpolation="nearest",
              aspect="equal")
    if axes:
        ax.set_facecolor("#101014")
        ax.set_xlabel("Re c", color="#d8d8e0")
        ax.set_ylabel("Im c", color="#d8d8e0")
        ax.tick_params(colors="#b8b8c4", labelcolor="#b8b8c4")
        for spine in ax.spines.values():
            spine.set_color("#3a3a44")
        ax.set_title(
            f"Множество Мандельброта: центр ({viewport.x_center:.6g}, "
            f"{viewport.y_center:.6g}), ширина {viewport.width:.4g}",
            fontsize=11,
            color="#e6e6f0",
        )
    else:
        ax.set_axis_off()

    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="#101014")
    plt.close(fig)
    return path


def main(argv=None):
    args = build_parser().parse_args(argv)
    width_px, height_px = parse_size(args.size)

    viewport = Viewport(
        x_center=args.center[0],
        y_center=args.center[1],
        width=args.width,
        aspect=height_px / width_px,
    )

    t0 = time.perf_counter()
    rgb, stats = render(viewport, width_px, height_px, max_iter=args.max_iter,
                        escape_radius=args.escape_radius, smooth=args.smooth,
                        cmap=args.cmap, interior_color=args.interior_color)
    elapsed = time.perf_counter() - t0

    path = save_png(rgb, viewport, args.output, axes=not args.no_axes)
    print(f"Готово: {path}")
    print(f"  кадр:       x = [{viewport.xlim[0]:.6g}, {viewport.xlim[1]:.6g}], "
          f"y = [{viewport.ylim[0]:.6g}, {viewport.ylim[1]:.6g}]")
    print(f"  итераций:   {args.max_iter}, палитра: {args.cmap}, "
          f"smooth: {'да' if args.smooth else 'нет'}")
    print(f"  внутри:     {stats['inside_share'] * 100:.1f}% пикселей")
    print(f"  время:      {elapsed:.2f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
