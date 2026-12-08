"""Раскраска: счётчик итераций -> цвет пикселя.

Счётчики живут в диапазоне 0..max_iter и распределены очень неравномерно:
почти все вылетевшие точки вылетают за первые 5-10 шагов, а «интересные»
живут сотни итераций. Поэтому перед палитрой значения сжимаются логарифмом,
иначе картинка состоит из двух цветов.
"""

from __future__ import annotations

import matplotlib
import numpy as np


def normalize(values, max_iter=None):
    """Счётчики/плавные глубины -> доли 0..1 по логарифмической шкале.

    ``nan`` (точки внутри множества) остаются ``nan``: их красит отдельно
    :func:`image`.
    """
    v = np.asarray(values, dtype=float)
    if max_iter is None:
        finite = v[np.isfinite(v)]
        max_iter = float(finite.max()) if finite.size else 1.0
    if max_iter < 1:
        raise ValueError("max_iter должен быть >= 1")
    scale = np.log1p(float(max_iter))
    with np.errstate(invalid="ignore"):
        t = np.log1p(np.clip(v, 0.0, None)) / scale
    return np.clip(t, 0.0, 1.0)


def image(values, cmap="magma", max_iter=None, interior_color="black", levels=1024):
    """Превратить карту глубин в RGB-картинку ``(высота, ширина, 3)`` uint8.

    Точки с ``nan`` (внутри множества) получают ``interior_color``.
    ``levels`` — сколько ступеней палитры разложить в таблицу подстановки.
    """
    v = np.asarray(values, dtype=float)
    t = normalize(v, max_iter)

    palette = matplotlib.colormaps[cmap](np.linspace(0.0, 1.0, levels))
    inside = np.isnan(t)
    idx = np.zeros(t.shape, dtype=np.int32)
    idx[~inside] = np.rint(t[~inside] * (levels - 1)).astype(np.int32)

    rgb = np.rint(palette[idx, :3] * 255).astype(np.uint8)
    rgb[inside] = np.rint(
        np.array(matplotlib.colors.to_rgb(interior_color)) * 255
    ).astype(np.uint8)
    return rgb
