"""Множество Мандельброта: только математика, без картинок.

Точка c принадлежит множеству, если последовательность

    z0 = 0,   z(n+1) = z(n)^2 + c

остаётся ограниченной. Известно, что как только |z(n)| > 2, дальше она уже
не вернётся и уходит в бесконечность. Поэтому «глубина» точки — это номер
итерации n, на которой |z(n)| впервые превысило радиус вылета. Значение
max_iter означает «точка так и не вылетела», то есть лежит внутри множества.

Модуль ничего не знает про matplotlib: его можно тестировать и переиспользовать
и из скрипта, и из ноутбука, и из веб-сервиса.
"""

from __future__ import annotations

import numpy as np

#: Классический радиус вылета: при |z| > 2 последовательность гарантированно уходит.
ESCAPE_RADIUS = 2.0

#: Ограничение снизу на ширину окна, чтобы зум не ушёл в 0 и не сломал double.
MIN_WIDTH = 1e-14


def iterations(c, max_iter=200, escape_radius=ESCAPE_RADIUS):
    """Сколько итераций выдерживает одна точка ``c``.

    Возвращает номер итерации ``n`` (1..max_iter), на которой ``|z(n)|``
    впервые стало больше ``escape_radius``, либо ``max_iter``, если точка
    так и не вылетела (она внутри множества).

    >>> iterations(0, max_iter=100)      # центр множества
    100
    >>> iterations(1, max_iter=100)      # 0 -> 1 -> 2 -> 5, вылет на третьем шаге
    3
    """
    if max_iter < 1:
        raise ValueError("max_iter должен быть >= 1")
    if escape_radius <= 0:
        raise ValueError("escape_radius должен быть > 0")

    c = complex(c)
    z = 0j
    for n in range(1, max_iter + 1):
        z = z * z + c
        if abs(z) > escape_radius:
            return n
    return max_iter


def iteration_grid(c, max_iter=200, escape_radius=ESCAPE_RADIUS):
    """То же, что :func:`iterations`, но сразу для массива точек (numpy).

    ``c`` — массив комплексных чисел любой формы (обычно 2D: строки-пиксели).
    Возвращает ``int32``-массив той же формы со счётчиками итераций.
    Внутри цикла считаются только «живые» точки, поэтому сетка 1200x800
    при max_iter=200 обрабатывается примерно за секунду.
    """
    if max_iter < 1:
        raise ValueError("max_iter должен быть >= 1")
    if escape_radius <= 0:
        raise ValueError("escape_radius должен быть > 0")

    c = np.asarray(c, dtype=np.complex128)
    scalar_input = c.ndim == 0
    if scalar_input:
        c = c.reshape(1)

    z = np.zeros(c.shape, dtype=np.complex128)
    counts = np.full(c.shape, max_iter, dtype=np.int32)
    alive = np.ones(c.shape, dtype=bool)

    for n in range(1, max_iter + 1):
        z[alive] = z[alive] * z[alive] + c[alive]
        escaped = np.abs(z) > escape_radius
        newly_escaped = escaped & alive
        counts[newly_escaped] = n
        alive &= ~escaped
        if not alive.any():
            break

    if scalar_input:
        return int(counts[0])
    return counts


def smooth_iteration_grid(c, max_iter=200, escape_radius=ESCAPE_RADIUS):
    """Плавная глубина точки — дробное число вместо целого.

    Если красить пиксели по целому счётчику, картинка идёт полосами: соседние
    пиксели с одинаковым n получают один цвет. Плавная формула

        mu = n + 1 - log2( log|z(n)| / log R )

    учитывает, насколько сильно точка «перелетела» радиус R на шаге n, и
    убирает полосы. Формула предполагает |z(n)| ~ R^2 (так и бывает для точек
    рядом с множеством); у далёких точек |z| получается больше R^2+|c|, и
    mu может оказаться чуть меньше n — поэтому результат обрезается в [0, max_iter].
    Для точек внутри множества возвращается ``nan`` — их красят отдельным цветом.
    """
    c = np.asarray(c, dtype=np.complex128)
    if c.ndim == 0:
        c = c.reshape(1)

    z = np.zeros(c.shape, dtype=np.complex128)
    alive = np.ones(c.shape, dtype=bool)
    out = np.full(c.shape, np.nan, dtype=float)

    for n in range(1, max_iter + 1):
        z[alive] = z[alive] * z[alive] + c[alive]
        escaped = np.abs(z) > escape_radius
        newly_escaped = escaped & alive
        if newly_escaped.any():
            az = np.abs(z[newly_escaped])
            mu = n + 1.0 - np.log2(np.log(az) / np.log(escape_radius))
            out[newly_escaped] = np.clip(mu, 0.0, max_iter)
        alive &= ~escaped
        if not alive.any():
            break

    return out
