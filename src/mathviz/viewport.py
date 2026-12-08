"""Окно просмотра: какой кусок комплексной плоскости рисуем и как в него зумим.

Все параметры кадра — в одном неизменяемом объекте: центр, ширина в
математических единицах и пропорции (высота / ширина картинки). Зум — это
просто уменьшение ширины, поэтому любой кадр можно сохранить в файл и
восстановить по числам.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .mandelbrot import MIN_WIDTH

#: Стандартный «портрет» множества: x из [-2.5, 1.0], y — по пропорциям картинки.
DEFAULT_CENTER = (-0.75, 0.0)
DEFAULT_WIDTH = 3.5
DEFAULT_ASPECT = 2 / 3


@dataclass(frozen=True)
class Viewport:
    """Прямоугольное окно на комплексной плоскости.

    >>> vp = Viewport()
    >>> vp.xlim
    (-2.5, 1.0)
    """

    x_center: float = DEFAULT_CENTER[0]
    y_center: float = DEFAULT_CENTER[1]
    width: float = DEFAULT_WIDTH
    aspect: float = DEFAULT_ASPECT  # высота / ширина

    def __post_init__(self):
        if not self.width > 0:
            raise ValueError("width должен быть > 0")
        if not self.aspect > 0:
            raise ValueError("aspect должен быть > 0")

    # --- границы кадра ---------------------------------------------------
    @property
    def height(self) -> float:
        return self.width * self.aspect

    @property
    def xlim(self) -> tuple[float, float]:
        half = self.width / 2.0
        return (self.x_center - half, self.x_center + half)

    @property
    def ylim(self) -> tuple[float, float]:
        half = self.height / 2.0
        return (self.y_center - half, self.y_center + half)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) — формат extent для matplotlib."""
        return (*self.xlim, *self.ylim)

    @classmethod
    def from_bounds(cls, xmin, xmax, ymin, ymax) -> "Viewport":
        """Построить кадр по явным границам."""
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("границы заданы в неверном порядке")
        return cls(
            x_center=(xmin + xmax) / 2.0,
            y_center=(ymin + ymax) / 2.0,
            width=xmax - xmin,
            aspect=(ymax - ymin) / (xmax - xmin),
        )

    # --- координаты ------------------------------------------------------
    def pixel_to_complex(self, px, py, width_px, height_px) -> complex:
        """Пиксель (столбец px, строка py, отсчёт от левого верхнего угла) -> c.

        Считаем по центру пикселя (px + 0.5), поэтому крайние пиксели не
        вылезают за границы кадра.
        """
        if width_px < 1 or height_px < 1:
            raise ValueError("размер картинки в пикселях должен быть >= 1")
        xmin, _ = self.xlim
        _, ymax = self.ylim
        x = xmin + (px + 0.5) / width_px * self.width
        y = ymax - (py + 0.5) / height_px * self.height
        return complex(x, y)

    def complex_grid(self, width_px, height_px):
        """Массив точек ``height_px x width_px`` — вход для iteration_grid.

        Точки берутся ровно по центрам пикселей (px + 0.5), поэтому картинка
        и :meth:`pixel_to_complex` говорят об одном и том же: пиксель,
        нарисованный imshow с extent = bounds, попадает точно в свою точку.

        Строка 0 — верхняя, чтобы картинка совпадала с математическими осями
        (ось y направлена вверх).
        """
        import numpy as np

        if width_px < 1 or height_px < 1:
            raise ValueError("размер картинки в пикселях должен быть >= 1")
        xmin, _ = self.xlim
        _, ymax = self.ylim
        xs = xmin + (np.arange(width_px) + 0.5) / width_px * self.width
        ys = ymax - (np.arange(height_px) + 0.5) / height_px * self.height
        return xs[None, :] + 1j * ys[:, None]

    # --- зум -------------------------------------------------------------
    def zoom_to(self, c, factor) -> "Viewport":
        """Зум в ``factor`` раз вокруг точки ``c`` (она остаётся в центре).

        ``factor > 1`` приближает, ``factor < 1`` отдаляет.
        """
        if factor <= 0:
            raise ValueError("factor должен быть > 0")
        c = complex(c)
        new_width = max(self.width / factor, MIN_WIDTH)
        return replace(self, x_center=c.real, y_center=c.imag, width=new_width)

    def zoom_at(self, px, py, factor, width_px, height_px) -> "Viewport":
        """Зум «в точку под курсором»: пиксель остаётся на том же месте.

        Именно это нужно, чтобы клик мышью по картинке не сдвигал изображение.
        Сначала берём точку под пикселем, потом зумим вокруг неё и так
        подправляем центр, чтобы доля пикселя внутри кадра не изменилась.
        """
        if factor <= 0:
            raise ValueError("factor должен быть > 0")
        target = self.pixel_to_complex(px, py, width_px, height_px)
        xmin, _ = self.xlim
        _, ymax = self.ylim
        fx = (target.real - xmin) / self.width  # доля по горизонтали, 0..1
        fy = (ymax - target.imag) / self.height  # доля по вертикали, 0..1

        new_width = max(self.width / factor, MIN_WIDTH)
        new_height = new_width * self.aspect
        new_x = target.real - (fx - 0.5) * new_width
        new_y = target.imag + (fy - 0.5) * new_height
        return replace(self, x_center=new_x, y_center=new_y, width=new_width)

    # --- сохранение параметров -------------------------------------------
    def to_dict(self) -> dict:
        """Параметры кадра — удобно писать в JSON рядом с картинкой."""
        return {
            "x_center": self.x_center,
            "y_center": self.y_center,
            "width": self.width,
            "aspect": self.aspect,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Viewport":
        return cls(**data)
