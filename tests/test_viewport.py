"""Тесты окна просмотра (Viewport) — геометрия кадра и зум.

Запуск:  py -3.12 -m unittest discover -s tests -v
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from mathviz.mandelbrot import MIN_WIDTH
from mathviz.viewport import Viewport


class TestGeometry(unittest.TestCase):
    def test_default_frame_covers_the_set(self):
        vp = Viewport()
        self.assertEqual(vp.xlim, (-2.5, 1.0))
        self.assertAlmostEqual(vp.height, 3.5 * 2 / 3)

    def test_bounds_order(self):
        vp = Viewport(x_center=-0.5, y_center=0.1, width=2.0, aspect=0.5)
        xmin, xmax, ymin, ymax = vp.bounds
        self.assertAlmostEqual(xmax - xmin, 2.0)
        self.assertAlmostEqual(ymax - ymin, 1.0)
        self.assertAlmostEqual((xmin + xmax) / 2, -0.5)
        self.assertAlmostEqual((ymin + ymax) / 2, 0.1)

    def test_from_bounds_roundtrip(self):
        vp = Viewport.from_bounds(-2.0, 0.5, -0.75, 0.75)
        self.assertAlmostEqual(vp.x_center, -0.75)
        self.assertAlmostEqual(vp.y_center, 0.0)
        self.assertAlmostEqual(vp.width, 2.5)
        self.assertAlmostEqual(vp.aspect, 1.5 / 2.5)

    def test_from_bounds_rejects_bad_order(self):
        with self.assertRaises(ValueError):
            Viewport.from_bounds(1.0, 0.0, -1.0, 1.0)

    def test_invalid_width_and_aspect(self):
        with self.assertRaises(ValueError):
            Viewport(width=0)
        with self.assertRaises(ValueError):
            Viewport(aspect=-1)

    def test_dict_roundtrip(self):
        vp = Viewport(-0.743, 0.131, 0.0005, 0.75)
        self.assertEqual(Viewport.from_dict(vp.to_dict()), vp)


class TestPixels(unittest.TestCase):
    def setUp(self):
        self.vp = Viewport(x_center=-0.5, y_center=0.0, width=3.0, aspect=2 / 3)
        self.w, self.h = 1200, 800

    def test_corner_pixel_is_inside_frame(self):
        c = self.vp.pixel_to_complex(0, 0, self.w, self.h)
        xmin, xmax = self.vp.xlim
        ymin, ymax = self.vp.ylim
        self.assertGreater(c.real, xmin)
        self.assertLess(c.real, xmax)
        self.assertLess(c.imag, ymax)      # строка 0 — верх кадра
        self.assertGreater(c.imag, ymin)

    def test_pixel_step_equals_math_step(self):
        a = self.vp.pixel_to_complex(100, 100, self.w, self.h)
        b = self.vp.pixel_to_complex(101, 100, self.w, self.h)
        self.assertAlmostEqual(b.real - a.real, self.vp.width / self.w)
        c = self.vp.pixel_to_complex(100, 101, self.w, self.h)
        self.assertAlmostEqual(a.imag - c.imag, self.vp.height / self.h)

    def test_grid_shape_and_corners(self):
        grid = self.vp.complex_grid(self.w, self.h)
        self.assertEqual(grid.shape, (self.h, self.w))
        # угловые точки — центры угловых пикселей, они внутри кадра
        xmin, xmax = self.vp.xlim
        ymin, ymax = self.vp.ylim
        self.assertGreater(grid[0, 0].real, xmin)
        self.assertLess(grid[0, 0].real, xmin + self.vp.width / self.w)
        self.assertLess(grid[0, 0].imag, ymax)
        self.assertGreater(grid[-1, -1].real, xmax - self.vp.width / self.w)
        self.assertGreater(grid[-1, -1].imag, ymin)

    def test_grid_matches_pixel_centers(self):
        grid = self.vp.complex_grid(self.w, self.h)
        for px, py in ((0, 0), (600, 400), (self.w - 1, self.h - 1)):
            c = self.vp.pixel_to_complex(px, py, self.w, self.h)
            self.assertAlmostEqual(grid[py, px].real, c.real, places=9)
            self.assertAlmostEqual(grid[py, px].imag, c.imag, places=9)

    def test_bad_pixel_size(self):
        with self.assertRaises(ValueError):
            self.vp.complex_grid(0, 100)


class TestZoom(unittest.TestCase):
    def setUp(self):
        self.vp = Viewport()
        self.w, self.h = 1200, 800

    def test_zoom_to_changes_width_and_center(self):
        new = self.vp.zoom_to(-0.743 + 0.131j, 10)
        self.assertAlmostEqual(new.x_center, -0.743)
        self.assertAlmostEqual(new.y_center, 0.131)
        self.assertAlmostEqual(new.width, self.vp.width / 10)
        self.assertEqual(new.aspect, self.vp.aspect)

    def test_zoom_at_keeps_point_under_cursor(self):
        px, py = 300, 500
        point = self.vp.pixel_to_complex(px, py, self.w, self.h)
        for factor in (1.5, 4.0, 50.0):
            new = self.vp.zoom_at(px, py, factor, self.w, self.h)
            after = new.pixel_to_complex(px, py, self.w, self.h)
            self.assertAlmostEqual(after.real, point.real, places=9)
            self.assertAlmostEqual(after.imag, point.imag, places=9)

    def test_zoom_in_and_out_returns_to_start(self):
        back = self.vp.zoom_at(450, 120, 8, self.w, self.h).zoom_at(450, 120, 1 / 8,
                                                                   self.w, self.h)
        self.assertAlmostEqual(back.width, self.vp.width, places=9)
        self.assertAlmostEqual(back.x_center, self.vp.x_center, places=9)
        self.assertAlmostEqual(back.y_center, self.vp.y_center, places=9)

    def test_width_is_clamped(self):
        new = self.vp.zoom_to(0j, 1e30)
        self.assertGreaterEqual(new.width, MIN_WIDTH)

    def test_zoom_increases_resolution(self):
        new = self.vp.zoom_at(800, 400, 20, self.w, self.h)
        self.assertAlmostEqual(self.vp.width / new.width, 20)
        self.assertLess(new.height, self.vp.height)

    def test_invalid_factor(self):
        with self.assertRaises(ValueError):
            self.vp.zoom_to(0j, 0)
        with self.assertRaises(ValueError):
            self.vp.zoom_at(10, 10, -2, self.w, self.h)


if __name__ == "__main__":
    unittest.main()
