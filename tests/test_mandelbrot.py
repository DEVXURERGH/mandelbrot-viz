"""Тесты математики множества Мандельброта — на известных точках.

Запуск:  py -3.12 -m unittest discover -s tests -v
(из корня проекта; сторонние библиотеки для тестов не нужны)
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from mathviz.mandelbrot import (
    ESCAPE_RADIUS,
    iteration_grid,
    iterations,
    smooth_iteration_grid,
)


class TestSinglePoint(unittest.TestCase):
    """Значения проверяем по орбитам, посчитанным вручную."""

    def test_center_never_escapes(self):
        # z = 0, 0, 0, ... — точка внутри множества
        self.assertEqual(iterations(0j, max_iter=100), 100)

    def test_minus_one_is_period_two(self):
        # 0 -> -1 -> 0 -> -1 ... — тоже внутри
        self.assertEqual(iterations(-1 + 0j, max_iter=50), 50)

    def test_minus_two_stays_on_circle(self):
        # 0 -> -2 -> 2 -> 2 -> ... ; |z| = 2 не больше радиуса 2
        self.assertEqual(iterations(-2 + 0j, max_iter=30), 30)

    def test_one_escapes_on_third_iteration(self):
        # 0 -> 1 -> 2 -> 5, вылет на третьем шаге
        self.assertEqual(iterations(1 + 0j, max_iter=50), 3)

    def test_two_escapes_on_second_iteration(self):
        # 0 -> 2 -> 6, на первом шаге |z| = 2 ещё не больше радиуса
        self.assertEqual(iterations(2 + 0j, max_iter=50), 2)

    def test_far_point_escapes_immediately(self):
        self.assertEqual(iterations(2.5 + 0j, max_iter=50), 1)

    def test_boundary_of_max_iter(self):
        self.assertEqual(iterations(0j, max_iter=1), 1)
        self.assertEqual(iterations(2.5 + 0j, max_iter=1), 1)

    def test_real_and_imaginary_parts_matter(self):
        # 2 + 0i вылетает сразу, а 2i: 0 -> 2i -> -4+2i, |z| ~ 4.47 -> вылет на 2-м
        self.assertEqual(iterations(2j, max_iter=50), 2)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            iterations(0j, max_iter=0)
        with self.assertRaises(ValueError):
            iterations(0j, escape_radius=0)


class TestIterationGrid(unittest.TestCase):
    """Сеточная версия обязана совпадать с точечной — это главная проверка."""

    def setUp(self):
        xs = np.linspace(-2.1, 0.6, 37)
        ys = np.linspace(-1.1, 1.1, 23)
        self.grid = xs[None, :] + 1j * ys[:, None]

    def test_grid_matches_scalar_versions(self):
        counts = iteration_grid(self.grid, max_iter=120)
        expected = np.array(
            [[iterations(c, max_iter=120) for c in row] for row in self.grid]
        )
        np.testing.assert_array_equal(counts, expected)

    def test_shape_and_dtype(self):
        counts = iteration_grid(self.grid, max_iter=80)
        self.assertEqual(counts.shape, self.grid.shape)
        self.assertEqual(counts.dtype, np.int32)

    def test_counts_stay_within_range(self):
        counts = iteration_grid(self.grid, max_iter=80)
        self.assertGreaterEqual(int(counts.min()), 1)
        self.assertLessEqual(int(counts.max()), 80)

    def test_symmetry_about_real_axis(self):
        counts = iteration_grid(self.grid, max_iter=120)
        np.testing.assert_array_equal(counts, counts[::-1, :])

    def test_single_point_input(self):
        self.assertEqual(iteration_grid(1 + 0j, max_iter=50), 3)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            iteration_grid(self.grid, max_iter=0)


class TestSmoothIterations(unittest.TestCase):
    """Плавная глубина отличается от целого счётчика, но не произвольно."""

    def setUp(self):
        self.grid = np.linspace(-2.1, 0.6, 41)[None, :] + 1j * np.linspace(
            -1.1, 1.1, 41
        )[:, None]

    def test_inside_points_are_nan(self):
        smooth = smooth_iteration_grid(self.grid, max_iter=100)
        counts = iteration_grid(self.grid, max_iter=100)
        self.assertTrue(np.isnan(smooth[counts == 100]).all())
        self.assertFalse(np.isnan(smooth[counts < 100]).any())

    def test_value_does_not_exceed_n_plus_one(self):
        # формула mu = n + 1 - log2(log|z|/log R) даёт mu <= n + 1: |z| > R,
        # значит log|z|/log R > 1 и вычитаемое неотрицательно
        smooth = smooth_iteration_grid(self.grid, max_iter=100)
        counts = iteration_grid(self.grid, max_iter=100)
        outside = counts < 100
        delta = smooth[outside] - counts[outside]
        self.assertTrue((delta <= 1.0 + 1e-9).all())
        # и не отрицательна: результат обрезан снизу нулём
        self.assertTrue((smooth[outside] >= 0.0).all())

    def test_far_point_gets_clipped_to_zero(self):
        # у далёкой точки |z| сразу огромно, формула даёт mu < 0 — обрезаем
        smooth = smooth_iteration_grid(np.array([100.0 + 0j]), max_iter=10)
        self.assertEqual(iterations(100 + 0j, max_iter=10), 1)
        self.assertAlmostEqual(float(smooth[0]), 0.0)

    def test_matches_scalar_points(self):
        smooth = smooth_iteration_grid(self.grid, max_iter=60)
        for py in range(0, self.grid.shape[0], 7):
            for px in range(0, self.grid.shape[1], 5):
                c = self.grid[py, px]
                n = iterations(c, max_iter=60)
                if n == 60:
                    self.assertTrue(np.isnan(smooth[py, px]))
                else:
                    # независимый пересчёт той же формулы
                    z = 0j
                    for _ in range(n):
                        z = z * z + c
                    expected = n + 1 - np.log2(np.log(abs(z)) / np.log(ESCAPE_RADIUS))
                    self.assertAlmostEqual(smooth[py, px], expected, places=10)


if __name__ == "__main__":
    unittest.main()
