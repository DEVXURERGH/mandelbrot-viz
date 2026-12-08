"""Тесты раскраски: шкала 0..1 и RGB-картинка.

Запуск:  py -3.12 -m unittest discover -s tests -v
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from mathviz.colors import image, normalize


class TestNormalize(unittest.TestCase):
    def test_endpoints(self):
        values = np.array([[0.0, 10.0, 200.0]])
        t = normalize(values, max_iter=200)
        self.assertAlmostEqual(float(t[0, 0]), 0.0)
        self.assertAlmostEqual(float(t[0, 2]), 1.0)

    def test_monotone_and_bounded(self):
        values = np.arange(0, 201, dtype=float)
        t = normalize(values, max_iter=200)
        self.assertTrue((np.diff(t) >= 0).all())
        self.assertGreaterEqual(float(t.min()), 0.0)
        self.assertLessEqual(float(t.max()), 1.0)

    def test_nan_is_preserved(self):
        t = normalize(np.array([np.nan, 5.0]), max_iter=100)
        self.assertTrue(np.isnan(t[0]))
        self.assertFalse(np.isnan(t[1]))

    def test_log_scale_stretches_small_values(self):
        # без логарифма 5 из 200 дало бы 0.025, с логарифмом — заметно больше
        t = normalize(np.array([5.0]), max_iter=200)
        self.assertGreater(float(t[0]), 0.1)

    def test_invalid_max_iter(self):
        with self.assertRaises(ValueError):
            normalize(np.array([1.0]), max_iter=0)


class TestImage(unittest.TestCase):
    def test_shape_and_dtype(self):
        values = np.full((40, 60), 3.0)
        rgb = image(values, max_iter=100)
        self.assertEqual(rgb.shape, (40, 60, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_interior_pixels_are_black(self):
        values = np.array([[np.nan, 10.0], [20.0, np.nan]])
        rgb = image(values, max_iter=100)
        np.testing.assert_array_equal(rgb[0, 0], np.array([0, 0, 0], dtype=np.uint8))
        np.testing.assert_array_equal(rgb[1, 1], np.array([0, 0, 0], dtype=np.uint8))
        self.assertFalse((rgb[0, 1] == 0).all())

    def test_custom_interior_color(self):
        rgb = image(np.array([[np.nan]]), max_iter=10, interior_color="white")
        np.testing.assert_array_equal(rgb[0, 0], np.array([255, 255, 255],
                                                          dtype=np.uint8))

    def test_different_depths_give_different_colors(self):
        values = np.array([[1.0, 90.0, 199.0]])
        rgb = image(values, max_iter=200)
        self.assertFalse(np.array_equal(rgb[0, 0], rgb[0, 1]))
        self.assertFalse(np.array_equal(rgb[0, 1], rgb[0, 2]))


if __name__ == "__main__":
    unittest.main()
