import unittest

import numpy as np

from projection import normalize_screen_coordinates


class ScreenCoordinateTests(unittest.TestCase):
    def test_center_and_image_bounds(self):
        width, height = 1920, 1080
        pixels = np.asarray(
            [[width / 2, height / 2], [0, 0], [width, height]], dtype=np.float32
        )
        normalized = normalize_screen_coordinates(pixels, width, height)
        np.testing.assert_allclose(normalized[0], [0, 0], atol=1e-7)
        np.testing.assert_allclose(normalized[1], [-1, -height / width], atol=1e-7)
        np.testing.assert_allclose(normalized[2], [1, height / width], atol=1e-7)

    def test_preserves_batch_shape_and_nan(self):
        points = np.zeros((3, 17, 2), dtype=np.float32)
        points[1, 5, 0] = np.nan
        result = normalize_screen_coordinates(points, 1920, 1080)
        self.assertEqual(result.shape, points.shape)
        self.assertTrue(np.isnan(result[1, 5, 0]))

    def test_rejects_bad_dimensions_and_shape(self):
        with self.assertRaises(ValueError):
            normalize_screen_coordinates(np.zeros((2, 3)), 1920, 1080)
        with self.assertRaises(ValueError):
            normalize_screen_coordinates(np.zeros((2, 2)), 0, 1080)


if __name__ == "__main__":
    unittest.main()
