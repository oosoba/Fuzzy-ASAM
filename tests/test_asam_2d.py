import unittest
import numpy as np
from asam_2d.asam_2d import GaussianASAM, SincASAM, CauchyASAM

class TestASAM2D(unittest.TestCase):

    def setUp(self):
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        xx, yy = np.meshgrid(x, y)
        z = np.sin(xx * np.pi) * np.cos(yy * np.pi)
        self.x_vals = xx.ravel()
        self.y_vals = yy.ravel()
        self.fxy_vals = z.ravel()
        self.n_points = len(self.x_vals)

    def test_gaussian_asam(self):
        asam = GaussianASAM(self.x_vals, self.y_vals, self.fxy_vals, 5, int(0.5*self.n_points), self.n_points)
        self.assertEqual(asam.type, "Gauss")
        output = asam.sam(0.5, 0.5)
        self.assertIsInstance(output, float)
        initial_means = asam.means.copy()
        asam.learn()
        self.assertFalse(np.array_equal(initial_means, asam.means))

    def test_sinc_asam(self):
        asam = SincASAM(self.x_vals, self.y_vals, self.fxy_vals, 5, int(0.5*self.n_points), self.n_points)
        self.assertEqual(asam.type, "Sinc")
        output = asam.sam(0.5, 0.5)
        self.assertIsInstance(output, float)
        initial_means = asam.means.copy()
        asam.learn()
        self.assertFalse(np.array_equal(initial_means, asam.means))

    def test_cauchy_asam(self):
        asam = CauchyASAM(self.x_vals, self.y_vals, self.fxy_vals, 5, int(0.5*self.n_points), self.n_points)
        self.assertEqual(asam.type, "Cauchy")
        output = asam.sam(0.5, 0.5)
        self.assertIsInstance(output, float)
        initial_means = asam.means.copy()
        asam.learn()
        self.assertFalse(np.array_equal(initial_means, asam.means))

if __name__ == '__main__':
    unittest.main()
