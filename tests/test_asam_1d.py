import unittest
import numpy as np
from asam_1d.asam_1d import ASAM

class TestASAM1D(unittest.TestCase):

    def setUp(self):
        self.asam = ASAM(n_rules=5)
        x_vals = np.linspace(0, 1, 10)
        y_vals = np.sin(x_vals * np.pi)
        self.asam.initialize_functions(x_vals, y_vals)

    def test_initialization(self):
        self.assertEqual(self.asam.n_rules, 5)
        self.assertEqual(len(self.asam.x_train), 5)
        self.assertEqual(len(self.asam.x_test), 10)
        self.assertAlmostEqual(self.asam.min_x, 0.0)
        self.assertAlmostEqual(self.asam.max_x, 1.0)

    def test_gaussian_sam(self):
        p = self.asam.params['Gauss']
        output = self.asam._gaussian_sam(0.5, p)
        self.assertIsInstance(output, float)

    def test_cauchy_sam(self):
        p = self.asam.params['Cauchy']
        output = self.asam._cauchy_sam(0.5, p)
        self.assertIsInstance(output, float)

    def test_sinc_sam(self):
        p = self.asam.params['Sinc']
        output = self.asam._sinc_sam(0.5, p)
        self.assertIsInstance(output, float)

    def test_learn_all(self):
        initial_gauss_m = self.asam.params['Gauss']['m'].copy()
        self.asam.learn_all()
        self.assertFalse(np.array_equal(initial_gauss_m, self.asam.params['Gauss']['m']))

    def test_approx_all(self):
        errors = self.asam.approx_all()
        self.assertEqual(len(errors), 6)
        for name in self.asam.names:
            self.assertIn(name, errors)
            self.assertIsInstance(errors[name], float)

if __name__ == '__main__':
    unittest.main()
