import numpy as np
import os

class ASAM:
    def __init__(self, n_rules=10, n_samples_train=200, n_samples_test=400):
        self.n_rules = n_rules
        self.n_samples_train = n_samples_train
        self.n_samples_test = n_samples_test
        self.adapt_counter = 1

        self.min_x = 0
        self.max_x = 0
        self.x_train = np.zeros(n_samples_train)
        self.y_train = np.zeros(n_samples_train)
        self.x_test = np.zeros(n_samples_test)
        self.y_test = np.zeros(n_samples_test)

        self.names = ["Gauss", "Cauchy", "Tanh", "Laplace", "Tri", "Sinc"]

        # Parameters for each function type
        self.params = {name: self._initialize_params() for name in self.names}
        self.approximations = {name: np.zeros(n_samples_test) for name in self.names}

    def _initialize_params(self):
        return {
            'm': np.zeros(self.n_rules),
            'd': np.zeros(self.n_rules),
            'cen': np.zeros(self.n_rules),
            'v': np.zeros(self.n_rules),
            'a': np.zeros(self.n_rules),
            'den': 0.0,
            'xmd': np.zeros(self.n_rules)
        }

    def initialize_functions(self, x_values, y_values):
        if len(x_values) != len(y_values):
            raise ValueError("x and y value arrays must have the same length.")

        self.x_test = np.array(x_values)
        self.y_test = np.array(y_values)

        # In the C++ code, training data is every second point of the test data
        self.x_train = self.x_test[::2]
        self.y_train = self.y_test[::2]

        self.n_samples_train = len(self.x_train)
        self.n_samples_test = len(self.x_test)

        self.min_x = self.x_test[0]
        self.max_x = self.x_test[-1]

        self._init_gaussian()
        self._init_sinc()
        self._init_cauchy()
        self._init_tanh()
        self._init_laplace()
        self._init_triangle()

    def _init_gaussian(self):
        p = self.params['Gauss']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['cen'] = self.y_train[indices]
        p['d'] = np.full(self.n_rules, base / 1.52)
        p['m'] = self.x_train[indices]
        p['v'] = np.ones(self.n_rules)

    def _gaussian_sam(self, x_in, p):
        p['xmd'] = (x_in - p['m']) / p['d']
        p['a'] = np.exp(-p['xmd']**2)
        av = p['a'] * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] != 0 else 0.0

    def _cauchy_sam(self, x_in, p):
        p['xmd'] = (x_in - p['m']) / p['d']
        p['a'] = 1.0 / (1.0 + p['xmd']**2)
        av = p['a'] * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] != 0 else 0.0

    def _tanh_sam(self, x_in, p):
        p['xmd'] = (x_in - p['m']) / p['d']
        a_tanh = 1 + np.tanh(-(p['xmd']**2))
        p['a'] = a_tanh
        av = a_tanh * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] != 0 else 0.0

    def _laplace_sam(self, x_in, p):
        p['xmd'] = np.abs((x_in - p['m']) / p['d'])
        p['a'] = np.exp(-p['xmd'])
        av = p['a'] * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] != 0 else 0.0

    def _triangle_sam(self, x_in, p):
        fabs_delta = np.abs(x_in - p['m'])
        p['a'] = np.maximum(0, 1.0 - fabs_delta / p['d'])
        av = p['a'] * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] != 0 else 0.0

    def _sinc_sam(self, x_in, p):
        p['xmd'] = (x_in - p['m']) / p['d']
        # np.sinc is sin(pi*x)/(pi*x), C++ code is sin(x)/x
        p['a'] = np.sin(p['xmd']) / p['xmd']
        p['a'][p['xmd'] == 0] = 1.0
        av = p['a'] * p['v']
        p['den'] = np.sum(av)
        num = np.sum(av * p['cen'])
        return num / p['den'] if p['den'] > 0 else 0.0

    def _learn_gaussian(self):
        p = self.params['Gauss']
        mu_d = 1e-2 / self.adapt_counter
        mu_m = 1e-2 / self.adapt_counter
        mu_cen = 1e-2 / self.adapt_counter
        mu_v = 1e-2 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._gaussian_sam(self.x_train[k], p)
            dEdF = -(self.y_train[k] - fuz_out)
            if p['den'] != 0.0:
                a_den = p['a'] / p['den']
                pix = a_den * p['v']
                cenerr = p['cen'] - fuz_out
                cenerr_d = cenerr / p['d']

                dEdm = dEdF * pix * cenerr_d * p['xmd']
                dEdd = dEdm * p['xmd']
                dEdFa_den = dEdF * a_den

                p['d'] -= mu_d * dEdd
                p['m'] -= mu_m * dEdm
                p['cen'] -= mu_cen * p['v'] * dEdFa_den
                p['v'] -= mu_v * dEdFa_den * cenerr

    def _learn_cauchy(self):
        p = self.params['Cauchy']
        mu_d = 2e-2 / self.adapt_counter
        mu_m = 8e-3 / self.adapt_counter
        mu_cen = 2e-1 / self.adapt_counter
        mu_v = 2e-1 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._cauchy_sam(self.x_train[k], p)
            dEdF = -(self.y_train[k] - fuz_out)
            if p['den'] != 0.0:
                a_den = p['a'] / p['den']
                pix = a_den * p['v']
                cenerr = p['cen'] - fuz_out
                cenerr_d = cenerr / p['d']

                dEdm = dEdF * pix * cenerr_d * p['xmd'] * p['a']
                dEdd = dEdm * p['xmd']
                dEdFa_den = dEdF * a_den

                p['d'] -= mu_d * dEdd
                p['m'] -= mu_m * dEdm
                p['cen'] -= mu_cen * p['v'] * dEdFa_den
                p['v'] -= mu_v * dEdFa_den * cenerr

    def _learn_tanh(self):
        p = self.params['Tanh']
        mu_d = 2e-3 / self.adapt_counter
        mu_m = 2e-3 / self.adapt_counter
        mu_cen = 1e-3 / self.adapt_counter
        mu_v = 1e-3 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._tanh_sam(self.x_train[k], p)
            dEdF = -(self.y_train[k] - fuz_out)
            if p['den'] != 0.0:
                cenerr = p['cen'] - fuz_out
                cenerr_d = cenerr / p['d']
                a_den = p['a'] / p['den']
                pix = a_den * p['v']

                non_zero_a_mask = p['a'] > 0
                if np.any(non_zero_a_mask):
                    p['m'][non_zero_a_mask] -= (mu_m * dEdF * pix[non_zero_a_mask] * cenerr_d[non_zero_a_mask] *
                                              (2 - p['a'][non_zero_a_mask]) * p['xmd'][non_zero_a_mask])
                    p['d'][non_zero_a_mask] -= (mu_d * dEdF * pix[non_zero_a_mask] * cenerr_d[non_zero_a_mask] *
                                              (2 - p['a'][non_zero_a_mask]) * p['xmd'][non_zero_a_mask]**2)
                    p['cen'][non_zero_a_mask] -= mu_cen * dEdF * pix[non_zero_a_mask]
                    p['v'][non_zero_a_mask] -= mu_v * dEdF * cenerr[non_zero_a_mask] * a_den[non_zero_a_mask]

    def _learn_laplace(self):
        p = self.params['Laplace']
        mu_d = 2e-2 / self.adapt_counter
        mu_m = 8e-3 / self.adapt_counter
        mu_cen = 2e-1 / self.adapt_counter
        mu_v = 2e-1 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._laplace_sam(self.x_train[k], p)
            err = self.y_train[k] - fuz_out
            if p['den'] != 0.0:
                xm = self.x_train[k] - p['m']
                cenerr = p['cen'] - fuz_out
                pj = p['v'] * p['a'] / p['den']
                dEdFpicenerr_fd = -err * pj * cenerr / np.abs(p['d'])

                dEdm = dEdFpicenerr_fd * np.sign(xm)
                dEdd = dEdFpicenerr_fd * np.sign(p['d']) * p['xmd']

                p['m'] -= mu_m * dEdm
                p['d'] -= mu_d * dEdd
                p['v'] += mu_v * err * p['a'] * cenerr / p['den']
                p['cen'] += mu_cen * err * pj

    def _learn_triangle(self):
        p = self.params['Tri']
        mu_d = 2e-3 / self.adapt_counter
        mu_m = 2e-3 / self.adapt_counter
        mu_cen = 1e-3 / self.adapt_counter
        mu_v = 1e-3 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._triangle_sam(self.x_train[k], p)
            err = self.y_train[k] - fuz_out
            if p['den'] != 0.0:
                cenerr = p['cen'] - fuz_out
                pj = p['v'] * p['a'] / p['den']

                dEdm = -err * pj * cenerr * (self.x_train[k] - p['m']) / (p['d']**2)
                dEdd = dEdm * (self.x_train[k] - p['m']) / p['d']

                p['d'] -= mu_d * dEdd
                p['m'] -= mu_m * dEdm
                p['v'] += mu_v * err * p['a'] * cenerr / p['den']
                p['cen'] += mu_cen * err * pj

    def _learn_sinc(self):
        p = self.params['Sinc']
        mu_d = 1e-5 / self.adapt_counter
        mu_m = 1e-5 / self.adapt_counter
        mu_cen = 1e-5 / self.adapt_counter
        mu_v = 1e-5 / self.adapt_counter

        for k in range(self.n_samples_train):
            fuz_out = self._sinc_sam(self.x_train[k], p)
            dEdF = -(self.y_train[k] - fuz_out)

            if np.any(p['a'] != 0.0):
                cenerr = p['cen'] - fuz_out
                cenerr_den = cenerr / p['den']
                cenerrV_den = cenerr_den * p['v']
                cosxmd = np.cos(p['xmd'])
                acosxmdcenerrV_den = (p['a'] - cosxmd) * cenerrV_den
                dEdFacosblabla = dEdF * acosxmdcenerrV_den

                dEdm = np.zeros_like(p['m'])
                non_zero_xmd_mask = p['xmd'] != 0.0
                dEdm[non_zero_xmd_mask] = dEdFacosblabla[non_zero_xmd_mask] / (self.x_train[k] - p['m'][non_zero_xmd_mask])

                dEdd = dEdFacosblabla / p['d']

                # Apply updates only where a is not zero
                update_mask = p['a'] != 0.0
                p['d'][update_mask] -= mu_d * dEdd[update_mask]
                p['m'][update_mask] -= mu_m * dEdm[update_mask]
                p['cen'][update_mask] -= mu_cen * dEdF * p['v'][update_mask] * p['a'][update_mask] / p['den']
                p['v'][update_mask] -= mu_v * dEdF * p['a'][update_mask] * cenerr_den[update_mask]

    def learn_all(self):
        self._learn_gaussian()
        self._learn_sinc()
        self._learn_cauchy()
        self._learn_tanh()
        self._learn_laplace()
        self._learn_triangle()
        self.adapt_counter += 1

    def approx_all(self):
        errors = {}
        sam_map = {
            "Gauss": self._gaussian_sam,
            "Sinc": self._sinc_sam,
            "Cauchy": self._cauchy_sam,
            "Tanh": self._tanh_sam,
            "Laplace": self._laplace_sam,
            "Tri": self._triangle_sam,
        }

        for name in self.names:
            p = self.params[name]
            sam_func = sam_map[name]
            approx = np.array([sam_func(x, p) for x in self.x_test])
            self.approximations[name] = approx
            err = self.y_test - approx
            errors[name] = np.mean(err**2)

        return errors

    def _init_sinc(self):
        p = self.params['Sinc']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['cen'] = self.y_train[indices]
        p['d'] = np.full(self.n_rules, base / np.pi)
        p['m'] = self.x_train[indices]
        p['v'] = np.ones(self.n_rules)

    def _init_cauchy(self):
        p = self.params['Cauchy']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['cen'] = self.y_train[indices]
        p['d'] = np.full(self.n_rules, base / 3.0)
        p['m'] = self.x_train[indices]
        p['v'] = np.ones(self.n_rules)

    def _init_tanh(self):
        p = self.params['Tanh']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['d'] = np.full(self.n_rules, base)
        p['m'] = self.x_train[indices]
        p['cen'] = self.y_train[indices]
        p['v'] = np.ones(self.n_rules)

    def _init_laplace(self):
        p = self.params['Laplace']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['cen'] = self.y_train[indices]
        p['d'] = np.full(self.n_rules, base / 3.0)
        p['m'] = self.x_train[indices]
        p['v'] = np.ones(self.n_rules)

    def _init_triangle(self):
        p = self.params['Tri']
        step = (self.n_samples_train - 1) / (self.n_rules - 1)
        base = (self.max_x - self.min_x) / (self.n_rules - 1)
        indices = (np.arange(self.n_rules) * step).astype(int)

        p['cen'] = self.y_train[indices]
        p['d'] = np.full(self.n_rules, base)
        p['m'] = self.x_train[indices]
        p['v'] = np.ones(self.n_rules)
