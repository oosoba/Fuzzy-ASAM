import numpy as np
import os

class ASAM:
    def __init__(self, x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test):
        if len(x_vals) != len(fxy_vals) or len(y_vals) != len(fxy_vals):
            raise ValueError("(x,y) <-> f(x,y) Mismatch!!!")

        self.n_rules = n_rules
        self.n_samples_train = n_samples_train
        self.n_samples_test = n_samples_test
        self.adapt_counter = 1
        self.type = "undefined"

        self.x_test = np.array(x_vals)
        self.y_test = np.array(y_vals)
        self.fxy_test = np.array(fxy_vals)

        stride = float(self.n_samples_test) / float(self.n_samples_train)
        indices = (np.arange(0, self.n_samples_test, stride)).astype(int)

        self.x_train = self.x_test[indices]
        self.y_train = self.y_test[indices]
        self.fxy_train = self.fxy_test[indices]
        self.n_samples_train = len(self.x_train)

        self.min_x = np.min(self.x_test)
        self.max_x = np.max(self.x_test)
        self.min_y = np.min(self.y_test)
        self.max_y = np.max(self.y_test)
        self.min_f = np.min(self.fxy_train)
        self.max_f = np.max(self.fxy_train)

        self.base = max((self.max_x - self.min_x) / (self.n_rules - 1),
                        (self.max_y - self.min_y) / (self.n_rules - 1))

        self.centroids = np.zeros(self.n_rules)
        self.volumes = np.ones(self.n_rules)
        self.a = np.zeros(self.n_rules)
        self.means = np.zeros((self.n_rules, 2))
        self.disps = np.zeros((self.n_rules, 2))
        self.approximations = np.zeros(self.n_samples_test)

        self.mu_m, self.mu_d, self.mu_cen, self.mu_v = 0, 0, 0, 0

        self._init_params()

    def _init_params(self):
        self.volumes = np.ones(self.n_rules)

        # Random initialization for means
        self.means = np.random.rand(self.n_rules, 2) * 0.5 + 0.5
        self.means[:, 0] = self.means[:, 0] * (self.max_x - self.min_x) + self.min_x
        self.means[:, 1] = self.means[:, 1] * (self.max_y - self.min_y) + self.min_y

        self.disps.fill(self.base)

        self.centroids = np.linspace(self.min_f, self.max_f, self.n_rules)

    def learn(self):
        self.adapt_counter += 1

    def sam(self, xin, yin):
        raise NotImplementedError("SAM method must be implemented in a subclass.")

    def approx(self):
        err = self.fxy_test - np.array([self.sam(self.x_test[i], self.y_test[i]) for i in range(self.n_samples_test)])
        self.approximations = self.fxy_test - err
        return np.mean(err**2)

    def write_epoch(self, epoch, output_dir="2D_output"):
        os.makedirs(f"./{output_dir}/{self.type}", exist_ok=True)
        epoch_filename = f"./{output_dir}/{self.type}/fuzzyF-{self.type}-{epoch}.dat"
        np.savetxt(epoch_filename, np.column_stack((self.x_test, self.y_test, self.approximations)), fmt='%f\t%f\t%f')

    def reset_counter(self):
        self.adapt_counter = 1

class GaussianASAM(ASAM):
    def __init__(self, x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test):
        super().__init__(x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test)
        self.type = "Gauss"
        self._init_params()

    def _init_params(self):
        super()._init_params()
        self.disps.fill(self.base)
        self.xmd = np.zeros(self.n_rules)
        self.ymd = np.zeros(self.n_rules)
        self.den = 0.0

        self.mu_d = 0.9
        self.mu_m = 0.9
        self.mu_cen = 0.1
        self.mu_v = 1e-7

    def sam(self, xin, yin):
        self.xmd = (xin - self.means[:, 0]) / self.disps[:, 0]
        self.ymd = (yin - self.means[:, 1]) / self.disps[:, 1]
        self.a = np.exp(-(self.xmd**2) - (self.ymd**2))
        av = self.a * self.volumes
        self.den = np.sum(av)
        num = np.sum(av * self.centroids)
        return num / self.den if self.den != 0 else 0.0

    def learn(self):
        for idx in range(self.n_samples_train):
            fuz_out = self.sam(self.x_train[idx], self.y_train[idx])
            dEdF = -(self.fxy_train[idx] - fuz_out)
            if self.den != 0.0:
                a_den = self.a / self.den
                dEdFa_den = dEdF * a_den
                pix = a_den * self.volumes
                cenerr = self.centroids - fuz_out

                dEdmx = dEdF * pix * cenerr * self.xmd / self.disps[:, 0]
                dEddx = dEdmx * self.xmd
                dEdmy = dEdF * pix * cenerr * self.ymd / self.disps[:, 1]
                dEddy = dEdmy * self.ymd

                self.volumes -= self.mu_v * dEdFa_den * cenerr / self.adapt_counter
                self.centroids -= self.mu_cen * dEdF * a_den * self.volumes / self.adapt_counter

                self.disps[:, 0] -= self.mu_d * dEddx / self.adapt_counter
                self.disps[:, 1] -= self.mu_d * dEddy / self.adapt_counter
                self.means[:, 0] -= self.mu_m * dEdmx / self.adapt_counter
                self.means[:, 1] -= self.mu_m * dEdmy / self.adapt_counter

                self.disps = np.abs(self.disps)
        super().learn()

class SincASAM(ASAM):
    def __init__(self, x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test):
        super().__init__(x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test)
        self.type = "Sinc"
        self._init_params()

    def _init_params(self):
        super()._init_params()
        self.disps.fill(2 * self.base / np.pi)
        self.xmd = np.zeros(self.n_rules)
        self.ymd = np.zeros(self.n_rules)
        self.den = 0.0

        self.mu_cen = 5e-2
        self.mu_v = 1e-7
        self.mu_d = 0.91
        self.mu_m = 0.91

    def sam(self, xin, yin):
        self.xmd = (xin - self.means[:, 0]) / self.disps[:, 0]
        self.ymd = (yin - self.means[:, 1]) / self.disps[:, 1]

        sx = np.sin(self.xmd) / self.xmd
        sx[self.xmd == 0] = 1.0
        sy = np.sin(self.ymd) / self.ymd
        sy[self.ymd == 0] = 1.0

        self.a = sx * sy
        av = self.a * self.volumes
        self.den = np.sum(av)
        num = np.sum(av * self.centroids)
        return num / self.den if self.den != 0 else 0.0

    def learn(self):
        for idx in range(self.n_samples_train):
            fuz_out = self.sam(self.x_train[idx], self.y_train[idx])
            dEdF = -(self.fxy_train[idx] - fuz_out)

            non_zero_a_mask = self.a != 0.0
            if np.any(non_zero_a_mask):
                cenerr = self.centroids[non_zero_a_mask] - fuz_out
                cenerr_den = cenerr / self.den
                cenerrV_den = cenerr_den * self.volumes[non_zero_a_mask]

                sx = np.sin(self.xmd[non_zero_a_mask]) / self.xmd[non_zero_a_mask]
                sx[self.xmd[non_zero_a_mask] == 0] = 1.0
                sy = np.sin(self.ymd[non_zero_a_mask]) / self.ymd[non_zero_a_mask]
                sy[self.ymd[non_zero_a_mask] == 0] = 1.0

                cosxmd = np.cos(self.xmd[non_zero_a_mask])
                cosymd = np.cos(self.ymd[non_zero_a_mask])

                acosxmdcenerrV_den = (self.a[non_zero_a_mask] - sy * cosxmd) * cenerrV_den
                acosymdcenerrV_den = (self.a[non_zero_a_mask] - sx * cosymd) * cenerrV_den

                dEdFacosblablax = dEdF * acosxmdcenerrV_den
                dEdFacosblablay = dEdF * acosymdcenerrV_den

                xmd_non_zero_mask = self.xmd[non_zero_a_mask] != 0
                ymd_non_zero_mask = self.ymd[non_zero_a_mask] != 0

                dEdmx = np.zeros_like(self.means[:, 0])
                dEdmy = np.zeros_like(self.means[:, 1])

                dEdmx_calc = dEdFacosblablax[xmd_non_zero_mask] / (self.x_train[idx] - self.means[non_zero_a_mask, 0][xmd_non_zero_mask])
                dEdmy_calc = dEdFacosblablay[ymd_non_zero_mask] / (self.y_train[idx] - self.means[non_zero_a_mask, 1][ymd_non_zero_mask])

                dEdmx[non_zero_a_mask] = np.where(xmd_non_zero_mask, dEdmx_calc, 0)
                dEdmy[non_zero_a_mask] = np.where(ymd_non_zero_mask, dEdmy_calc, 0)

                dEddx = dEdFacosblablax / self.disps[non_zero_a_mask, 0]
                dEddy = dEdFacosblablay / self.disps[non_zero_a_mask, 1]

                self.centroids[non_zero_a_mask] -= self.mu_cen * dEdF * self.volumes[non_zero_a_mask] * self.a[non_zero_a_mask] / (self.den * self.adapt_counter)
                self.volumes[non_zero_a_mask] -= self.mu_v * dEdF * self.a[non_zero_a_mask] * cenerr_den / self.adapt_counter

                self.means[non_zero_a_mask, 0] -= self.mu_m * dEdmx[non_zero_a_mask] / self.adapt_counter
                self.disps[non_zero_a_mask, 0] -= self.mu_d * dEddx / self.adapt_counter
                self.means[non_zero_a_mask, 1] -= self.mu_m * dEdmy[non_zero_a_mask] / self.adapt_counter
                self.disps[non_zero_a_mask, 1] -= self.mu_d * dEddy / self.adapt_counter

                self.disps = np.abs(self.disps)
        super().learn()

class CauchyASAM(ASAM):
    def __init__(self, x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test):
        super().__init__(x_vals, y_vals, fxy_vals, n_rules, n_samples_train, n_samples_test)
        self.type = "Cauchy"
        self._init_params()

    def _init_params(self):
        super()._init_params()
        self.disps.fill(2 * self.base)
        self.xmd = np.zeros(self.n_rules)
        self.ymd = np.zeros(self.n_rules)
        self.den = 0.0

        self.mu_d = 1.5
        self.mu_m = 1.5
        self.mu_cen = 0.1
        self.mu_v = 1e-7

    def sam(self, xin, yin):
        self.xmd = (xin - self.means[:, 0]) / self.disps[:, 0]
        self.ymd = (yin - self.means[:, 1]) / self.disps[:, 1]
        cx = 1.0 / (1.0 + self.xmd**2)
        cy = 1.0 / (1.0 + self.ymd**2)

        self.a = cx * cy
        av = self.a * self.volumes
        self.den = np.sum(av)
        num = np.sum(av * self.centroids)
        return num / self.den if self.den != 0 else 0.0

    def learn(self):
        for idx in range(self.n_samples_train):
            fuz_out = self.sam(self.x_train[idx], self.y_train[idx])
            dEdF = -(self.fxy_train[idx] - fuz_out)
            if self.den != 0.0:
                a_den = self.a / self.den
                pix = a_den * self.volumes
                cenerr = self.centroids - fuz_out

                xmd = (self.x_train[idx] - self.means[:, 0]) / self.disps[:, 0]
                ymd = (self.y_train[idx] - self.means[:, 1]) / self.disps[:, 1]
                cx = 1.0 / (1.0 + xmd**2)
                cy = 1.0 / (1.0 + ymd**2)

                cenerr_dx = cenerr / self.disps[:, 0]
                cenerr_dy = cenerr / self.disps[:, 1]
                dEdmx = 2 * dEdF * pix * cenerr_dx * xmd * cx * self.a
                dEdmy = 2 * dEdF * pix * cenerr_dy * ymd * cy * self.a
                dEddx = dEdmx * xmd
                dEddy = dEdmy * ymd

                dEdFa_den = dEdF * a_den

                self.volumes -= self.mu_v * dEdFa_den * cenerr / self.adapt_counter
                self.centroids -= self.mu_cen * dEdF * self.volumes * a_den / self.adapt_counter
                self.means[:, 0] -= self.mu_m * dEdmx / self.adapt_counter
                self.means[:, 1] -= self.mu_m * dEdmy / self.adapt_counter
                self.disps[:, 0] -= self.mu_d * dEddx / self.adapt_counter
                self.disps[:, 1] -= self.mu_d * dEddy / self.adapt_counter
        super().learn()
