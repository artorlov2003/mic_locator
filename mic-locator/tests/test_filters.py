import unittest

import numpy as np

from acoustic_preprocess import butterworth_filter, spectral_subtraction, wiener_filter


class FilteringTests(unittest.TestCase):
    def setUp(self):
        self.fs = 16000
        rng = np.random.default_rng(10)
        self.x = rng.standard_normal((4, 8192)) * 0.1
        self.noise = rng.standard_normal((4, 4096)) * 0.05

    def test_bandpass_shape_and_input_immutability(self):
        old = self.x.copy()
        y = butterworth_filter(self.x, self.fs, low_hz=250, high_hz=3500)
        self.assertEqual(y.shape, self.x.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        np.testing.assert_array_equal(self.x, old)
        self.assertFalse(np.shares_memory(y, self.x))

    def test_bandpass_rejects_outside_and_preserves_inside(self):
        t = np.arange(self.fs) / self.fs
        s = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.5 * np.sin(2 * np.pi * 70 * t)
        y = butterworth_filter(np.tile(s, (4, 1)), self.fs,
                               low_hz=300, high_hz=2000)
        # Исключаем границы из-за переходного процесса SOS.
        sl = slice(2000, -2000)
        desired = 0.5 * np.sin(2 * np.pi * 1000 * t[sl])
        self.assertLess(float(np.sqrt(np.mean((y[0, sl] - desired) ** 2))), 0.012)

    def test_filter_checks_bounds(self):
        with self.assertRaises(ValueError):
            butterworth_filter(self.x, self.fs, low_hz=100, high_hz=9000)
        with self.assertRaises(ValueError):
            butterworth_filter(self.x, self.fs)
        with self.assertRaises(ValueError):
            butterworth_filter(self.x, self.fs, low_hz=3000, high_hz=200)
        with self.assertRaises(ValueError):
            butterworth_filter(self.x[:, :20], self.fs, low_hz=300, high_hz=4000)

    def test_spectral_identity_if_floor_one(self):
        for f in (spectral_subtraction, wiener_filter):
            with self.subTest(f=f.__name__):
                y = f(self.x, self.noise, self.fs, gain_floor=1.0)
                np.testing.assert_allclose(y, self.x, atol=1e-12, rtol=0)

    def test_subtraction_identity_if_strength_zero(self):
        y = spectral_subtraction(self.x, self.noise, self.fs,
                                 subtraction_strength=0.0)
        np.testing.assert_allclose(y, self.x, atol=1e-12, rtol=0)

    def test_shared_gain_does_not_create_channel_differences(self):
        x = np.tile(self.x[0], (4, 1))
        for f in (spectral_subtraction, wiener_filter):
            with self.subTest(f=f.__name__):
                y = f(x, self.noise, self.fs)
                np.testing.assert_allclose(y[0], y[3], atol=1e-12, rtol=0)

    def test_spectral_reduces_energy_on_noise_only_example(self):
        # Это НЕ проверка улучшения TDOA. Только регрессия изменения энергии.
        for f in (spectral_subtraction, wiener_filter):
            with self.subTest(f=f.__name__):
                y = f(self.x, self.noise * 2, self.fs)
                self.assertLess(float(np.mean(y ** 2)), float(np.mean(self.x ** 2)))

    def test_reference_must_have_same_channels(self):
        for f in (spectral_subtraction, wiener_filter):
            with self.subTest(f=f.__name__):
                with self.assertRaises(ValueError):
                    f(self.x, self.noise[:3], self.fs)

    def test_spectral_parameter_validation(self):
        with self.assertRaises(ValueError):
            spectral_subtraction(self.x, self.noise, self.fs,
                                 subtraction_strength=-1)
        with self.assertRaises(ValueError):
            wiener_filter(self.x, self.noise, self.fs, hop_length=1024)
        with self.assertRaises(ValueError):
            wiener_filter(self.x, self.noise, self.fs, gain_floor=0)
        with self.assertRaises(ValueError):
            spectral_subtraction(self.x, self.noise, self.fs, smoothing_bins=4)

    def test_supports_eight_channels(self):
        x = np.tile(self.x[:1], (8, 1))
        ref = np.tile(self.noise[:1], (8, 1))
        self.assertEqual(spectral_subtraction(x, ref, self.fs).shape, (8, 8192))
        self.assertEqual(wiener_filter(x, ref, self.fs).shape, (8, 8192))
        self.assertEqual(butterworth_filter(x, self.fs, low_hz=250).shape, (8, 8192))


if __name__ == "__main__":
    unittest.main()
