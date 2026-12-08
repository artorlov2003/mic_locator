import unittest

import numpy as np

from acoustic_preprocess import butterworth_filter, spectral_subtraction, wiener_filter


class DelayTests(unittest.TestCase):
    def test_identical_bandpass_keeps_known_integer_delays(self):
        rng = np.random.default_rng(15)
        source = rng.standard_normal(8000)
        offsets = (0, 25, 60, 110)
        x = np.stack([np.pad(source, (d, 150 - d)) for d in offsets])
        y = butterworth_filter(x, 22050, low_hz=350, high_hz=4500)
        # Тест измеряет только относительное время между сигналами,
        # не точность геометрического решателя и не устойчивость к помехам.
        for i in range(1, 4):
            corr = np.correlate(y[i], y[0], mode="full")
            lag = np.argmax(corr) - (y.shape[1] - 1)
            self.assertEqual(lag, offsets[i])

    def test_spectral_methods_do_not_shift_identical_channels_apart(self):
        rng = np.random.default_rng(20)
        src = rng.standard_normal(4096)
        x = np.stack([src] * 4)
        noise_ref = rng.standard_normal((4, 4096))
        for f in (spectral_subtraction, wiener_filter):
            with self.subTest(f=f.__name__):
                y = f(x, noise_ref, 16000)
                self.assertLess(float(np.max(np.abs(y[0] - y[1]))), 1e-12)


if __name__ == "__main__":
    unittest.main()
