"""Регрессии по ошибкам геометрии и шумового эталона (аудит КП)."""

import unittest
import numpy as np

from micarray_sim import core, gcc, prepare, solve


class GeometryAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fs = 22_050
        cls.src = np.random.default_rng(42).standard_normal(8192) * 0.1

    def _calc(self, m):
        a = gcc.analyze_frame(self.src, self.fs, -20.0, 15.0, 2.0,
                              343.0, 4096, m=m)
        return solve.solve_from_analysis(a, self.fs, 343.0,
                                          max_sector_deg=360.0, min_mu=0.0,
                                          max_tone=1.0)

    def test_single_sensor_does_not_claim_azimuth(self):
        result = self._calc(1)
        self.assertFalse(result["ok"])
        self.assertTrue(np.isnan(result["theta_deg"]))

    def test_two_sensors_do_not_claim_azimuth(self):
        result = self._calc(2)
        self.assertFalse(result["ok"])
        self.assertTrue(np.isnan(result["theta_deg"]))

    def test_collinear_three_sensors_do_not_claim_azimuth(self):
        result = self._calc(3)
        self.assertFalse(result["ok"])
        self.assertIn("коллинеарн", result["reason"])

    def test_non_collinear_four_sensors_may_be_accepted(self):
        result = self._calc(4)
        self.assertTrue(result["ok"], msg=result.get("reason"))
        self.assertLess(abs(((result["theta_deg"] - 143.1301 + 180) % 360) - 180), 3)

    def test_reject_incomplete_pair_set(self):
        a = gcc.analyze_frame(self.src, self.fs, -20, 15, 2, 343, 4096, m=4)
        sol = solve.solve(a["pos"], a["pairs"][:1], self.fs, 343)
        self.assertFalse(sol["ok"])


class FilteringAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fs = 22_050
        cls.src = np.random.default_rng(23).standard_normal(5500) * 0.1
        cls.taus = core.arrival_times(core.distances(8, 12, 2, 4), 343.0)

    def _prep(self, mode):
        return prepare.prepare_channels(
            self.src, self.fs, self.taus,
            noise_kind="white", snr_db=10.0, noise_seed=5,
            denoise=prepare.DenoiseSettings(mode=mode))

    def test_reference_has_same_rms_as_generated_noise(self):
        p = self._prep("sub")
        self.assertTrue(p.denoise_info["ok"])
        self.assertTrue(p.denoise_info["applied"])
        sigma = p.noise_info["sigma"]
        ref_rms = float(np.sqrt(np.mean(p.noise_reference ** 2)))
        self.assertAlmostEqual(ref_rms / sigma, 1.0, delta=0.03)

    def test_independent_selection_and_all_three(self):
        for mode in ("band", "sub", "wiener", "all"):
            with self.subTest(mode=mode):
                p = self._prep(mode)
                self.assertTrue(p.denoise_info["ok"], p.denoise_info)
                self.assertTrue(p.denoise_info["applied"])
                self.assertEqual(p.matrix.shape[0], 4)
                self.assertTrue(np.all(np.isfinite(p.matrix)))
                self.assertIsNotNone(p.validation)
                self.assertTrue(p.validation.valid)

    def test_off_does_not_apply_denoising_but_validates(self):
        p = self._prep("off")
        self.assertFalse(p.denoise_info["applied"])
        self.assertTrue(p.validation.valid)

    def test_unknown_denoise_mode_is_rejected(self):
        p = self._prep("unknown")
        self.assertFalse(p.denoise_info["ok"])
        self.assertFalse(p.denoise_info["applied"])


if __name__ == "__main__":
    unittest.main()

class QualityAuditTests(unittest.TestCase):
    def test_pure_tone_and_two_lines_are_identified(self):
        fs = 22050
        t = np.arange(4096) / fs
        pure = np.sin(2 * np.pi * 1000 * t)
        two = pure + np.sin(2 * np.pi * 10000 * t)
        noise = np.random.default_rng(42).standard_normal(t.size)
        self.assertGreater(solve.tone_dominance(pure), 0.90)
        self.assertGreater(solve.tone_dominance(two), 0.90)
        self.assertLess(solve.tone_dominance(noise), 0.15)

    def test_drone_harmonics_not_rejected_as_single_tone(self):
        import os
        f = os.path.join(os.path.dirname(__file__), '..', 'test_drone_like.wav')
        data, _sr = core.load_wav(f)
        self.assertLess(solve.tone_dominance(data[:4096]), 0.90)

    def test_hum_is_not_relabelled_white_noise(self):
        from micarray_sim import noise
        x = noise.make_noise(22050, 22050, 'hum', channels=4, seed=7)[0]
        f = np.fft.rfftfreq(x.size, 1 / 22050)
        p = np.abs(np.fft.rfft(x)) ** 2
        mask = (f >= 45) & (f <= 55)
        self.assertGreater(float(np.sum(p[mask]) / np.sum(p)), 0.40)

    def test_phat_mask_excludes_out_of_band_bins(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(4096)
        y = np.roll(x, 12)
        res = gcc.estimate_pair(y, x, 22050, 60, keep_steps=True,
                                frequency_band=(300, 4000))
        mask = res['steps']['frequency_mask']
        self.assertIsNotNone(mask)
        self.assertLess(abs(res['lag_fine'] - 12), 0.2)
        self.assertTrue(np.all(res['steps']['W'][~mask] == 0))

class WavAuditTests(unittest.TestCase):
    def test_stereo_int16_is_normalized_before_mono_mix(self):
        import os
        import tempfile
        from scipy.io import wavfile
        data = np.array([[16384, -16384], [8192, 8192], [-32768, -32768]], dtype=np.int16)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'test.wav')
            wavfile.write(path, 16000, data)
            out, sr = core.load_wav(path)
        self.assertEqual(sr, 16000)
        np.testing.assert_allclose(out, [0.0, 0.25, -1.0], atol=2e-5)

    def test_unsigned_8bit_midpoint_is_silence(self):
        import os
        import tempfile
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'test.wav')
            wavfile.write(path, 8000, np.array([0, 128, 255], dtype=np.uint8))
            out, sr = core.load_wav(path)
        self.assertEqual(sr, 8000)
        np.testing.assert_allclose(out, [-1.0, 0.0, 127/128], atol=1e-10)

class AudioGateAuditTests(unittest.TestCase):
    def test_nan_audio_cannot_reach_localizer(self):
        data = np.ones(4096, dtype=float)
        data[100] = np.nan
        with self.assertRaises((ValueError, FloatingPointError)):
            gcc.analyze_frame(data, 22050, -20.0, 15.0, 2.0, 343.0, 2048, m=4)
