import unittest

import numpy as np

from acoustic_preprocess import validate_audio


class ValidationTests(unittest.TestCase):
    def test_valid_four_channels(self):
        x = np.random.default_rng(42).normal(0, 0.05, size=(4, 4096)).astype(np.float32)
        report = validate_audio(x, 22050, clip_level=0.999)
        self.assertTrue(report.valid)
        self.assertEqual(report.channel_count, 4)
        self.assertEqual(report.sample_count, 4096)
        self.assertEqual(len(report.rms), 4)
        self.assertFalse(report.errors)

    def test_invalid_integer_pcm(self):
        report = validate_audio(np.zeros((4, 512), dtype=np.int16), 48000)
        self.assertFalse(report.valid)
        self.assertIn("float", report.errors[0])

    def test_invalid_nan(self):
        x = np.zeros((4, 512), dtype=float)
        x[0, 1] = np.nan
        report = validate_audio(x, 48000)
        self.assertFalse(report.valid)

    def test_invalid_rate_and_short_input(self):
        report = validate_audio(np.ones((4, 32), dtype=float), 0)
        self.assertFalse(report.valid)
        self.assertEqual(len(report.errors), 2)

    def test_silence_is_warning_not_structural_error(self):
        report = validate_audio(np.zeros((4, 1024), dtype=float), 22050)
        self.assertTrue(report.valid)
        self.assertEqual(sum("тишина" in s for s in report.warnings), 4)

    def test_clipping_is_warning_if_scale_given(self):
        report = validate_audio(np.ones((4, 1024), dtype=float), 22050,
                                clip_level=0.99)
        self.assertTrue(report.valid)
        self.assertEqual(report.clipped_fraction, (1.0,) * 4)
        self.assertTrue(any("клиппирование" in s for s in report.warnings))

    def test_missing_clip_level_does_not_assume_pcm_scale(self):
        report = validate_audio(np.ones((4, 1024), dtype=float) * 2, 22050)
        self.assertTrue(report.valid)
        self.assertIsNone(report.clipped_fraction)


if __name__ == "__main__":
    unittest.main()
