"""Контрактные проверки объединённого конвейера."""

import unittest
import numpy as np

from acoustic_preprocess import (
    FilterChainConfig, apply_filter_chain,
    butterworth_filter, spectral_subtraction, wiener_filter,
)


class TestFilterChain(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(108)
        self.sr = 16000
        self.noise = 0.04 * rng.normal(size=(4, 4096))
        t = np.arange(4096) / self.sr
        signal = 0.3 * np.sin(2 * np.pi * 630 * t)
        self.channels = np.tile(signal, (4, 1)) + self.noise
        self.ref = 0.04 * rng.normal(size=(4, 4096))
        self.config = FilterChainConfig(low_hz=200.0, high_hz=3000.0)

    def test_all_three_keep_shape_and_do_not_mutate_input(self):
        before = self.channels.copy()
        output = apply_filter_chain(self.channels, self.ref, self.sr, config=self.config)
        self.assertEqual(output.shape, before.shape)
        self.assertEqual(output.dtype, np.dtype("float64"))
        self.assertTrue(np.all(np.isfinite(output)))
        np.testing.assert_array_equal(self.channels, before)

    def test_all_three_match_individual_sequential_calls(self):
        cfg = self.config
        x = butterworth_filter(self.channels, self.sr, low_hz=cfg.low_hz,
                               high_hz=cfg.high_hz, order=cfg.order)
        noise = butterworth_filter(self.ref, self.sr, low_hz=cfg.low_hz,
                                   high_hz=cfg.high_hz, order=cfg.order)
        x = spectral_subtraction(x, noise, self.sr,
                                 frame_length=cfg.frame_length, hop_length=cfg.hop_length,
                                 subtraction_strength=cfg.subtraction_strength,
                                 gain_floor=cfg.subtraction_gain_floor,
                                 smoothing_bins=cfg.smoothing_bins,
                                 time_smoothing_frames=cfg.time_smoothing_frames)
        x = wiener_filter(x, noise, self.sr,
                          frame_length=cfg.frame_length, hop_length=cfg.hop_length,
                          gain_floor=cfg.wiener_gain_floor,
                          smoothing_bins=cfg.smoothing_bins,
                          time_smoothing_frames=cfg.time_smoothing_frames)
        result = apply_filter_chain(self.channels, self.ref, self.sr, config=cfg)
        np.testing.assert_array_equal(result, x)

    def test_noise_reference_is_required(self):
        with self.assertRaisesRegex(ValueError, "noise_reference"):
            apply_filter_chain(self.channels, None, self.sr, config=self.config)

    def test_channel_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "те же микрофоны"):
            apply_filter_chain(self.channels, self.ref[:3], self.sr, config=self.config)

    def test_all_disabled_is_copy(self):
        cfg = FilterChainConfig(200, 3000, use_bandpass=False,
                                use_subtraction=False, use_wiener=False)
        result = apply_filter_chain(self.channels, None, self.sr, config=cfg)
        np.testing.assert_array_equal(result, self.channels)
        self.assertIsNot(result, self.channels)

    def test_only_bandpass_needs_no_noise_reference(self):
        cfg = FilterChainConfig(200, 3000, use_subtraction=False, use_wiener=False)
        result = apply_filter_chain(self.channels, None, self.sr, config=cfg)
        expected = butterworth_filter(self.channels, self.sr, low_hz=200,
                                      high_hz=3000)
        np.testing.assert_allclose(result, expected)

    def test_invalid_frequency_is_not_silently_adjusted(self):
        cfg = FilterChainConfig(100, 10000)
        with self.assertRaises(ValueError):
            apply_filter_chain(self.channels, self.ref, self.sr, config=cfg)


if __name__ == "__main__":
    unittest.main()
