"""Автономное использование трёх методов фильтрации без GUI и mic-locator."""

from __future__ import annotations

import numpy as np

from acoustic_preprocess import (
    validate_audio, butterworth_filter, spectral_subtraction, wiener_filter,
)


def main() -> None:
    fs = 22050
    rng = np.random.default_rng(42)
    t = np.arange(fs) / fs
    tone = 0.1 * np.sin(2 * np.pi * 600 * t)
    channels = np.stack([tone + rng.normal(0, 0.1, size=t.size) for _ in range(4)])

    report = validate_audio(channels, fs, clip_level=0.999)
    print("Формат корректен:", report.valid)
    print("Предупреждения:", report.warnings)
    if not report.valid:
        raise ValueError(report.errors)

    # Эталон шума: отдельный фрагмент того же модельного фонового процесса.
    noise_reference = rng.normal(0, 0.1, size=(4, fs // 2))
    methods = {
        "raw": channels,
        "butterworth": butterworth_filter(channels, fs, low_hz=250, high_hz=2500),
        "spectral_subtraction": spectral_subtraction(channels, noise_reference, fs),
        "wiener": wiener_filter(channels, noise_reference, fs),
    }
    for name, result in methods.items():
        print(f"{name}: shape={result.shape}, RMS={np.sqrt(np.mean(result**2)):.6f}")
    print("RMS не является метрикой точности локализации.")


if __name__ == "__main__":
    main()
