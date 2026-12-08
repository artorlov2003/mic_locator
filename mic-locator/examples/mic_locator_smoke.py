"""Минимальная совместимость с оригинальной функцией gcc.estimate_pair().

    Запуск после установки acoustic_preprocess в том же окружении, где доступен
    исходный проект micarray_sim (например, из корня mic-locator).
    Не изменяет исходные файлы программы.
"""

from __future__ import annotations

import numpy as np

from acoustic_preprocess import butterworth_filter
from micarray_sim import gcc


def main() -> None:
    fs = 22050
    rng = np.random.default_rng(16)
    source = rng.standard_normal(8000)
    delays = (0, 30, 61, 103)
    channels = np.stack([np.pad(source, (d, 150 - d)) for d in delays])
    filtered = butterworth_filter(channels, fs, low_hz=400, high_hz=4200)

    # Порядок пары фиксирует знак задержки: tau_i - tau_j.
    expected = delays[0] - delays[1]
    result = gcc.estimate_pair(filtered[0], filtered[1], fs, max_lag=150)
    actual = float(result["lag_fine"])
    print(f"Ожидалось: {expected} отсч., получено: {actual:.6f} отсч.")
    if abs(actual - expected) > 0.5:
        raise AssertionError("Оценка пары отклонилась от заданной задержки")


if __name__ == "__main__":
    main()
