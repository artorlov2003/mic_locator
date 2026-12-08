"""Внутренние проверки контракта данных для методов фильтрации."""

from __future__ import annotations

import numpy as np


def require_audio(channels: np.ndarray, name: str = "channels") -> np.ndarray:
    """Проверить синхронный массив float (M, N) и вернуть независимую копию float64."""
    array = np.asarray(channels)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] == 0:
        raise ValueError(f"{name}: нужен массив формы (M, N), M >= 2, N >= 1")
    if array.dtype.kind != "f":
        raise TypeError(f"{name}: ожидаются нормализованные вещественные float-отсчёты")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: обнаружены NaN или бесконечные значения")
    return np.array(array, dtype=np.float64, copy=True)


def require_sample_rate(sample_rate: int) -> int:
    """Частота дискретизации задаётся положительным целым числом Гц."""
    if (isinstance(sample_rate, (bool, np.bool_))
            or not isinstance(sample_rate, (int, np.integer))
            or sample_rate <= 0):
        raise ValueError("sample_rate должен быть положительным целым числом Гц")
    return int(sample_rate)
