"""Частотная фильтрация для предварительно синхронизированных каналов."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ._common import require_audio, require_sample_rate


def butterworth_filter(
    channels: np.ndarray,
    sample_rate: int,
    *,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Применить одинаковый фильтр Баттерворта ко всем микрофонам.

    low_hz: только нижняя граница -> ФВЧ; high_hz: только верхняя -> ФНЧ;
    обе границы -> полосовой фильтр.

    Обработка только законченного фрагмента записи: sosfiltfilt использует
    данные с обеих сторон отсчёта и не подходит для потокового режима.
    Новая матрица имеет ту же форму и тип float64; вход не модифицируется.
    """
    x = require_audio(channels)
    fs = require_sample_rate(sample_rate)
    nyquist = fs / 2.0

    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order должен быть целым положительным числом")
    if low_hz is None and high_hz is None:
        raise ValueError("Нужно задать хотя бы одну граничную частоту")
    for label, freq in (("low_hz", low_hz), ("high_hz", high_hz)):
        if freq is not None and (not np.isfinite(freq) or not 0 < freq < nyquist):
            raise ValueError(f"{label}: требуется 0 < частота < {nyquist:g} Гц")
    if low_hz is not None and high_hz is not None and low_hz >= high_hz:
        raise ValueError("low_hz должна быть меньше high_hz")

    # SOS (секции второго порядка) устойчивее прямого задания коэффициентов b, a.
    if low_hz is not None and high_hz is not None:
        sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    elif low_hz is not None:
        sos = butter(order, low_hz, btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(order, high_hz, btype="lowpass", fs=fs, output="sos")

    # Одинаковая передаточная функция применяется вдоль оси времени.
    # Двусторонний проход исключает фазовую задержку самого фильтра,
    # но требует данных за пределами текущего отсчёта и даёт краевые эффекты.
    try:
        return np.asarray(sosfiltfilt(sos, x, axis=-1), dtype=np.float64)
    except ValueError as exc:
        raise ValueError("Запись слишком короткая для фильтра с выбранным порядком") from exc
