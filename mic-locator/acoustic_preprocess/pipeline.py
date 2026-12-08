"""Последовательное применение трёх методов к синхронным микрофонным записям.

Внимание: двойная спектральная обработка может чрезмерно подавить источник.
Функция предназначена для сравнительных экспериментов с законченными записями,
а не для потоковой обработки и не гарантирует улучшения оценки направления.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._common import require_audio, require_sample_rate
from .filters import butterworth_filter
from .spectral import spectral_subtraction, wiener_filter


@dataclass(frozen=True)
class FilterChainConfig:
    """Явные параметры конвейера. Рабочая полоса задаётся вызывающей стороной."""

    low_hz: float
    high_hz: float
    order: int = 4
    frame_length: int = 1024
    hop_length: int = 256
    subtraction_strength: float = 1.0
    subtraction_gain_floor: float = 0.10
    wiener_gain_floor: float = 0.05
    smoothing_bins: int = 5
    time_smoothing_frames: int = 3
    use_bandpass: bool = True
    use_subtraction: bool = True
    use_wiener: bool = True


def apply_filter_chain(
    channels: np.ndarray,
    noise_reference: np.ndarray | None,
    sample_rate: int,
    *,
    config: FilterChainConfig,
) -> np.ndarray:
    """Применить полосовой фильтр, спектральное вычитание и винеровское взвешивание.

    Вход: синхронные float-каналы (M, N) и шумовой эталон (M, K) тех же
    микрофонов без целевого источника. Выход: новый float64-массив (M, N).

    Этапы можно выключить флагами config.use_* для сравнительных испытаний.
    Само наличие трёх этапов не означает, что их композиция оптимальна.
    """
    x = require_audio(channels)
    fs = require_sample_rate(sample_rate)

    if not isinstance(config, FilterChainConfig):
        raise TypeError("config должен иметь тип FilterChainConfig")
    if not all(isinstance(value, bool) for value in (
        config.use_bandpass, config.use_subtraction, config.use_wiener
    )):
        raise ValueError("Флаги use_* должны быть логическими")

    needs_noise = config.use_subtraction or config.use_wiener
    if needs_noise and noise_reference is None:
        raise ValueError("Для спектральных методов нужен noise_reference без источника")

    noise: np.ndarray | None = None
    if noise_reference is not None:
        noise = require_audio(noise_reference, name="noise_reference")
        if noise.shape[0] != x.shape[0]:
            raise ValueError("noise_reference должен содержать те же микрофоны")

    if config.use_bandpass:
        # Применяем ОДИНАКОВЫЙ фильтр к основной записи и к шумовому эталону.
        # Иначе оценка мощности шума не соответствовала бы спектру записи.
        x = butterworth_filter(
            x, fs, low_hz=config.low_hz, high_hz=config.high_hz,
            order=config.order,
        )
        if noise is not None:
            noise = butterworth_filter(
                noise, fs, low_hz=config.low_hz, high_hz=config.high_hz,
                order=config.order,
            )

    if config.use_subtraction:
        # Уменьшаем спектральную мощность фоновой помехи.
        # Общая маска по каналам уменьшает риск межканального фазового перекоса.
        x = spectral_subtraction(
            x, noise, fs,
            frame_length=config.frame_length,
            hop_length=config.hop_length,
            subtraction_strength=config.subtraction_strength,
            gain_floor=config.subtraction_gain_floor,
            smoothing_bins=config.smoothing_bins,
            time_smoothing_frames=config.time_smoothing_frames,
        )

    if config.use_wiener:
        # Вторая спектральная стадия обрабатывает уже подавленный сигнал.
        # Эталон шума остаётся исходным (после той же полосовой фильтрации).
        # Из-за этого возможна переоценка остаточного шума и переподавление.
        x = wiener_filter(
            x, noise, fs,
            frame_length=config.frame_length,
            hop_length=config.hop_length,
            gain_floor=config.wiener_gain_floor,
            smoothing_bins=config.smoothing_bins,
            time_smoothing_frames=config.time_smoothing_frames,
        )

    return x
