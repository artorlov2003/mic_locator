"""Структурная проверка и диагностические признаки многоканального PCM-аудио."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._common import require_audio, require_sample_rate


@dataclass(frozen=True)
class ValidationReport:
    """Результат проверки: valid — корректность формата, warnings — признаки риска.

    valid=True НЕ означает, что звук относится к БПЛА, имеет высокий SNR или
    пригоден для оценки направления. Это отдельные задачи принятия решения.
    """

    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    channel_count: int
    sample_count: int
    rms: tuple[float, ...]
    peak: tuple[float, ...]
    dc_offset: tuple[float, ...]
    clipped_fraction: tuple[float, ...] | None


def validate_audio(
    channels: np.ndarray,
    sample_rate: int,
    *,
    min_samples: int = 256,
    silence_rms: float = 1e-6,
    clip_level: float | None = None,
    clip_fraction_limit: float = 0.001,
    dc_to_rms_limit: float = 0.2,
) -> ValidationReport:
    """Проверить форму, целостность и основные характеристики аудиоканалов.

    Контракт: channels.shape == (M, N), M>=2; dtype=float32/float64;
    отсчёты всех каналов соответствуют общей временной шкале.

    clip_level следует задавать только при известном масштабе амплитуд,
    например 0.999 для float PCM в диапазоне [-1, 1].
    """
    if not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples должен быть положительным целым")
    if not np.isfinite(silence_rms) or silence_rms < 0:
        raise ValueError("silence_rms должен быть неотрицательным")
    if clip_level is not None and (not np.isfinite(clip_level) or clip_level <= 0):
        raise ValueError("clip_level должен быть положительным")
    if not 0 <= clip_fraction_limit <= 1:
        raise ValueError("clip_fraction_limit должен быть между 0 и 1")
    if not np.isfinite(dc_to_rms_limit) or dc_to_rms_limit < 0:
        raise ValueError("dc_to_rms_limit должен быть неотрицательным")

    errors: list[str] = []
    try:
        require_sample_rate(sample_rate)
    except ValueError as exc:
        errors.append(str(exc))
    try:
        x = require_audio(channels)
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
        return ValidationReport(False, tuple(errors), (), 0, 0, (), (), (), None)

    m, n = x.shape
    if n < min_samples:
        errors.append(f"Недостаточно отсчётов: {n} < {min_samples}")

    dc = np.mean(x, axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.max(np.abs(x), axis=1)

    warnings: list[str] = []
    for i in range(m):
        if rms[i] <= silence_rms:
            warnings.append(f"Канал {i}: тишина или очень слабый сигнал")
        if rms[i] > 0 and abs(dc[i]) / rms[i] >= dc_to_rms_limit:
            warnings.append(f"Канал {i}: заметная постоянная составляющая")

    clipped: tuple[float, ...] | None = None
    if clip_level is not None:
        fractions = np.mean(np.abs(x) >= clip_level, axis=1)
        clipped = tuple(float(v) for v in fractions)
        for i, fraction in enumerate(fractions):
            if fraction > clip_fraction_limit:
                warnings.append(f"Канал {i}: возможное клиппирование ({fraction:.2%} отсчётов)")

    return ValidationReport(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        channel_count=m,
        sample_count=n,
        rms=tuple(float(v) for v in rms),
        peak=tuple(float(v) for v in peak),
        dc_offset=tuple(float(v) for v in dc),
        clipped_fraction=clipped,
    )
