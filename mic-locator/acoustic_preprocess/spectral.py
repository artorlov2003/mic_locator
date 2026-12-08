"""Спектральное вычитание и винеровское взвешивание с общей маской каналов."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft, istft

from ._common import require_audio, require_sample_rate


def _check_inputs(
    channels: np.ndarray,
    noise_reference: np.ndarray,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    gain_floor: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    x = require_audio(channels)
    noise = require_audio(noise_reference, name="noise_reference")
    fs = require_sample_rate(sample_rate)
    if noise.shape[0] != x.shape[0]:
        raise ValueError("noise_reference: количество микрофонных каналов не совпадает")
    if not isinstance(frame_length, int) or frame_length < 16:
        raise ValueError("frame_length должен быть целым числом >= 16")
    if not isinstance(hop_length, int) or not 0 < hop_length <= frame_length // 2:
        raise ValueError("hop_length должен быть в диапазоне 1..frame_length//2")
    if x.shape[1] < frame_length or noise.shape[1] < frame_length:
        raise ValueError("Запись и эталон шума должны иметь не менее frame_length отсчётов")
    if not np.isfinite(gain_floor) or not 0 < gain_floor <= 1:
        raise ValueError("gain_floor должен лежать в (0, 1]")
    return x, noise, fs


def _stft(x: np.ndarray, fs: int, n: int, hop: int) -> np.ndarray:
    # Одна сетка STFT для всех каналов; дополнение нулями гарантирует покрытие.
    _, _, z = stft(
        x, fs=fs, window="hann", nperseg=n, noverlap=n - hop,
        boundary="zeros", padded=True, axis=-1,
    )
    return z


def _reconstruct(z: np.ndarray, fs: int, n: int, hop: int, length: int) -> np.ndarray:
    _, x = istft(
        z, fs=fs, window="hann", nperseg=n, noverlap=n - hop,
        input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2,
    )
    return np.asarray(x[..., :length], dtype=np.float64)


def _smoothed_gain(
    gain: np.ndarray, floor: float, bins: int, frames: int
) -> np.ndarray:
    if not isinstance(bins, int) or bins < 1 or bins % 2 == 0:
        raise ValueError("smoothing_bins должен быть нечётным целым числом >= 1")
    if not isinstance(frames, int) or frames < 1 or frames % 2 == 0:
        raise ValueError("time_smoothing_frames должен быть нечётным целым числом >= 1")
    if bins > 1:
        # Сглаживание по частоте подавляет отдельные узкие провалы маски.
        gain = uniform_filter1d(gain, size=bins, axis=0, mode="nearest")
    if frames > 1:
        # Сглаживание по времени уменьшает резкие изменения усиления:
        # они являются одной из причин музыкальных артефактов.
        gain = uniform_filter1d(gain, size=frames, axis=1, mode="nearest")
    return np.clip(gain, floor, 1.0)


def _spectral_process(
    channels: np.ndarray,
    noise_reference: np.ndarray,
    sample_rate: int,
    *,
    method: str,
    frame_length: int,
    hop_length: int,
    gain_floor: float,
    smoothing_bins: int,
    time_smoothing_frames: int,
    subtraction_strength: float,
) -> np.ndarray:
    x, ref, fs = _check_inputs(
        channels, noise_reference, sample_rate, frame_length, hop_length, gain_floor
    )
    if not np.isfinite(subtraction_strength) or subtraction_strength < 0:
        raise ValueError("subtraction_strength должен быть неотрицательным")

    X = _stft(x, fs, frame_length, hop_length)  # (M, частота, время)
    V = _stft(ref, fs, frame_length, hop_length)

    # Оцениваем спектр стационарной помехи по фрагменту без источника.
    # Усреднение по времени и каналам: для всех микрофонов одна маска.
    noise_power = np.mean(np.abs(V) ** 2, axis=(0, 2))[:, None]  # (F, 1)
    observed_power = np.mean(np.abs(X) ** 2, axis=0)  # (F, T)
    eps = np.finfo(np.float64).tiny

    if method == "subtraction":
        # Спектральное вычитание по мощности (не по комплексному спектру).
        clean_power = np.maximum(
            observed_power - subtraction_strength * noise_power,
            0.0,
        )
        gain = np.sqrt(clean_power / np.maximum(observed_power, eps))
    elif method == "wiener":
        # Упрощённое винеровское усиление по оценке мощности источника.
        signal_power = np.maximum(observed_power - noise_power, 0.0)
        gain = signal_power / np.maximum(signal_power + noise_power, eps)
    else:
        raise ValueError(f"Неизвестный метод фильтрации: {method}")

    gain = _smoothed_gain(gain, gain_floor, smoothing_bins, time_smoothing_frames)
    # Одинаковый действительный коэффициент для всех микрофонов.
    # Это уменьшает риск искусственных МЕЖканальных фазовых отличий,
    # но не гарантирует неизменность TDOA после обратного STFT.
    Y = X * gain[None, :, :]
    return _reconstruct(Y, fs, frame_length, hop_length, x.shape[1])


def spectral_subtraction(
    channels: np.ndarray,
    noise_reference: np.ndarray,
    sample_rate: int,
    *,
    frame_length: int = 1024,
    hop_length: int = 256,
    subtraction_strength: float = 1.0,
    gain_floor: float = 0.10,
    smoothing_bins: int = 5,
    time_smoothing_frames: int = 3,
) -> np.ndarray:
    """Спектральное вычитание мощности с нижним уровнем усиления.

    noise_reference — отдельная синхронная запись тех же M микрофонов БЕЗ
    целевого источника, с той же частотой дискретизации.

    Общая маска по M каналам минимизирует межканальные различия, но может
    быть хуже специализированных поканальных оценок при очень разном шуме.
    """
    return _spectral_process(
        channels, noise_reference, sample_rate,
        method="subtraction", frame_length=frame_length, hop_length=hop_length,
        gain_floor=gain_floor, smoothing_bins=smoothing_bins,
        time_smoothing_frames=time_smoothing_frames,
        subtraction_strength=subtraction_strength,
    )


def wiener_filter(
    channels: np.ndarray,
    noise_reference: np.ndarray,
    sample_rate: int,
    *,
    frame_length: int = 1024,
    hop_length: int = 256,
    gain_floor: float = 0.05,
    smoothing_bins: int = 5,
    time_smoothing_frames: int = 3,
) -> np.ndarray:
    """Упрощённое винеровское взвешивание по шумовому эталону.

    Это НЕ MMSE-STSA Эфраима–Малаха и НЕ пространственный Wiener-filter:
    применяется один вещественный спектральный коэффициент ко всем каналам.
    """
    return _spectral_process(
        channels, noise_reference, sample_rate,
        method="wiener", frame_length=frame_length, hop_length=hop_length,
        gain_floor=gain_floor, smoothing_bins=smoothing_bins,
        time_smoothing_frames=time_smoothing_frames,
        subtraction_strength=1.0,
    )
