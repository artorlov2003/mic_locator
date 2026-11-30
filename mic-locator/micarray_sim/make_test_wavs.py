"""Генерация тестовых WAV для демонстрации GCC-PHAT.

Все файлы — точно такого же формата, как
`a-short-noisy-sound-of-a-flying-helicopter.wav`:
моно, 16 бит, 22050 Гц, 31571 отсчёт (1.4318 с).

Запуск:  python -m micarray_sim.make_test_wavs [папка]
"""

from __future__ import annotations

import os
import sys
import wave

import numpy as np

# Формат — ровно как у образца вертолёта.
SR = 22050
N = 31571
AMP = 0.85  # запас до клиппирования


def _save(path: str, x: np.ndarray) -> None:
    """Записать моно 16-бит PCM без клиппирования."""
    x = np.asarray(x, dtype=float)
    peak = np.max(np.abs(x)) if x.size else 0.0
    if peak > 0:
        x = x / peak * AMP
    pcm = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _t() -> np.ndarray:
    return np.arange(N, dtype=float) / SR


def _fade(x: np.ndarray, ms: float = 5.0) -> np.ndarray:
    """Плавные края, чтобы не было щелчков на границах файла."""
    k = max(1, int(SR * ms / 1000.0))
    if x.size < 2 * k:
        return x
    env = np.ones(x.size)
    env[:k] = np.linspace(0.0, 1.0, k)
    env[-k:] = np.linspace(1.0, 0.0, k)
    return x * env


# --------------------------------------------------------------- сигналы
def tone_1k() -> np.ndarray:
    """Чистый тон 1000 Гц — идеальный случай фазовой неоднозначности."""
    t = _t()
    return _fade(np.sin(2 * np.pi * 1000.0 * t))


def tones_1k_10k() -> np.ndarray:
    """Две гармоники: 1 кГц и 10 кГц — широкий разрыв по частоте."""
    t = _t()
    return _fade(np.sin(2 * np.pi * 1000.0 * t)
                 + 0.6 * np.sin(2 * np.pi * 10000.0 * t))


def white_noise(seed: int = 1) -> np.ndarray:
    """Белый шум — идеально широкополосный, лучший случай для TDOA."""
    rng = np.random.default_rng(seed)
    return _fade(rng.standard_normal(N) * 0.3)


def pink_noise(seed: int = 2) -> np.ndarray:
    """Розовый шум (1/f) — ближе к реальному акустическому фону."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(N)
    X = np.fft.rfft(white)
    f = np.fft.rfftfreq(N, d=1.0 / SR)
    scale = np.ones_like(f)
    scale[1:] = 1.0 / np.sqrt(f[1:])
    scale[0] = 0.0
    return _fade(np.fft.irfft(X * scale, n=N) * 0.5)


def band_noise(lo: float = 500.0, hi: float = 4000.0, seed: int = 3) -> np.ndarray:
    """Полосовой шум 500…4000 Гц — рабочая полоса записи вертолёта."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(N)
    X = np.fft.rfft(white)
    f = np.fft.rfftfreq(N, d=1.0 / SR)
    mask = (f >= lo) & (f <= hi)
    X[~mask] = 0.0
    return _fade(np.fft.irfft(X, n=N) * 0.5)


def drone_like() -> np.ndarray:
    """Модель звука мультикоптера: гармоники винтов + широкополосный шум.

    Основная частота вращения ~110 Гц с гармониками (как в формуле (3)
    теоретической части) плюс шумовой фон.
    """
    t = _t()
    rng = np.random.default_rng(4)
    sig = np.zeros(N)
    f0 = 110.0
    for k in range(1, 26):
        fk = f0 * k
        if fk > SR / 2 - 200:
            break
        # Амплитуда падает с номером гармоники, небольшая расстройка частоты.
        a = 1.0 / (k ** 0.9)
        sig += a * np.sin(2 * np.pi * (fk * (1.0 + 0.004 * np.sin(2 * np.pi * 2.0 * t))) * t)
    sig += 0.35 * rng.standard_normal(N)          # широкополосный фон
    return _fade(sig)


def chirp_300_4000() -> np.ndarray:
    """Линейный чирп 300→4000 Гц: широкополосный, но нестационарный."""
    t = _t()
    f0, f1 = 300.0, 4000.0
    ph = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * t[-1]))
    return _fade(np.sin(ph))


FILES = {
    "test_1kHz.wav": tone_1k,
    "test_1kHz_10kHz.wav": tones_1k_10k,
    "test_white_noise.wav": white_noise,
    "test_pink_noise.wav": pink_noise,
    "test_band_noise_500_4000.wav": band_noise,
    "test_drone_like.wav": drone_like,
    "test_chirp_300_4000.wav": chirp_300_4000,
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0] if argv else "."
    os.makedirs(out, exist_ok=True)

    print(f"Формат: моно, 16 бит, {SR} Гц, {N} отсчётов "
          f"({N/SR:.4f} с) — как у образца вертолёта\n")
    for name, fn in FILES.items():
        x = fn()
        path = os.path.join(out, name)
        _save(path, x)
        # Читаем обратно: показываем то, что реально записано на диск.
        with wave.open(path, "rb") as w:
            d = np.frombuffer(w.readframes(w.getnframes()),
                              dtype="<i2").astype(float) / 32768.0
        rms = float(np.sqrt(np.mean(d ** 2)))
        print(f"  {name:<32} {os.path.getsize(path):>7} байт   "
              f"пик={np.max(np.abs(d)):.3f}  "
              f"RMS={20 * np.log10(max(rms, 1e-9)):>6.1f} дБ")
    print(f"\nГотово: {len(FILES)} файлов в {os.path.abspath(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
