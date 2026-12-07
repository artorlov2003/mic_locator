"""Аддитивный шум на каждом микрофоне: модели, масштаб и отношение сигнал/шум.

Зачем отдельный модуль. До сих пор все каналы строились как чистая задержка
одного и того же сигнала (core.shift_signal), то есть были идеально
когерентны. Это оптимистичный случай: когерентность γ² по формуле (3.17)
всегда выходила близка к единице, и было неясно, как решатель ведёт себя на
реалистичной записи. Здесь добавляется независимый шум в каждый канал —
именно независимый, потому что общий для всех каналов шум (например, шум
самого источника или ветра, наложенный до задержки) после shift_signal
остаётся скоррелированным и TDOA почти не портит. Портит оценку только
та часть, которая в разных микрофонах разная: собственный шум микрофона и
предусилителя.

Модель: x_i(t) = s(t − τ_i) + σ_i · n_i(t),  n_i — независимый процесс,
E[n_i] = 0, E[n_i²] = 1. Разные реализации n_i (разные seed по каналам),
поэтому шум не коррелирует между каналами, и его вклад в G_ij(f) мал.

Амплитуда задаётся ЧЕРЕЗ SNR, а не напрямую: σ подбирается так, чтобы
измеренное отношение сигнал/шум попало в заданное. Так удобнее, потому что
абсолютная амплитуда шума ничего не говорит — важен только её масштаб
относительно сигнала, а wav-файлы бывают разной громкости.
"""

from __future__ import annotations

import numpy as np

# Полоса по умолчанию для окрашенных моделей — рабочая полоса записи
# вертолёта (как в make_test_wavs.band_noise).
BAND_LO = 500.0
BAND_HI = 4000.0

# Список моделей шума для выпадающего списка в UI.
NOISE_KINDS = [
    ("none", "без шума"),
    ("white", "белый"),
    ("pink", "розовый (1/f)"),
    ("band", "полосовой 500…4000 Гц"),
    ("hum", "фон 50 Гц + гармоники"),
    ("wind", "ветер (низкочастотный)"),
]

NOISE_LABELS = dict(NOISE_KINDS)


# ------------------------------------------------------------- генераторы
def _shape_freq(n: int, sr: int, shape: str,
                lo: float = BAND_LO, hi: float = BAND_HI,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Белый шум, окрашенный в частотной области. Дисперсия нормируется к 1."""
    rng = rng if rng is not None else np.random.default_rng(0)
    white = rng.standard_normal(int(n))
    if shape == "white" or n < 4:
        out = white
    else:
        X = np.fft.rfft(white)
        f = np.fft.rfftfreq(int(n), d=1.0 / float(sr))

        if shape == "pink":
            # Спад 1/f по мощности: амплитуда ~ 1/sqrt(f), как в акустическом
            # фоне. Нулевую частоту обнуляем, иначе деление на ноль.
            scale = np.ones_like(f)
            scale[1:] = 1.0 / np.sqrt(f[1:])
            scale[0] = 0.0
            X = X * scale
        elif shape == "band":
            X = X * ((f >= lo) & (f <= hi))
        elif shape == "wind":
            # Ветер — энергия на низах, резкий спад выше ~200 Гц.
            scale = 1.0 / (1.0 + (f / 120.0) ** 2)
            X = X * scale
        elif shape == "hum":
            # Сетевой фон: узкие линии на 50 Гц и гармониках плюс немного
            # широкополосной составляющей (иначе процесс чисто тональный).
            X = X * 0.05
            for k in range(1, 6):
                fk = 50.0 * k
                if fk >= sr / 2.0:
                    break
                idx = int(round(fk * int(n) / float(sr)))
                if 0 <= idx < X.size:
                    X[idx] += 0.9 / k
        out = np.fft.irfft(X, n=int(n))

    # Нормировка к единичной дисперсии: тогда σ имеет смысл «амплитуды шума»
    # и не зависит от того, какую модель выбрали.
    sd = float(np.std(out))
    if sd > 0:
        out = out / sd
    return np.asarray(out, dtype=float)


def make_noise(n: int, sr: int, kind: str, channels: int = 4,
               seed: int = 0, band: tuple[float, float] | None = None) -> np.ndarray:
    """Независимый шум для каждого канала. Форма (channels, n), дисперсия 1.

    Разный seed на канал — ключевое: шум должен быть несовместным между
    микрофонами. Если подать один и тот же процесс во все каналы, он после
    задержки останется общим и GCC-PHAT его проигнорирует, а SNR будет
    выглядеть плохим при идеальном результате — вводящее в заблуждение.
    """
    if kind == "none" or channels <= 0 or n <= 0:
        return np.zeros((max(0, channels), max(0, int(n))), dtype=float)

    lo, hi = band if band is not None else (BAND_LO, BAND_HI)
    rows = []
    for ch in range(int(channels)):
        rng = np.random.default_rng(int(seed) * 1000 + ch)
        rows.append(_shape_freq(int(n), int(sr), kind, lo, hi, rng))
    return np.vstack(rows)


# ------------------------------------------------------------------ SNR
def sigma_for_snr(sig_power: float, snr_db: float) -> float:
    """σ шума по мощности сигнала и заданному SNR в дБ.

    SNR = 10·log10(P_s / P_n), P_n = σ². Отсюда σ = sqrt(P_s / 10^(SNR/10)).
    """
    p = max(float(sig_power), 0.0)
    return float(np.sqrt(p / (10.0 ** (float(snr_db) / 10.0))))


def snr_db(sig_power: float, noise_power: float) -> float:
    """SNR в дБ по двум мощностям. При нулевом шуме возвращает +inf."""
    n = float(noise_power)
    if n <= 0.0:
        return float("inf")
    s = max(float(sig_power), 1e-300)
    return float(10.0 * np.log10(s / n))


def snr_from_arrays(sig: np.ndarray, noise: np.ndarray) -> float:
    """Измеренный SNR: по мощности сигнала и фактически добавленного шума.

    Считается по средней мощности всех каналов — шум в каждом свой, поэтому
    усреднение по каналам корректно и не даёт интерференционных выбросов.
    """
    sig = np.asarray(sig, dtype=float)
    noise = np.asarray(noise, dtype=float)
    if sig.size == 0:
        return float("-inf")
    ps = float(np.mean(sig ** 2))
    pn = float(np.mean(noise ** 2)) if noise.size else 0.0
    return snr_db(ps, pn)


def add_noise(channels: np.ndarray, sr: int, kind: str = "none",
              snr_target_db: float = 20.0, seed: int = 0,
              band: tuple[float, float] | None = None,
              ref: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Добавить независимый шум в каналы. Возвращает (каналы, сводка).

    channels — массив формы (M, N): уже задержанные сигналы микрофонов.
    Шум масштабируется так, чтобы ПО ЦЕЛЕВОМУ SNR, а не по амплитуде: σ
    берётся из средней мощности каналов.

    ref — участок каналов, по которому считать мощность сигнала. Нужен,
    когда каналы дополнены длинной тишиной (задержка до дальнего
    источника): мощность всей такой записи — это мощность тишины, и шум
    вышел бы сильно слабее заданного. Если ref не задан, берётся весь
    массив. Шум при этом накладывается на ВСЕ каналы целиком, независимо
    от ref: микрофон шумит и тогда, когда сигнала нет.

    Сводка (info) содержит заданный и измеренный SNR, σ и мощность шума —
    её показываем в UI и в отчёте, чтобы результат можно было сравнивать
    между запусками.
    """
    ch = np.asarray(channels, dtype=float)
    r = ch if ref is None else np.asarray(ref, dtype=float)

    info = {
        "kind": kind,
        "kind_label": NOISE_LABELS.get(kind, kind),
        "snr_target_db": float(snr_target_db),
        "snr_db": float("inf"),
        "sigma": 0.0,
        "noise_power": 0.0,
        "sig_power": float(np.mean(r ** 2)) if r.size else 0.0,
        "enabled": False,
    }

    if kind == "none" or ch.ndim != 2 or ch.size == 0:
        return ch, info

    m, n = ch.shape
    sig_power = float(np.mean(r ** 2)) if r.size else 0.0
    sigma = sigma_for_snr(sig_power, snr_target_db)
    noise = make_noise(n, sr, kind, channels=m, seed=seed, band=band) * sigma

    info.update({
        "enabled": True,
        "sigma": float(sigma),
        "noise_power": float(sigma ** 2),
        # Измеренный SNR — по тому же участку, что и σ, иначе он разойдётся
        # с заданным ровно на ту же величину «тишины».
        "snr_db": snr_db(sig_power, float(sigma ** 2)),
    })
    return ch + noise, info

