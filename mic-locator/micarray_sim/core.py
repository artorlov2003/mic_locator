"""Геометрия решётки микрофонов, задержки и сдвиг сигнала."""

from __future__ import annotations

import numpy as np

try:
    from scipy.io import wavfile
except Exception:  # pragma: no cover - scipy обязателен
    wavfile = None

SPEED_OF_SOUND = 343.0  # м/с по умолчанию


def mic_positions(L: float, m: int = 4) -> np.ndarray:
    """Круговая решётка: центральный микрофон и M−1 по окружности диаметра L.

    Конфигурация (согласована с пользователем):
      * M1 — в центре, в точке (0, 0);
      * M2..M_M — равномерно по окружности радиуса L/2 = D/2,
        первый из них в точке (L/2, 0), далее против часовой стрелки.

    Параметр L — ДИАМЕТР описанной окружности. Максимальная база
    зависит от числа периферийных датчиков: между центром и краем — L/2,
    между крайними — не более L. Диаметр L достигается только если есть
    два диаметрально противоположных периферийных датчика.
    Для M=2 и M=3 геометрия не обеспечивает уникальный азимут на плоскости.

    Возвращает массив формы (m, 2): [x, y] для M1..M_m.
    """
    m = int(m)
    if m < 1:
        raise ValueError("число микрофонов m должно быть не меньше 1")
    pos = np.zeros((m, 2), dtype=float)
    if m == 1:
        return pos                      # единственный микрофон — в центре
    r = float(L) / 2.0
    k = m - 1                           # число микрофонов на окружности
    ang = 2.0 * np.pi * np.arange(k) / k
    pos[1:, 0] = r * np.cos(ang)
    pos[1:, 1] = r * np.sin(ang)
    return pos


def mic_labels(m: int = 4) -> list[str]:
    """Подписи микрофонов: ['M1', ..., 'M_m']."""
    return [f"M{i + 1}" for i in range(int(m))]


def distances(sx: float, sy: float, L: float, m: int = 4) -> np.ndarray:
    """Массив из m расстояний от источника (sx, sy) до каждого микрофона."""
    pos = mic_positions(L, m)
    dx = pos[:, 0] - sx
    dy = pos[:, 1] - sy
    return np.hypot(dx, dy)


def arrival_times(dists: np.ndarray, c: float) -> np.ndarray:
    """Помехи τ_i = d_i / c — полное время полёта в секундах."""
    return np.asarray(dists, dtype=float) / c


def delay_samples(delay_s: float, sr: int) -> float:
    """Сдвиг в отсчётах (дробный) для заданной задержки в секундах."""
    return float(delay_s) * int(sr)


# ---------------------------------------------------------------- пары (п. 2)

def pairs(m: int = 4) -> list[tuple[int, int]]:
    """Все неупорядоченные пары каналов (i, j), i < j. Для M=4 их шесть."""
    return [(i, j) for i in range(m) for j in range(i + 1, m)]


def pair_labels(m: int = 4) -> list[str]:
    """Подписи пар в порядке pairs(): ['M1-M2', 'M1-M3', ...]."""
    lab = mic_labels(m)
    return [f"{lab[i]}-{lab[j]}" for i, j in pairs(m)]


def pair_delays(taus: np.ndarray) -> np.ndarray:
    """Истинные задержки всех пар: τ_ij = τ_i − τ_j (соглашение теории, 4.2).

    Положительная величина означает, что i-й микрофон принял волну позже j-го.
    Возвращает массив формы (Nпар,) в том же порядке, что pairs().
    """
    taus = np.asarray(taus, dtype=float)
    return np.array([taus[i] - taus[j] for i, j in pairs(taus.size)])


def max_pair_delay(pos: np.ndarray, i: int, j: int, c: float) -> float:
    """Физический предел |τ_ij| ≤ d_ij / c (формула (6) теории), в секундах."""
    d = float(np.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
    return d / c


def max_pair_lag(pos: np.ndarray, i: int, j: int, c: float, sr: int) -> int:
    """Тот же предел в отсчётах: ⌈f_s · d_ij / c⌉ (формула (6))."""
    return int(np.ceil(max_pair_delay(pos, i, j, c) * int(sr)))


def _pad_front(samples: np.ndarray, lead: int) -> np.ndarray:
    """Добавить lead нулевых отсчётов в начало (тишина до сдвига)."""
    if lead < 0:
        raise ValueError("lead не может быть отрицательным")
    if lead == 0:
        return np.asarray(samples, dtype=float).copy()
    return np.concatenate([np.zeros(lead, dtype=float), np.asarray(samples, dtype=float)])


def shift_signal(
    samples: np.ndarray, delay_s: float, sr: int, max_delay_s: float = 0.0
) -> np.ndarray:
    """Абсолютный сдвиг сигнала на delay_s вправо: s(t - tau).

    Дробная задержка реализуется линейной интерполяцией (np.interp).
    Сигнал дополняется тишиной справа так, чтобы хвост уложился в max_delay_s,
    и тишиной слева на сам сдвиг, поэтому время полёта видно честно.

    Возвращает сдвинутый массив той же трактовки времени, что и входной
    (начала всех каналов выровнены по моменту излучения).
    """
    samples = np.asarray(samples, dtype=float)
    if samples.size == 0:
        return samples

    # Хвост: добиваем до max_delay_s, чтобы дальние хвосты не обрезались.
    tail = int(round(max_delay_s * int(sr)))
    if tail < 0:
        tail = 0

    padded = np.concatenate([samples, np.zeros(tail, dtype=float)])
    n = padded.size

    delay = float(delay_samples(delay_s, sr))
    lead = int(np.floor(delay))
    frac = delay - lead  # 0..1, всегда неотрицательна

    # s(t - tau) на сетке отсчётов: выходной отсчёт m читает вход в точке
    # (m - delay). Дробная часть интерполируется между соседними отсчётами,
    # а np.interp за пределами массива даёт краевое значение — это и есть
    # тишина до прихода волны. Длина выхода фиксирована: n, поэтому каналы
    # остаются сопоставимыми по общим индексам.
    m = np.arange(n, dtype=float)
    src = m - delay
    return np.interp(src, np.arange(n, dtype=float), padded)


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Прочитать wav: (моно-флоат-массив в [-1,1], sample_rate).

    Стерео приводится к моне усреднением каналов. Основной путь — scipy;
    если scipy нет, используется стандартный модуль wave (PCM 8/16/32 бит),
    чтобы CLI работал в минимальном окружении.
    """
    if wavfile is not None:
        sr, data = wavfile.read(path)
        data = np.asarray(data)

        # Масштаб PCM определяется ИСХОДНЫМ целочисленным типом.
        # Сначала нормализуем, затем сводим стерео к моно: обратный порядок
        # преобразует int16 в float64 и раньше пропускал нормировку вовсе.
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            if info.min == 0:  # WAV PCM 8 бит — беззнаковый, 128 — цифровой ноль.
                midpoint = (int(info.max) + 1) / 2.0
                data = (data.astype(np.float64) - midpoint) / midpoint
            else:
                scale = float(max(abs(int(info.min)), int(info.max)))
                data = data.astype(np.float64) / scale
        else:
            data = data.astype(np.float64)

        if data.ndim > 1:
            data = data.mean(axis=1)
        if not np.all(np.isfinite(data)):
            raise ValueError("WAV содержит NaN/Inf")
        return data, int(sr)

    return _load_wav_stdlib(path)


def _load_wav_stdlib(path: str) -> tuple[np.ndarray, int]:
    """Резервное чтение PCM-wav через стандартный модуль wave (без scipy)."""
    import wave as _wave

    with _wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())

    if width == 1:                      # 8-бит беззнаковый
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:                    # 16-бит знаковый
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:                    # 32-бит знаковый
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"неподдерживаемая разрядность wav: {width*8} бит")

    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)

    return data, int(sr)


def synth_sine(duration: float, sr: int, f0: float = 440.0, f1: float = 880.0) -> np.ndarray:
    """Тестовый сигнал — тональный чирп с линейно растущей частотой."""
    t = np.arange(int(duration * sr)) / sr
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * duration))
    env = np.minimum(1.0, t * 20.0) * np.minimum(1.0, (duration - t) * 20.0)
    return np.sin(phase) * env