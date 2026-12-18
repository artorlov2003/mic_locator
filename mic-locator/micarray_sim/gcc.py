"""GCC-PHAT для одного фрагмента — минимальная рабочая версия.

Соответствие пунктам плана:
  1. analyze_frame()      — обрезка всех каналов по одним границам, длина n
  2. core.pair_delays()   — эталон: истинные задержки и физический предел
  3. fft() / ifft()       — прямое и обратное преобразование, nfft >= 2n-1
  4. cross_spectrum()     — спектр одного канала на сопряжённый спектр другого
  5. phat()               — деление на модуль с малой добавкой
  6. ifft()               — корреляционная функция по лагам
  7. reindex_lags()       — «отрицательные лаги, ноль, положительные»
  8. find_peak()          — максимум только внутри физического предела
  9. parabolic_refine()  — уточнение по трём точкам
 10. analyze_frame()      — все пары одним циклом
 11. check_sign_flip(), check_transitivity() — проверки

Соглашение о знаке (как в теории, 4.2 и 3.8):
    τ_ij = τ_i − τ_j,   G_ij(f) = X_i(f) · conj(X_j(f))
Положительная τ_ij означает, что i-й микрофон принял волну ПОЗЖЕ j-го.

Запуск для отладки:
    python -m micarray_sim.gcc <wav> [n] [sx] [sy] [L] [c]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import core
from . import noise as noise_mod
from . import prepare as prepare_mod

EPS = 1e-12  # регуляризатор знаменателя PHAT (п. 5 плана)


# ------------------------------------------- построение каналов (с шумом)
def _signal_only(samples: np.ndarray) -> np.ndarray:
    """Только ненулевой участок записи, форма (1, k) — для оценки мощности.

    Нужно потому, что каналы после shift_signal дополняются тишиной до
    max_tau, а на дальней зоне max_tau огромно: при R = 20 км это 58 с, то
    есть 1.32 млн отсчётов против 31 тыс. полезных. Мощность, посчитанная
    по всей такой записи, — это мощность тишины, и шум, нормированный по
    ней, выходил бы на порядок слабее заданного SNR.

    Берём ИСХОДНУЮ запись, а не канал: канал сдвинут вперёд на τ, поэтому
    те же индексы указывали бы на ведущую тишину, а не на сигнал. Сдвиг
    мощность не меняет, так что по samples она считается верно.
    """
    x = np.asarray(samples, dtype=float).ravel()
    nz = np.flatnonzero(x != 0.0)
    if nz.size:
        x = x[int(nz[0]):int(nz[-1]) + 1]
    return x.reshape(1, -1)


def build_channels(samples: np.ndarray, sr: int, taus: np.ndarray,
                   noise_kind: str = "none", snr_db: float = 20.0,
                   noise_seed: int = 0) -> tuple[list, dict]:
    """Задержать сигнал по всем каналам и добавить независимый шум каждому.

    Единая точка сборки каналов: и одиночный кадр (analyze_frame), и
    многокадровый анализ (analyze_multiframe), и отладочная печать в CLI
    строят каналы одинаково. Раньше это был список-генератор в трёх местах,
    и добавление шума пришлось бы дублировать.

    Шум накладывается ПОСЛЕ задержки: он собственный шум микрофона и
    предусилителя, а не свойство источника. Если наложить шум до
    shift_signal, он задержится вместе с сигналом и останется общим для
    всех каналов — тогда он почти не влияет на TDOA, и SNR в отчёте
    выглядел бы плохим при идеальной оценке.

    Шум добавляется на ВСЮ длину канала (микрофон шумит и в тишине), но
    масштаб σ берётся по мощности полезного участка — см. _signal_only.

    Возвращает (список каналов, сводка по шуму). При kind="none" сводка
    содержит snr_db = inf и enabled = False.
    """
    taus = np.asarray(taus, dtype=float)
    max_tau = float(np.max(taus)) if taus.size else 0.0
    chans = [core.shift_signal(samples, float(t), sr, max_tau) for t in taus]

    if noise_kind == "none" or not chans:
        info = noise_mod.add_noise(np.zeros((0, 0)), sr, "none", snr_db,
                                   noise_seed)[1]
        return chans, info

    arr = np.vstack(chans)
    # Мощность сигнала берём из ИСХОДНОЙ записи, а не из канала: канал
    # сдвинут на τ (при R = 20 км это 1.29 млн отсчётов вперёд), поэтому
    # те же индексы попадают не на сигнал, а на ведущую тишину. Сдвиг не
    # меняет мощности, так что оценка по samples корректна.
    arr, info = noise_mod.add_noise(arr, sr, noise_kind, snr_db, seed=noise_seed,
                                    ref=_signal_only(samples))
    return [arr[i] for i in range(arr.shape[0])], info



# --------------------------------------------------------------- 3. Фурье
def fft(x: np.ndarray) -> np.ndarray:
    """Прямое дискретное преобразование Фурье (X[k] = Σ x[n] e^{-j2πkn/N})."""
    return np.fft.fft(np.asarray(x, dtype=float))


def ifft(X: np.ndarray) -> np.ndarray:
    """Обратное ДПФ. Возвращает комплексный массив (мнимая часть ≈ 0)."""
    return np.fft.ifft(np.asarray(X, dtype=complex))


def nfft_for(n: int) -> int:
    """Длина преобразования не меньше 2n−1 — иначе корреляция циклическая.

    2n−1 для линейной корреляции двух последовательностей длины n.
    Результат округляется вверх до степени двойки: это даёт и чётность
    (число частотных отсчётов целое, переиндексация лагов однозначна),
    и работу radix-2 FFT. Для n = 4096 получается то же 8192, что и
    раньше, поэтому результаты раздела 6 не меняются; для «неудобных» n
    вроде 1000 прежний вариант давал 2000 и заметно замедлял обработку.
    """
    need = 2 * int(n) - 1
    if need < 1:
        need = 1
    return 1 << (int(need) - 1).bit_length()


# --------------------------------------------------- 4, 5. Кросс-спектр, PHAT
def cross_spectrum(xi: np.ndarray, xj: np.ndarray, nfft: int) -> np.ndarray:
    """G_ij(f) = X_i(f) · conj(X_j(f)). Оба канала дополняются нулями до nfft."""
    Xi = fft(np.pad(np.asarray(xi, dtype=float), (0, nfft - len(xi))))
    Xj = fft(np.pad(np.asarray(xj, dtype=float), (0, nfft - len(xj))))
    return Xi * np.conj(Xj)


def phat(G: np.ndarray, eps: float = EPS) -> np.ndarray:
    """PHAT-нормировка: G / (|G| + eps). Модуль обнуляется, остаётся фаза."""
    return G / (np.abs(G) + eps)


# ------------------------------------------------- 6, 7. Корреляция и лаги
def correlate_phat(xi: np.ndarray, xj: np.ndarray, nfft: int | None = None,
                   eps: float = EPS) -> np.ndarray:
    """Обратное Фурье от PHAT-нормированного кросс-спектра — корреляция по лагам."""
    n = max(len(xi), len(xj))
    if nfft is None:
        nfft = nfft_for(n)
    return ifft(phat(cross_spectrum(xi, xj, nfft), eps))


def reindex_lags(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Переиндексация: массив вида «отрицательные лаги, ноль, положительные».

    Вход — результат ifft, где индекс k соответствует лагу k при k ≤ N/2
    и лагу k−N при k > N/2 (для чётного N). Возвращает (lags, values),
    где lags идёт от −N/2 до +N/2−1 по возрастанию.
    """
    corr = np.asarray(corr)
    N = corr.size
    half = N // 2
    lags = np.arange(-half, half)
    # хвост [half:] — это отрицательные лаги в порядке возрастания: −half … −1
    values = np.concatenate([corr[half:], corr[:half]])
    return lags, values


# ------------------------------------------------------- 8. Поиск пика
def find_peak(lags: np.ndarray, values: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Максимум ТОЛЬКО внутри |lag| ≤ max_lag. Возвращает (лаг, значение).

    Реализованная часть корреляции вещественна; берём действительную часть,
    чтобы знак пика не зависел от накопленной мнимой погрешности ifft.
    """
    values = np.real(values)
    mask = np.abs(lags) <= int(max_lag)
    if not np.any(mask):
        raise ValueError(f"пустой диапазон поиска: max_lag={max_lag}")
    idx = np.flatnonzero(mask)
    k = idx[int(np.argmax(values[idx]))]
    return int(lags[k]), float(values[k])


# ------------------------------------------------ 9. Уточнение по трём точкам
def parabolic_refine(lags: np.ndarray, values: np.ndarray, k: int,
                     want_curv: bool = False):
    """Дробный лаг по трём точкам вокруг максимума (парабола через y−1, y0, y+1).

    Возвращает уточнённый лаг. Если максимум на самом краю массива или
    знаменатель вырожден, возвращает целочисленный лаг без уточнения.

    want_curv=True возвращает пару (лаг, кривизна). Кривизна — это знаменатель
    параболы y₋ − 2y₀ + y₊; она обратно пропорциональна квадрату ширины пика
    и нужна для оценки угловой неопределённости.
    """
    values = np.real(values)
    i = int(np.flatnonzero(lags == k)[0])
    if i <= 0 or i >= values.size - 1:
        return (float(k), 0.0) if want_curv else float(k)
    y0, y1, y2 = values[i - 1], values[i], values[i + 1]
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-15:
        return (float(k), 0.0) if want_curv else float(k)
    delta = 0.5 * (y0 - y2) / denom
    # параболическое уточнение не должно уводить дальше половины отсчёта
    delta = float(np.clip(delta, -0.5, 0.5))
    lag_fine = float(k) + delta
    return (lag_fine, float(denom)) if want_curv else lag_fine


# ---------------------------------------------------- одиночная пара
def estimate_pair(xi: np.ndarray, xj: np.ndarray, sr: int, max_lag: int,
                  nfft: int | None = None, eps: float = EPS,
                  keep_steps: bool = False,
                  frequency_band: tuple[float, float] | None = None) -> dict:
    """Оценка задержки одной пары. Один вызов — все пары идут циклом.

    keep_steps=True дополнительно возвращает промежуточные величины
    (спектры каналов, кросс-спектр, веса PHAT), чтобы их можно было
    показать на графиках при объяснении алгоритма.
    """
    xi = np.asarray(xi, dtype=float)
    xj = np.asarray(xj, dtype=float)
    n = max(len(xi), len(xj))
    if nfft is None:
        nfft = nfft_for(n)

    Xi = fft(np.pad(xi, (0, nfft - len(xi))))
    Xj = fft(np.pad(xj, (0, nfft - len(xj))))
    G = Xi * np.conj(Xj)
    W = phat(G, eps)
    frequency_mask = None
    if frequency_band is not None:
        f_lo, f_hi = map(float, frequency_band)
        if not (0 < f_lo < f_hi < sr / 2):
            raise ValueError("Границы маски GCC-PHAT должны быть внутри (0, fs/2)")
        freqs_mask = np.fft.fftfreq(nfft, 1.0 / sr)
        frequency_mask = (np.abs(freqs_mask) >= f_lo) & (np.abs(freqs_mask) <= f_hi)
        if not np.any(frequency_mask):
            raise ValueError("Частотная маска GCC-PHAT не содержит ни одного бинa")
        # PHAT делит спектр на модуль. Одного полосового фильтра мало:
        # ослабленные внеполосные бины могут получить единичный вес из-за
        # нормировки. Здесь действительно исключаем их из суммы фаз.
        W = np.where(frequency_mask, W, 0.0)
    corr = ifft(W)
    lags, values = reindex_lags(corr)
    lag, peak = find_peak(lags, values, max_lag)
    lag_fine, curv = parabolic_refine(lags, values, lag, want_curv=True)

    # Выраженность пика: во сколько раз он выше среднего уровня в пределах
    # физического диапазона. Без этой величины нельзя ни взвешивать пары,
    # ни оценивать ширину сектора по углу (solve.py).
    in_range = np.abs(lags) <= int(max_lag)
    reals = np.real(values)
    ref = float(np.mean(np.abs(reals[in_range]))) if np.any(in_range) else 0.0
    mu = float(peak / ref) if ref > 0 else 0.0

    out = {
        "lag": lag,                          # целочисленный лаг, отсчёты
        "lag_fine": lag_fine,                # уточнённый лаг, отсчёты (дробный)
        "tau": lag / sr,                     # целочисленная оценка, с
        "tau_fine": lag_fine / sr,           # уточнённая оценка, с
        "peak": peak,                        # значение корреляции в максимуме
        "mu": mu,                            # выраженность пика (peak / средний уровень)
        "curv": curv,                        # кривизна d2C/dlag2 в максимуме
        "lags": lags,
        "values": reals,
        "max_lag": int(max_lag),
    }
    if keep_steps:
        freqs = np.fft.fftfreq(nfft, d=1.0 / sr)
        out["steps"] = {
            "Xi": Xi, "Xj": Xj,           # комплексные спектры каналов
            "G": G,                        # кросс-спектр
            "W": W,                        # после PHAT-нормировки
            "freqs": freqs,
            "nfft": nfft,
            "frequency_mask": frequency_mask,
        }
    return out


# ================================================ многокадровая когерентность
def coherence(xi_frames: np.ndarray, xj_frames: np.ndarray,
              nfft: int) -> np.ndarray:
    """Нормированная квадратичная когерентность по формуле (3.17).

        gamma^2(f) = |S_ij(f)|^2 / (S_ii(f) * S_jj(f)),   S_ij = E[X_i conj(X_j)]

    Математическое ожидание заменяется усреднением по кадрам (Уэлч, [16]).
    Величина лежит в [0, 1] и показывает, насколько устойчиво связаны каналы
    на данной частоте. Ключевое свойство: она НЕ зависит от общего уровня
    сигнала, поэтому тихий, но когерентный источник даёт высокое значение.

    Диагональ (f = 0 и Найквист) не используется: там нормировка вырождена.
    """
    xi_frames = np.atleast_2d(np.asarray(xi_frames, dtype=float))
    xj_frames = np.atleast_2d(np.asarray(xj_frames, dtype=float))

    Xi = np.fft.fft(xi_frames, n=nfft, axis=1)
    Xj = np.fft.fft(xj_frames, n=nfft, axis=1)

    Sij = np.mean(Xi * np.conj(Xj), axis=0)
    Sii = np.mean(np.abs(Xi) ** 2, axis=0)
    Sjj = np.mean(np.abs(Xj) ** 2, axis=0)

    denom = Sii * Sjj
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma2 = np.where(denom > 0, np.abs(Sij) ** 2 / denom, 0.0)

    # Когерентность по определению не превышает единицы; численный шум убираем.
    gamma2 = np.clip(gamma2, 0.0, 1.0)
    return gamma2


def windows_for(samples: np.ndarray, n: int, n_frames: int,
                hop: int | None = None) -> np.ndarray:
    """Нарезать n_frames окон длины n с шагом hop (по умолчанию n//2).

    Требование п. 3.3 теории: одинаковые индексные границы для всех каналов —
    выполняется само собой, потому что режем одну и ту же запись.
    Возвращает массив (n_frames, n). Если данных меньше, чем нужно, окон
    будет меньше — вызывающий код обязан это учесть.
    """
    samples = np.asarray(samples, dtype=float)
    n = int(n)
    if hop is None:
        hop = max(1, n // 2)
    hop = max(1, int(hop))
    out = []
    for q in range(int(n_frames)):
        s = q * hop
        if s + n > samples.size:
            break
        out.append(samples[s:s + n])
    if not out:
        return np.zeros((0, n), dtype=float)
    return np.vstack(out)


def coherence_band(gamma2: np.ndarray, freqs: np.ndarray, sr: int,
                   f_lo: float = 100.0, f_hi: float | None = None,
                   threshold: float = 0.5) -> dict:
    """Сводка когерентности по полосе: средняя, медиана, доля выше порога.

    Диапазон ниже 100 Гц исключается по умолчанию: там сказываются дрейф,
    постоянная составляющая и оконная утечка, а не распространение волны.
    """
    nfft = gamma2.size
    half = nfft // 2
    f = np.abs(freqs[:half])
    g = gamma2[:half]
    if f_hi is None:
        f_hi = sr / 2.0 * 0.95
    m = (f >= f_lo) & (f <= f_hi)
    if not np.any(m):
        return {"mean": 0.0, "median": 0.0, "frac_above": 0.0,
                "band_lo": float(f_lo), "band_hi": float(f_hi),
                "freqs": f, "gamma2": g, "mask": m}
    gg = g[m]
    return {
        "mean": float(np.mean(gg)),
        "median": float(np.median(gg)),
        "frac_above": float(np.mean(gg >= threshold)),
        "band_lo": float(f_lo),
        "band_hi": float(f_hi),
        "freqs": f,
        "gamma2": g,
        "mask": m,
    }


# ================================================ многокадровый анализ
def analyze_multiframe(samples: np.ndarray, sr: int, sx: float, sy: float,
                       L: float, c: float, n: int, n_frames: int = 5,
                       hop: int | None = None, eps: float = EPS,
                       start_offset: int = 0, noise_kind: str = "none",
                       snr_db: float = 20.0, noise_seed: int = 0,
                       m: int = 4,
                       denoise=None) -> dict:
    """Анализ по нескольким перекрывающимся кадрам.

    Зачем это нужно. Одиночный кадр не позволяет оценить, насколько
    устойчива оценка: не с чем сравнить. Несколько кадров дают сразу две
    независимые характеристики качества, обе без знания истины:

      1) когерентность по формуле (3.17) — насколько согласованы каналы
         на каждой частоте. Не зависит от громкости, различает тон и шум.
      2) разброс парных задержек между кадрами — прямая статистика
         повторяемости результата.

    n_frames — ЧИСЛО КАДРОВ (параметр, а не константа): это главный рычаг
    компромисса «устойчивость против локальности во времени» из п. 3.3.
    hop — шаг между кадрами в отсчётах, по умолчанию n//2 (перекрытие 50 %).

    noise_kind / snr_db / noise_seed — аддитивный шум на микрофонах
    (модуль noise). "none" выключает его; seed фиксирует реализацию, чтобы
    сравнение параметров шло на одном и том же шуме.

    denoise — prepare.DenoiseSettings. Фильтрация выполняется ДО нарезки на
    кадры, по всей записи: методы некаузальны, и обработка каждого кадра
    отдельно дала бы свои краевые эффекты в каждом канале, то есть
    искусственный межканальный сдвиг — прямую ошибку TDOA.
    """
    pos = core.mic_positions(L, m)
    m = pos.shape[0]
    taus = core.arrival_times(core.distances(sx, sy, L, m), c)
    prep = prepare_mod.prepare_channels(
        samples, sr, taus, noise_kind, snr_db, noise_seed, denoise=denoise)
    if m >= 2 and prep.validation is not None and not prep.validation.valid:
        raise ValueError("Входные каналы не прошли валидацию: "
                         + "; ".join(prep.validation.errors))
    channels = prep.channels
    noise_info = prep.noise_info
    used_band = (prep.denoise_info.get("working_band_hz")
                 if prep.denoise_info.get("applied") else None)

    true_pairs = core.pair_delays(taus)
    max_lags = np.array([core.max_pair_lag(pos, i, j, c, sr)
                         for i, j in core.pairs(m)])

    start0 = max(0, int(np.floor(taus.min() * sr)))
    total = min(len(ch) for ch in channels)
    start = min(max(start0 + int(start_offset), 0), max(0, total - 1))

    # Нарезаем окна по каждому каналу. hop по умолчанию n//2.
    if hop is None:
        hop = max(1, int(n) // 2)
    frames_per_ch = []
    for ch in channels:
        seg = ch[start:]
        frames_per_ch.append(windows_for(seg, n, n_frames, hop=hop))

    n_win = min(f.shape[0] for f in frames_per_ch)
    if n_win == 0:
        return {"ok": False, "reason": "не хватает данных на один кадр",
                "n_frames_used": 0}

    nfft = nfft_for(int(n))

    # --- 1. Когерентность по всем парам ---
    pair_list = core.pairs(m)
    coh = {}
    for (i, j), ml in zip(pair_list, max_lags):
        g2 = coherence(frames_per_ch[i][:n_win], frames_per_ch[j][:n_win], nfft)
        freqs = np.fft.fftfreq(nfft, d=1.0 / sr)
        if used_band is None:
            coh[(i, j)] = coherence_band(g2, freqs, sr)
        else:
            coh[(i, j)] = coherence_band(g2, freqs, sr,
                                         f_lo=used_band[0], f_hi=used_band[1])

    # --- 2. Парные задержки по каждому кадру ---
    lags_per_frame = {p: [] for p in pair_list}
    for q in range(n_win):
        for (i, j), ml in zip(pair_list, max_lags):
            est = estimate_pair(frames_per_ch[i][q], frames_per_ch[j][q],
                                sr, int(ml), nfft=nfft, eps=eps,
                                frequency_band=used_band)
            lags_per_frame[(i, j)].append(est["lag_fine"])

    # --- 3. Сводка по парам: медиана и разброс ---
    labels = core.mic_labels(m)
    pair_stats = []
    for idx, (i, j) in enumerate(pair_list):
        vals = np.asarray(lags_per_frame[(i, j)], dtype=float)
        med = float(np.median(vals))
        spread = float(np.std(vals))
        cb = coh[(i, j)]
        # Когерентностно-взвешенный лаг: сдвиг медианы к более надёжным кадрам
        # здесь не делаем — оставляем простую медиану, она устойчивее.
        pair_stats.append({
            "pair": (i, j),
            "label": f"{labels[i]}-{labels[j]}",
            "lag_median": med,
            "lag_spread": spread,
            "lag_true": float(true_pairs[idx] * sr),
            "max_lag": int(max_lags[idx]),
            "coherence_mean": cb["mean"],
            "coherence_frac": cb["frac_above"],
            "per_frame": vals,
        })

    return {
        "ok": True,
        "n_frames_used": int(n_win),
        "n_frames_requested": int(n_frames),
        "hop": int(hop),
        "n": int(n),
        "nfft": int(nfft),
        "start": int(start),
        "sr": int(sr),
        "pos": pos,
        "taus": taus,
        "pair_stats": pair_stats,
        "coherence": coh,
        "frames_per_ch": frames_per_ch,
        "noise": noise_info,
        "denoise": prep.denoise_info,
    }


# ============================================================ ЭТАП A: анализ
def analyze_frame(samples: np.ndarray, sr: int, sx: float, sy: float,
                  L: float, c: float, n: int, eps: float = EPS,
                  start_offset: int = 0, noise_kind: str = "none",
                  snr_db: float = 20.0, noise_seed: int = 0,
                  m: int = 4,
                  denoise=None) -> dict:
    """Полный анализ одного фрагмента: эталон, все пары, проверки.

    samples — моно-сигнал-источник (то, что подаётся в shift_signal).
    n       — длина фрагмента в отсчётах; все m каналов режутся по одним
              и тем же границам.
    m       — число микрофонов круговой решётки (M1 в центре, остальные
              по окружности диаметра L).
    start_offset — дополнительный сдвиг точки отсчёта, в отсчётах.
              По умолчанию 0: окно начинается с прихода волны на самый
              ближний микрофон (start = floor(min τ · sr)). Положительное
              значение сдвигает окно позже, отрицательное — раньше.
    noise_kind / snr_db / noise_seed — аддитивный шум на микрофонах:
              независимый процесс в каждом канале (см. noise.py).
    denoise — prepare.DenoiseSettings: необязательное шумоподавление
              (acoustic_preprocess). Применяется ко ВСЕЙ записи до нарезки.
    """
    pos = core.mic_positions(L, m)
    m = pos.shape[0]
    dists = core.distances(sx, sy, L, m)
    taus = core.arrival_times(dists, c)

    # Честное общее время: сигнал добивается тишиной справа на max(τ), как в
    # app.refresh(), поэтому каналы выровнены по моменту излучения.
    prep = prepare_mod.prepare_channels(
        samples, sr, taus, noise_kind, snr_db, noise_seed, denoise=denoise)
    if m >= 2 and prep.validation is not None and not prep.validation.valid:
        raise ValueError("Входные каналы не прошли валидацию: "
                         + "; ".join(prep.validation.errors))
    channels = prep.channels
    noise_info = prep.noise_info
    used_band = (prep.denoise_info.get("working_band_hz")
                 if prep.denoise_info.get("applied") else None)

    # 2. Эталон
    true_pairs = core.pair_delays(taus)                 # с, τ_i − τ_j
    true_lags = true_pairs * sr                         # отсчёты (дробные)
    max_lags = np.array([core.max_pair_lag(pos, i, j, c, sr)
                         for i, j in core.pairs(len(taus))])

    # Обрезка: по одному и тому же началу для всех каналов.
    # Базовая точка отсчёта — приход волны на самый ближний микрофон
    # (min τ). Пользователь может сдвинуть её через start_offset.
    start0 = max(0, int(np.floor(taus.min() * sr)))
    total = min(len(ch) for ch in channels)

    start = start0 + int(start_offset)
    # Держим окно внутри доступных данных.
    max_start = max(0, total - 1)
    if start < 0:
        start = 0
    if start > max_start:
        start = max_start
    n_eff = min(int(n), max(1, total - start))
    frame = [np.asarray(ch[start:start + n_eff], dtype=float) for ch in channels]

    nfft = nfft_for(n_eff)

    # 10. Все пары одним циклом
    labels = core.mic_labels(m)
    results = []
    for (i, j), tau_true, lag_true, ml in zip(
            core.pairs(len(taus)), true_pairs, true_lags, max_lags):
        est = estimate_pair(frame[i], frame[j], sr, int(ml), nfft=nfft, eps=eps,
                            keep_steps=True, frequency_band=used_band)
        est.update({
            "pair": (i, j),
            "label": f"{labels[i]}-{labels[j]}",
            "tau_true": float(tau_true),
            "lag_true": float(lag_true),
            "frame_i": frame[i],
            "frame_j": frame[j],
        })
        results.append(est)

    # Спектрограмма (водопад) первого канала кадра — для объяснения шага Фурье.
    spec_f, spec_t, spec_db = spectrogram(frame[0], sr)

    return {
        "sr": sr, "n": n_eff, "nfft": nfft, "start": start,
        "start0": start0, "start_offset": int(start_offset), "total": total,
        "taus": taus, "dists": dists, "pos": pos,
        "max_tau": float(taus.max()), "pairs": results,
        "frame": frame,
        "noise": noise_info,
        "denoise": prep.denoise_info,
        "spec_freqs": spec_f, "spec_times": spec_t, "spec_db": spec_db,
    }


def spectrogram(x: np.ndarray, sr: int, win: int = 256, hop: int = 64,
                db_floor: float = 60.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Водопад |STFT| в дБ по одному каналу: (частоты, времена, матрица дБ).

    win — длина окна Хэнна, hop — шаг между окнами. Матрица ориентирована
    как (частота, время): строки — частоты, столбцы — кадры.
    """
    x = np.asarray(x, dtype=float)
    if x.size < win:
        win = max(8, x.size // 2)
    w = np.hanning(win)
    n_frames = 1 + max(0, (x.size - win)) // max(1, hop)
    n_frames = max(1, n_frames)
    spec = np.empty((win // 2 + 1, n_frames), dtype=float)
    for q in range(n_frames):
        seg = x[q * hop: q * hop + win]
        if seg.size < win:
            seg = np.pad(seg, (0, win - seg.size))
        spec[:, q] = np.abs(np.fft.rfft(seg * w))
    ref = spec.max() if spec.size else 1.0
    if ref <= 0:
        ref = 1.0
    db = 20.0 * np.log10(np.maximum(spec / ref, 1e-12))
    db = np.maximum(db, -db_floor)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    times = (np.arange(n_frames) * hop + win / 2.0) / sr * 1000.0
    return freqs, times, db


# ============================================================ 11. Проверки
def check_transitivity(pairs_result: list[dict], m: int = 4,
                       tol_lag: float = 1.0) -> list[dict]:
    """Транзитивность: τ_ik ≈ τ_ij + τ_jk для всех троек i<j<k."""
    lag_of = {}
    for r in pairs_result:
        i, j = r["pair"]
        lag_of[(i, j)] = r["lag_fine"]
    labels = core.mic_labels(m)
    out = []
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                lhs = lag_of[(i, k)]
                rhs = lag_of[(i, j)] + lag_of[(j, k)]
                out.append({
                    "triple": f"{labels[i]}-{labels[j]}-{labels[k]}",
                    "lhs": lhs, "rhs": rhs, "diff": lhs - rhs,
                    "ok": abs(lhs - rhs) <= tol_lag,
                })
    return out


def check_errors(pairs_result: list[dict], sr: int) -> list[dict]:
    """Ошибка против эталона в отсчётах и микросекундах."""
    out = []
    for r in pairs_result:
        err_lag = r["lag_fine"] - r["lag_true"]
        out.append({
            "label": r["label"],
            "err_lag": err_lag,
            "err_us": err_lag / sr * 1e6,
        })
    return out


# ================================================================= CLI
def _run_sign_flip(frame, pairs_result, sr, eps=EPS) -> list[dict]:
    """Практическая проверка антисимметрии: считаем (j,i) и сравниваем с −τ_ij."""
    out = []
    for r in pairs_result:
        i, j = r["pair"]
        rev = estimate_pair(frame[j], frame[i], sr, r["max_lag"], eps=eps)
        diff = rev["lag_fine"] + r["lag_fine"]      # должно быть ≈ 0
        out.append({
            "label": r["label"], "fwd": r["lag_fine"],
            "rev": rev["lag_fine"], "sum": diff, "ok": abs(diff) <= 1.0,
        })
    return out


def main(argv: list[str] | None = None) -> int:
    # Консоль Windows часто в cp1251 и не умеет τ/кириллицу — переводим в UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="GCC-PHAT, один фрагмент")
    ap.add_argument("wav")
    ap.add_argument("n", nargs="?", type=int, default=4096,
                    help="длина фрагмента в отсчётах (по умолчанию 4096)")
    ap.add_argument("sx", nargs="?", type=float, default=-2.0)
    ap.add_argument("sy", nargs="?", type=float, default=1.5)
    ap.add_argument("L", nargs="?", type=float, default=2.0,
                    help="диаметр окружности решётки, м")
    ap.add_argument("c", nargs="?", type=float, default=core.SPEED_OF_SOUND)
    ap.add_argument("-m", "--mics", type=int, default=4,
                    help="число микрофонов (M1 в центре, остальные по "
                         "окружности; по умолчанию 4)")
    ap.add_argument("--noise", default="none",
                    choices=[k for k, _ in noise_mod.NOISE_KINDS],
                    help="модель шума на микрофонах: "
                         + ", ".join(k for k, _ in noise_mod.NOISE_KINDS)
                         + " (по умолчанию none); source — реальная запись "
                           "акустического фона, куски не пересекаются между "
                           "микрофонами")
    ap.add_argument("--snr", type=float, default=20.0,
                    help="целевой SNR шума, дБ (по умолчанию 20)")
    ap.add_argument("--denoise", default="off",
                    choices=[k for k, _ in prepare_mod.DENOISE_MODES],
                    help="режим шумоподавления (по умолчанию off)")
    ap.add_argument("--low-hz", type=float,
                    default=prepare_mod.DEFAULT_LOW_HZ,
                    help="нижняя граница полосы фильтра, Гц")
    ap.add_argument("--high-hz", type=float,
                    default=prepare_mod.DEFAULT_HIGH_HZ,
                    help="верхняя граница полосы фильтра, Гц")
    args = ap.parse_args(argv)

    denoise = prepare_mod.DenoiseSettings(
        mode=args.denoise, low_hz=args.low_hz, high_hz=args.high_hz)

    samples, sr = core.load_wav(args.wav)
    print(f"WAV: {args.wav}")
    print(f"  sr = {sr} Гц, отсчётов = {len(samples)}, "
          f"длительность = {len(samples)/sr:.3f} с")

    mics = int(args.mics)
    pos = core.mic_positions(args.L, mics)
    dists = core.distances(args.sx, args.sy, args.L, mics)
    taus = core.arrival_times(dists, args.c)
    print(f"\nИсточник ({args.sx}, {args.sy}), D = {args.L} м, "
          f"m = {mics}, c = {args.c} м/с")
    print("  микрофоны:", np.array2string(pos, precision=3))
    print("  расстояния, м:", np.array2string(dists, precision=4))
    print("  времена прихода, мс:", np.array2string(taus * 1e3, precision=4))
    print(f"  τ в отсчётах: {np.array2string(taus * sr, precision=2)}")
    print(f"  окно прихода волны: {(taus.max()-taus.min())*sr:.1f} отсчётов")
    print(f"  шум: {args.noise}, SNR {args.snr:g} дБ; "
          f"шумоподавление: {args.denoise}")

    res = analyze_frame(samples, sr, args.sx, args.sy, args.L, args.c, args.n,
                        m=mics, noise_kind=args.noise, snr_db=args.snr,
                        denoise=denoise)
    nz = res.get("noise") or {}
    if nz.get("reason"):
        print(f"  шум: {nz['reason']}")
    elif nz.get("enabled"):
        print(f"  шум: {nz.get('kind_label')}, σ = {nz.get('sigma', 0.0):.5f}, "
              f"измеренный SNR {nz.get('snr_db', float('inf')):.2f} дБ")
        if nz.get("source_file"):
            print(f"  запись: {nz['source_file']} "
                  f"({nz.get('source_seconds', 0.0):.2f} с, "
                  f"{nz.get('source_sr')} Гц), кусок "
                  f"{nz.get('segment_seconds', 0.0):.2f} с, "
                  f"повтор ×{nz.get('repeat_ratio', 0.0):.2f}, "
                  f"непересекающиеся куски: "
                  f"{'да' if nz.get('exclusive') else 'НЕТ'}")
    dn = res.get("denoise") or {}
    if dn.get("reason"):
        print(f"  шумоподавление: {dn['reason']}")
    elif dn.get("applied"):
        print(f"  шумоподавление применено: {dn.get('band')}, "
              f"изменение RMS {dn.get('gain_db', 0.0):+.2f} дБ")
    print(f"\nФрагмент: start = {res['start']}, n = {res['n']}, "
          f"nfft = {res['nfft']} (>= 2n-1 = {2*res['n']-1})")

    # Таблица всех пар: истина / предел / найдено
    print("\n" + "=" * 78)
    print(f"{'пара':<8}{'истина,отс':>11}{'предел':>8}"
          f"{'пик,отс':>9}{'дробн.':>9}{'τ,мкс':>10}{'ошибка,отс':>12}{'ошибка,мкс':>12}")
    print("-" * 78)
    for r in res["pairs"]:
        err = r["lag_fine"] - r["lag_true"]
        print(f"{r['label']:<8}{r['lag_true']:>11.3f}{r['max_lag']:>8}"
              f"{r['lag']:>9}{r['lag_fine']:>9.3f}{r['tau_fine']*1e6:>10.1f}"
              f"{err:>12.3f}{err/sr*1e6:>12.2f}")

    # Проверки
    print("\nПроверки:")

    # антисимметрия — пересчитываем кадры так же, как в analyze_frame
    # (тот же prepare_channels: иначе проверка шла бы по другому сигналу)
    prep = prepare_mod.prepare_channels(samples, sr, taus, denoise=denoise)
    channels = prep.channels
    start = res["start"]
    frame = [np.asarray(ch[start:start + res["n"]], dtype=float) for ch in channels]
    flip = _run_sign_flip(frame, res["pairs"], sr)
    ok_flip = all(f["ok"] for f in flip)
    print(f"  [{'OK ' if ok_flip else 'FAIL'}] антисимметрия τ_ij = −τ_ji")
    for f in flip:
        print(f"        {f['label']:<8} прямое={f['fwd']:>8.3f}  "
              f"обратное={f['rev']:>8.3f}  сумма={f['sum']:>7.3f}"
              f"{'' if f['ok'] else '   <-- ПЛОХО'}")

    tr = check_transitivity(res["pairs"], mics)
    ok_tr = all(t["ok"] for t in tr)
    print(f"  [{'OK ' if ok_tr else 'FAIL'}] транзитивность τ_ik = τ_ij + τ_jk")
    for t in tr:
        print(f"        {t['triple']:<12} τ_ik={t['lhs']:>8.3f}  "
              f"сумма={t['rhs']:>8.3f}  разность={t['diff']:>7.3f}"
              f"{'' if t['ok'] else '   <-- ПЛОХО'}")

    errs = check_errors(res["pairs"], sr)
    worst = max(errs, key=lambda e: abs(e["err_lag"]))
    print(f"  Худшая ошибка против эталона: {worst['label']} "
          f"{worst['err_lag']:+.3f} отс ({worst['err_us']:+.2f} мкс)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
