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
 10. analyze_frame()      — все 6 пар одним циклом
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

EPS = 1e-12  # регуляризатор знаменателя PHAT (п. 5 плана)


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
    Дополнительно округляем вверх до чётного, чтобы число частотных
    отсчётов было целым и переиндексация лагов была однозначной.
    """
    need = 2 * int(n) - 1
    return need + (need % 2)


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
def parabolic_refine(lags: np.ndarray, values: np.ndarray, k: int) -> float:
    """Дробный лаг по трём точкам вокруг максимума (парабола через y−1, y0, y+1).

    Возвращает уточнённый лаг. Если максимум на самом краю массива или
    знаменатель вырожден, возвращает целочисленный лаг без уточнения.
    """
    values = np.real(values)
    i = int(np.flatnonzero(lags == k)[0])
    if i <= 0 or i >= values.size - 1:
        return float(k)
    y0, y1, y2 = values[i - 1], values[i], values[i + 1]
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-15:
        return float(k)
    delta = 0.5 * (y0 - y2) / denom
    # параболическое уточнение не должно уводить дальше половины отсчёта
    delta = float(np.clip(delta, -0.5, 0.5))
    return float(k) + delta


# ---------------------------------------------------- одиночная пара
def estimate_pair(xi: np.ndarray, xj: np.ndarray, sr: int, max_lag: int,
                  nfft: int | None = None, eps: float = EPS,
                  keep_steps: bool = False) -> dict:
    """Оценка задержки одной пары. Один вызов — все 6 пар идут циклом.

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
    corr = ifft(W)
    lags, values = reindex_lags(corr)
    lag, peak = find_peak(lags, values, max_lag)
    lag_fine = parabolic_refine(lags, values, lag)

    out = {
        "lag": lag,                          # целочисленный лаг, отсчёты
        "lag_fine": lag_fine,                # уточнённый лаг, отсчёты (дробный)
        "tau": lag / sr,                     # целочисленная оценка, с
        "tau_fine": lag_fine / sr,           # уточнённая оценка, с
        "peak": peak,                        # значение корреляции в максимуме
        "lags": lags,
        "values": np.real(values),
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
        }
    return out


# ============================================================ ЭТАП A: анализ
def analyze_frame(samples: np.ndarray, sr: int, sx: float, sy: float,
                  L: float, c: float, n: int, eps: float = EPS,
                  start_offset: int = 0) -> dict:
    """Полный анализ одного фрагмента: эталон, 6 пар, проверки.

    samples — моно-сигнал-источник (то, что подаётся в shift_signal).
    n       — длина фрагмента в отсчётах; все 4 канала режутся по одним
              и тем же границам.
    start_offset — дополнительный сдвиг точки отсчёта, в отсчётах.
              По умолчанию 0: окно начинается с прихода волны на самый
              ближний микрофон (start = floor(min τ · sr)). Положительное
              значение сдвигает окно позже, отрицательное — раньше.
    """
    pos = core.mic_positions(L)
    dists = core.distances(sx, sy, L)
    taus = core.arrival_times(dists, c)

    # Честное общее время: сигнал добивается тишиной справа на max(τ), как в
    # app.refresh(), поэтому каналы выровнены по моменту излучения.
    max_tau = float(taus.max())
    channels = [core.shift_signal(samples, float(t), sr, max_tau) for t in taus]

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

    # 10. Все 6 пар одним циклом
    results = []
    for (i, j), tau_true, lag_true, ml in zip(
            core.pairs(len(taus)), true_pairs, true_lags, max_lags):
        est = estimate_pair(frame[i], frame[j], sr, int(ml), nfft=nfft, eps=eps,
                            keep_steps=True)
        est.update({
            "pair": (i, j),
            "label": f"{core.mic_labels()[i]}-{core.mic_labels()[j]}",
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
        "max_tau": max_tau, "pairs": results,
        "frame": frame,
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
    out = []
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                lhs = lag_of[(i, k)]
                rhs = lag_of[(i, j)] + lag_of[(j, k)]
                out.append({
                    "triple": f"{core.mic_labels()[i]}-{core.mic_labels()[j]}"
                              f"-{core.mic_labels()[k]}",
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
    ap.add_argument("L", nargs="?", type=float, default=2.0)
    ap.add_argument("c", nargs="?", type=float, default=core.SPEED_OF_SOUND)
    args = ap.parse_args(argv)

    samples, sr = core.load_wav(args.wav)
    print(f"WAV: {args.wav}")
    print(f"  sr = {sr} Гц, отсчётов = {len(samples)}, "
          f"длительность = {len(samples)/sr:.3f} с")

    pos = core.mic_positions(args.L)
    dists = core.distances(args.sx, args.sy, args.L)
    taus = core.arrival_times(dists, args.c)
    print(f"\nИсточник ({args.sx}, {args.sy}), L = {args.L} м, c = {args.c} м/с")
    print("  микрофоны:", np.array2string(pos, precision=3))
    print("  расстояния, м:", np.array2string(dists, precision=4))
    print("  времена прихода, мс:", np.array2string(taus * 1e3, precision=4))
    print(f"  τ в отсчётах: {np.array2string(taus * sr, precision=2)}")
    print(f"  окно прихода волны: {(taus.max()-taus.min())*sr:.1f} отсчётов")

    res = analyze_frame(samples, sr, args.sx, args.sy, args.L, args.c, args.n)
    print(f"\nФрагмент: start = {res['start']}, n = {res['n']}, "
          f"nfft = {res['nfft']} (>= 2n-1 = {2*res['n']-1})")

    # Таблица 6 пар: истина / предел / найдено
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
    max_tau = float(taus.max())
    channels = [core.shift_signal(samples, float(t), sr, max_tau) for t in taus]
    start = res["start"]
    frame = [np.asarray(ch[start:start + res["n"]], dtype=float) for ch in channels]
    flip = _run_sign_flip(frame, res["pairs"], sr)
    ok_flip = all(f["ok"] for f in flip)
    print(f"  [{'OK ' if ok_flip else 'FAIL'}] антисимметрия τ_ij = −τ_ji")
    for f in flip:
        print(f"        {f['label']:<8} прямое={f['fwd']:>8.3f}  "
              f"обратное={f['rev']:>8.3f}  сумма={f['sum']:>7.3f}"
              f"{'' if f['ok'] else '   <-- ПЛОХО'}")

    tr = check_transitivity(res["pairs"])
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
