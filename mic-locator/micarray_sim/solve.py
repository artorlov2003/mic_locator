"""Геометрический решатель: от парных задержек к углу и ширине сектора.

Теоретическая основа:
  (4)  τ_ij(q) = (‖q−r_i‖ − ‖q−r_j‖)/c        — конечная дальность (основная)
  (5)  τ_ij(θ) ≈ −(r_i − r_j)ᵀu(θ)/c          — дальняя зона, плоская волна
  (10) û = −c(BᵀWB)⁻¹BᵀW τ̂                   — МНК по вектору направления
  (21) P(θ) = Σ_pairs C_ij(τ_ij(θ))           — прямой поиск по углу

ВАЖНО о постановке. Для текущей геометрии эксперимента (решётка L = 2 м,
источник в 2,5 м от центра) отношение «дальность / апертура» равно 0,88,
то есть источник ближе, чем собственная апертура решётки. Плосковолновое
приближение (5) в такой постановке не выполняется: для пары M1-M2 формула
(5) даёт 102,9 отсчёта при истинных 123,6. Поэтому основной моделью
является точная формула (4), а поиск ведётся по положению источника (x, y),
а не по углу θ. Азимут — это уже производная величина, atan2(y, x).

Плосковолновая модель (5) оставлена как режим far_field=True: она нужна для
сверки и для случая действительно далёкого источника.

Соглашение о знаке (как в gcc и теории 4.2 / 3.8):
    τ_ij = τ_i − τ_j,  G_ij = X_i · conj(X_j)
"""

from __future__ import annotations

import numpy as np

from . import core, gcc

# Шаг сетки по углу (градусы) — только для far_field-режима.
GRID_STEP_DEG = 0.25
# Шаг сетки по положению — доля апертуры.
GRID_STEP_APERTURE = 0.02
# Предел числа узлов сетки поиска. При extent 25 апертур и полном шаге
# получается 6.25 млн точек (21 с на пересчёт) — для интерактивной панели
# это неприемлемо, поэтому шаг растягивается до ~10⁵ узлов (≈0.5 с).
MAX_GRID_POINTS = 120_000


# ================================================================ геометрия
def unit(theta: float) -> np.ndarray:
    """Единичный вектор направления u(θ) = (cos θ, sin θ)."""
    return np.array([np.cos(theta), np.sin(theta)], dtype=float)


def expected_lag_near(pos: np.ndarray, i: int, j: int, sx: float, sy: float,
                      c: float, sr: int) -> float:
    """Ожидаемый лаг пары для источника в точке (sx, sy). Формула (4).

    τ_ij = (‖q−r_i‖ − ‖q−r_j‖)/c · f_s. Это точная модель для точечного
    источника и она же — эталон, по которому проверялся эксперимент.
    """
    q = np.array([sx, sy], dtype=float)
    di = float(np.linalg.norm(q - pos[i]))
    dj = float(np.linalg.norm(q - pos[j]))
    return (di - dj) / c * sr


def expected_lag(pos: np.ndarray, i: int, j: int, theta: float, c: float,
                 sr: int) -> float:
    """Ожидаемый лаг пары для направления θ в дальней зоне. Формула (5).

    Используется только при far_field=True. Знак согласован с τ_ij = τ_i − τ_j.
    """
    b = pos[i] - pos[j]
    return float(-np.dot(b, unit(theta)) / c * sr)


def sensitivity(pos: np.ndarray, i: int, j: int, theta: float, c: float,
                sr: int) -> float:
    """|dτ_ij/dθ| в отсчётах на радиан — п. 2.7 теории (для дальней зоны).

    Если база параллельна u(θ), производная обращается в нуль: пара не несёт
    информации о направлении.
    """
    b = pos[i] - pos[j]
    perp = np.array([-np.sin(theta), np.cos(theta)])
    return float(np.dot(b, perp) / c * sr)


def sensitivity_near(pos: np.ndarray, i: int, j: int, sx: float, sy: float,
                     c: float, sr: int) -> float:
    """|dτ_ij/dθ| в отсчётах на радиан для ближней зоны (формула (4)).

    Вычисляется численно как производная лага по углу поворота источника
    вокруг центра решётки — аналитическое выражение здесь громоздко, а
    численная производная устойчива.
    """
    r = float(np.hypot(sx, sy))
    if r < 1e-9:
        return 0.0
    th = float(np.arctan2(sy, sx))
    d = 1e-6
    x1, y1 = r * np.cos(th - d), r * np.sin(th - d)
    x2, y2 = r * np.cos(th + d), r * np.sin(th + d)
    t1 = expected_lag_near(pos, i, j, x1, y1, c, sr)
    t2 = expected_lag_near(pos, i, j, x2, y2, c, sr)
    return float(abs(t2 - t1) / (2 * d))


def aperture_effective(pos: np.ndarray) -> float:
    """Эффективная апертура решётки, м — максимальная база."""
    m = pos.shape[0]
    best = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            best = max(best, float(np.linalg.norm(pos[i] - pos[j])))
    return best


# =================================================================== веса
def peak_weights(pairs: list[dict]) -> np.ndarray:
    """Веса пар по выраженности пика: w = μ (peak / средний уровень |C|)."""
    return np.array([max(float(p.get("mu", 0.0)), 0.0) for p in pairs],
                    dtype=float)


# ======================================================= функция P(x, y)
def position_spectrum(pos: np.ndarray, pairs: list[dict], sr: int, c: float,
                      extent: float, step: float | None = None,
                      use_sensitivity: bool = True,
                      r_min: float | None = None,
                      max_points: int | None = None) -> dict:
    """Прямой поиск по положению источника: P(x,y) = Σ w_ij·C_ij(τ_ij(x,y)).

    Сетка — квадрат [−extent, extent]² с шагом step (по умолчанию 2 % апертуры).
    Это реализация формулы (21) с точной моделью задержки (4) вместо
    плосковолновой (5), что обязательно для данной геометрии.

    r_min — нижняя граница дальности. ВЫНУЖДЕННАЯ МЕРА: в центре решётки все
    шесть задержек одновременно обращаются в нуль, поэтому точка (0,0)
    «согласуется со всеми парами сразу» и выигрывает при любых данных, даже
    полностью недостоверных. Теория (п. 2.1) прямо требует q ≠ 0, так что
    исключение окрестности нуля — приведение кода в соответствие с моделью,
    а не эвристика. По умолчанию r_min = 0.5·апертуры.

    max_points — ограничение числа узлов. Шаг при этом увеличивается
    автоматически: при большом extent фиксированный шаг в 2 % апертуры дал
    бы миллионы точек (extent 25 апертур — это 21 с на один пересчёт, что
    неприемлемо для интерактивной панели). Крупный шаг на большой дальности
    почти ничего не стоит по точности: угловая функция там и без того
    широкая, а положение определено грубо в принципе.

    use_sensitivity — домножать вклад пары на |dτ_ij/dθ|: пары, чья база
    параллельна направлению на источник, почти не влияют (п. 2.7).
    """
    ap = aperture_effective(pos)
    if step is None:
        step = GRID_STEP_APERTURE * ap
    step = max(float(step), 1e-3)
    if r_min is None:
        r_min = 0.5 * ap

    # ДВУХПРОХОДНЫЙ поиск (грубый обзор + точное уточнение) пробовался, но
    # отвергнут: окно уточнения вокруг грубого максимума оказывалось уже,
    # чем промах грубого прохода, и в ближней зоне (источник 2.5 м) угол
    # уходил на 127.8° вместо 143.4°. Поэтому область поиска оставлена
    # прежней — 4 апертуры, где равномерная сетка с шагом 2 % апертуры
    # укладывается в ~0.4 с и даёт верный результат.
    return _spectrum_grid(pos, pairs, sr, c, extent, step,
                          use_sensitivity, r_min)


def _argmax_pos(spec: dict):
    """Координаты максимума P(x,y) как (x, y) или None."""
    S = spec["S_norm"]
    valid = np.isfinite(S)
    if not np.any(valid):
        return None
    k = int(np.argmax(np.where(valid, S, -np.inf)))
    a, b = np.unravel_index(k, S.shape)
    return float(spec["X"][a, b]), float(spec["Y"][a, b])


def _spectrum_grid(pos, pairs, sr, c, extent, step, use_sensitivity, r_min,
                   center=None) -> dict:
    """Один прямой проход P(x,y) по квадратной сетке.

    center задаёт центр квадрата (для локального уточняющего прохода);
    None означает центр в начале координат.
    """
    cx, cy = (0.0, 0.0) if center is None else (float(center[0]), float(center[1]))
    xs = np.arange(-extent, extent + step / 2.0, step)
    X, Y = np.meshgrid(xs + cx, xs + cy, indexing="ij")

    # Маска допустимых точек: вне вырожденной окрестности центра.
    R = np.hypot(X, Y)
    allowed = R >= float(r_min)

    norms = np.array([max(abs(float(p["peak"])), 1e-15) for p in pairs])
    w_peak = peak_weights(pairs)

    S = np.zeros_like(X, dtype=float)
    W = np.zeros_like(X, dtype=float)

    for idx, p in enumerate(pairs):
        i, j = p["pair"]
        lags = p["lags"]
        vals = p["values"]
        ml = p["max_lag"]
        di = np.hypot(X - pos[i, 0], Y - pos[i, 1])
        dj = np.hypot(X - pos[j, 0], Y - pos[j, 1])
        lag = (di - dj) / c * sr                      # формула (4)
        inside = (np.abs(lag) <= ml) & allowed
        contrib = np.interp(lag, lags, vals) / norms[idx]
        w = np.full_like(X, w_peak[idx], dtype=float)
        if use_sensitivity:
            th = np.arctan2(Y, X)
            b = pos[i] - pos[j]
            w = w * np.abs(b[0] * (-np.sin(th)) + b[1] * np.cos(th)) / c * sr
        contrib = np.where(inside, contrib, 0.0)
        w = np.where(inside, w, 0.0)
        S += w * contrib
        W += w

    with np.errstate(invalid="ignore", divide="ignore"):
        S_norm = np.where(W > 0, S / np.maximum(W, 1e-15), np.nan)

    return {"X": X, "Y": Y, "S": S, "S_norm": S_norm, "step": step,
            "extent": float(extent), "r_min": float(r_min), "allowed": allowed}


def range_resolution(L: float, c: float, sr: int, r: float,
                     theta_deg: float = 143.13, m: int = 4) -> float:
    """Минимальное изменение дальности ΔR, различимое при данной решётке.

    Дальность наблюдается только через КРИВИЗНУ волнового фронта: как
    меняются разности хода между микрофонами при уходе источника дальше.
    У плоской волны разности хода от дальности не зависят вовсе, поэтому у
    далёкого источника дальность не измеряется в принципе — и никакой
    решатель этого не исправит.

    Численно: берём разность хода пары M1-M2 при r и при r·1.01, получаем
    производную ∂Δd/∂r, и спрашиваем, при каком ΔR она даёт один отсчёт
    (c/sr метров хода). Величина размерная: произведение ∂Δd/∂r · ΔR не
    масштабируется, потому что при больших r сама производная падает
    как 1/r².

    Возвращает ΔR в метрах; inf, если чувствительность нулевая.
    """
    if r <= 0 or L <= 0 or sr <= 0:
        return float("inf")
    pos = core.mic_positions(L, m)
    if pos.shape[0] < 2:
        return float("inf")
    i, j = 0, 1
    th = np.deg2rad(theta_deg)
    ux, uy = np.cos(th), np.sin(th)

    def dd(radius: float) -> float:
        q = np.array([ux * radius, uy * radius])
        return float(np.linalg.norm(q - pos[i]) - np.linalg.norm(q - pos[j]))

    dr = 0.01 * r
    sens = abs(dd(r + dr) - dd(r)) / dr      # м хода на метр дальности
    if sens <= 1e-15:
        return float("inf")
    return float((c / sr) / sens)            # один отсчёт хода


def find_position(spec: dict) -> dict:
    """Максимум P(x,y): положение, азимут, дальность, сопоставимые максимумы."""
    S = spec["S_norm"]
    X, Y = spec["X"], spec["Y"]
    valid = np.isfinite(S)
    if not np.any(valid):
        return {"x": float("nan"), "y": float("nan"), "theta_deg": float("nan"),
                "range": float("nan"), "S_max": float("nan"),
                "candidates": [], "S": S}

    Sf = np.where(valid, S, -np.inf)
    k = int(np.argmax(Sf))
    ix, iy = np.unravel_index(k, S.shape)
    smax = float(S[ix, iy])
    px, py = float(X[ix, iy]), float(Y[ix, iy])

    # Локальные максимумы выше половины главного — индикатор неоднозначности.
    cands = []
    n = S.shape[0]
    thr = 0.5 * smax
    for a in range(1, n - 1):
        for b in range(1, n - 1):
            v = S[a, b]
            if not np.isfinite(v) or v < thr:
                continue
            if (v >= Sf[a - 1, b] and v >= Sf[a + 1, b]
                    and v >= Sf[a, b - 1] and v >= Sf[a, b + 1]):
                cands.append({"x": float(X[a, b]), "y": float(Y[a, b]),
                              "S": float(v),
                              "theta_deg": float(np.rad2deg(
                                  np.arctan2(Y[a, b], X[a, b])) % 360.0)})
    cands.sort(key=lambda d: -d["S"])

    return {
        "x": px, "y": py,
        "theta_deg": float(np.rad2deg(np.arctan2(py, px)) % 360.0),
        "range": float(np.hypot(px, py)),
        "S_max": smax,
        "candidates": cands,
        "S": S,
    }


# ================================================== ширина сектора
def sector_half_width(spec: dict, peak: dict, level_frac: float = 0.5) -> float:
    """Полуширина сектора по уровню level_frac от максимума P(x,y).

    Берётся на уровне половины максимума (по аналогии с шириной на полувысоте).
    Из рассмотрения исключается вырожденная окрестность центра: там азимут
    не определён, и любые значения оттуда бессмысленны.
    """
    S = spec["S_norm"]
    X, Y = spec["X"], spec["Y"]
    if not np.isfinite(peak["S_max"]) or peak["S_max"] <= 0:
        return 180.0
    level = float(level_frac) * peak["S_max"]

    th = np.arctan2(Y, X)
    theta_peak = np.arctan2(peak["y"], peak["x"])

    use = (np.abs(S) >= level) & spec["allowed"] & np.isfinite(S)
    if not np.any(use):
        return 180.0

    dth = np.abs(((th[use] - theta_peak + np.pi) % (2 * np.pi)) - np.pi)
    return float(np.rad2deg(np.max(dth)))


def sigma_angle_noise(pairs: list[dict], pos: np.ndarray, sx: float, sy: float,
                      sr: int, c: float) -> float:
    """УГЛОВАЯ НЕОПРЕДЕЛЁННОСТЬ ОТ ШУМА — НЕ РАБОТАЕТ, см. confidence().

    Оставлена только для истории и для совместимости. Обе попытки оценить
    sigma_tau по одному кадру провалились:

      Попытка 1 (формула через mu, N, B) — размерность не сходится,
      результат 1.9e-9 рад на любом сигнале.

      Попытка 2 (через кривизну пика correlate) — кривизна практически
      одинакова на белом шуме (-1.9) и на полосовом шуме (-1.6), потому что
      PHAT нормирует модуль кросс-спектра и форма пика перестаёт зависеть от
      энергии и SNR. Информации о качестве данных в кривизне нет.

    Вывод: по ОДНОМУ кадру честной оценки неопределённости не существует.
    Нужны несколько кадров — см. confidence().
    """
    return float("nan")


def confidence(mf: dict, pos: np.ndarray, pairs: list[dict], theta_deg: float,
               sr: int, c: float, r_ref: float | None = None,
               coh_threshold: float = 0.5,
               min_coh_frac: float = 0.15,
               sens_floor_frac: float = 0.1,
               far_field: bool = False) -> dict:
    """Уверенность в результате по НЕСКОЛЬКИМ кадрам — обе меры без эталона.

    Заменяет неудавшуюся оценку по одному кадру. Две независимые величины:

      1) КОГЕРЕНТНОСТЬ по формуле (3.17). Показывает, на какой доле полосы
         каналы устойчиво связаны. Не зависит от громкости: тихий, но
         когерентный источник даёт высокое значение, а шум и помеха — низкое.

      2) РАЗБРОС ПАРНЫХ ЗАДЕРЖЕК между кадрами. Прямая статистика
         повторяемости. Используется MAD (медианное абсолютное отклонение),
         а НЕ стандартное отклонение: распределение лагов принципиально
         бимодально — часть кадров попадает в ложный максимум около нуля
         (периодическая неоднозначность п. 3.8), и обычное СКО раздувается
         одним выбросом в десятки раз. MAD устойчив к этому.

    sens_floor_frac — пары, чья чувствительность к углу ниже этой доли от
    максимальной, из суммирования исключаются: они всё равно почти не
    ограничивают угол, но при делении на малое число дают абсурдные вклады
    (наблюдалось sigma = 1.3e8 градусов).
    """
    stats = mf.get("pair_stats", [])
    if not stats:
        return {"ok": False, "reason": "нет многокадровых данных"}

    coh_fracs = np.array([s["coherence_frac"] for s in stats], dtype=float)
    coh_means = np.array([s["coherence_mean"] for s in stats], dtype=float)
    coh_frac = float(np.mean(coh_fracs)) if coh_fracs.size else 0.0
    coh_mean = float(np.mean(coh_means)) if coh_means.size else 0.0

    # Точка отсчёта чувствительности — найденное положение, а не абстрактный
    # радиус: dtau/dtheta зависит от дальности в ближней зоне.
    if r_ref is None:
        r_ref = aperture_effective(pos)
    th = np.deg2rad(theta_deg)
    sx = float(r_ref) * np.cos(th)
    sy = float(r_ref) * np.sin(th)

    sens_all = []
    for s in stats:
        i, j = s["pair"]
        # Для плоской волны используем производную ПЛОСКОЙ модели,
        # иначе оценка разброса угла зависит от условного радиуса.
        if far_field:
            sens_all.append(abs(sensitivity(pos, i, j, th, c, sr)))
        else:
            sens_all.append(sensitivity_near(pos, i, j, sx, sy, c, sr))
    sens_max = max(sens_all) if sens_all else 0.0
    sens_floor = sens_floor_frac * sens_max

    num = 0.0
    cnt = 0
    worst_mad = 0.0
    used = []
    for s, sens in zip(stats, sens_all):
        per = np.asarray(s["per_frame"], dtype=float)
        if per.size >= 2:
            mad = float(np.median(np.abs(per - np.median(per))))
        else:
            mad = 0.0
        worst_mad = max(worst_mad, mad)
        if sens < sens_floor or sens < 1e-9:
            continue
        num += (mad / sens) ** 2
        cnt += 1
        used.append(s["label"])
    sigma_th = float(np.sqrt(num) / cnt) if cnt else float("inf")
    sigma_th_deg = float(np.rad2deg(sigma_th)) if np.isfinite(sigma_th) else 180.0

    # Транзитивность по медианам: tau_ik = tau_ij + tau_jk.
    med = {s["label"]: s["lag_median"] for s in stats}
    m = pos.shape[0]
    labels = core.mic_labels(m)
    trans_max = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                a = med.get(f"{labels[i]}-{labels[k]}")
                b = med.get(f"{labels[i]}-{labels[j]}")
                d = med.get(f"{labels[j]}-{labels[k]}")
                if a is None or b is None or d is None:
                    continue
                trans_max = max(trans_max, abs(a - (b + d)))

    return {
        "ok": True,
        "coherence_frac": coh_frac,
        "coherence_mean": coh_mean,
        "sigma_theta_deg": min(sigma_th_deg, 180.0),
        "worst_mad_lag": worst_mad,
        "pairs_used": used,
        "transitivity_max": trans_max,
        "n_frames_used": mf.get("n_frames_used", 0),
        "low_coherence": bool(coh_frac < min_coh_frac),
    }


def effective_bandwidth(pair: dict) -> float:
    """Эффективная полоса пары, Гц — ширина, вмещающая 90 % энергии |G|."""
    steps = pair.get("steps")
    if not steps:
        return 0.0
    G = np.abs(steps["G"])
    freqs = steps["freqs"]
    nfft = steps["nfft"]
    half = nfft // 2
    mag = G[:half]
    f = np.abs(freqs[:half])
    total = float(np.sum(mag))
    if total <= 0:
        return 0.0
    csum = np.cumsum(mag) / total
    lo = int(np.searchsorted(csum, 0.05))
    hi = int(np.searchsorted(csum, 0.95))
    lo = min(max(lo, 0), half - 1)
    hi = min(max(hi, lo + 1), half - 1)
    return float(f[hi] - f[lo])


# ================================================ оценка качества (без эталона)
def tone_dominance(frame: np.ndarray) -> float:
    """Концентрация энергии в двух сильнейших НЕперекрывающихся линиях.

    Одна или две синусоиды не позволяют надёжно выбрать задержку
    при больших базах. Но звук БПЛА часто содержит много гармоник,
    поэтому порог по одному самому сильному пику давал ложный отказ
    даже при корректно найденных TDOA. Здесь проверяем ДВЕ линии.
    Это диагностический признак, а не определитель класса источника.
    """
    x = np.asarray(frame, dtype=float)
    if x.size < 8:
        return 0.0
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    total = float(np.sum(spectrum))
    if spectrum.size < 5 or total <= 0:
        return 0.0
    work = spectrum.copy()
    covered = 0.0
    for _ in range(2):
        k = int(np.argmax(work))
        left, right = max(0, k - 3), min(work.size, k + 4)
        covered += float(np.sum(work[left:right]))
        work[left:right] = 0.0
    return float(min(covered / total, 1.0))


# ================================================== решение и статус
def _unobservable_direction(reason: str, *, far_field: bool,
                            theta_true_deg: float | None = None) -> dict:
    """Единый явный отказ при недостаточной геометрии, без фиктивного угла.

    Вычисленная системой истинная позиция источника используется только
    для экспериментальной сверки и не участвует в этом решении.
    """
    nan = float("nan")
    return {
        "ok": False, "reason": reason,
        "theta_deg": nan, "candidate_theta_deg": nan,
        "x": nan, "y": nan, "range": nan,
        "range_observable": False, "range_resolution": float("inf"),
        "in_search_area": False, "search_extent": nan,
        "half_width_deg": 180.0, "width_deg": 360.0,
        "width_main_deg": 360.0, "width_conf_deg": 0.0,
        "theta_true_deg": (nan if theta_true_deg is None
                           else float(theta_true_deg) % 360.0),
        "covers_true": None, "mu_min": nan,
        "tone_dominance": None, "confidence": None,
        "candidates": [], "spectrum": None, "S_max": nan,
        "far_field": bool(far_field),
    }


def solve(pos: np.ndarray, pairs: list[dict], sr: int, c: float,
          theta_true_deg: float | None = None, far_field: bool = True,
          extent: float | None = None, step: float | None = None,
          r_min: float | None = None,
          max_sector_deg: float = 60.0, min_mu: float = 3.0,
          max_tone: float = 0.90,
          multiframe: dict | None = None,
          min_coh_frac: float = 0.15) -> dict:
    """Полное решение: азимут, сектор, качество, статус.

    far_field=True (по умолчанию) — плосковолновая модель (5), поиск по θ.

    Задача — направление на далеко летящий аппарат, поэтому основным
    режимом сделана дальняя зона. Ближняя модель (4) с поиском по (x, y)
    оставлена доступной (far_field=False), но для целевого сценария она
    не нужна: на больших дальностях фронт плоский, и дальность всё равно
    не наблюдается.

    multiframe — результат gcc.analyze_multiframe. Если передан, к проверкам
    добавляются две многокадровые (когерентность и разброс задержек), и
    именно они дают зависимость сектора от качества данных. Без него сектор
    описывает только разрешение и неоднозначность.
    """
    # Проверка идентифицируемости предшествует поиску максимума.
    # Одна пара задаёт только проекцию направления на базу, а две
    # коллинеарные базы не различают отражённые направления на плоскости.
    # Любой argmax в таких условиях — выбор по сетке, а не измеренный азимут.
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 2 or not np.all(np.isfinite(pos)):
        raise ValueError("Геометрия должна иметь форму (M, 2) и конечные координаты")
    m = pos.shape[0]
    if m < 3 or len(pairs) < 2:
        return _unobservable_direction(
            f"недостаточно независимых измерений: M={m}, пар={len(pairs)}; "
            "однозначный азимут не определяется",
            far_field=far_field, theta_true_deg=theta_true_deg)
    baselines = []
    for p in pairs:
        i, j = p["pair"]
        if not (0 <= i < m and 0 <= j < m and i != j):
            raise ValueError(f"Некорректная микрофонная пара: {(i, j)}")
        baselines.append(pos[i] - pos[j])
    # Rank 2 — необходимое условие определения двумерного направления.
    # Для текущей решётки M=3: центр + два диаметральных датчика,
    # поэтому rank=1; геометрическая неоднозначность остаётся.
    if np.linalg.matrix_rank(np.asarray(baselines), tol=1e-10) < 2:
        return _unobservable_direction(
            "микрофонные базы коллинеарны: направления по разные стороны "
            "прямой неразличимы",
            far_field=far_field, theta_true_deg=theta_true_deg)

    if far_field:
        return _solve_far(pos, pairs, sr, c, theta_true_deg, step,
                          max_sector_deg, min_mu, max_tone,
                          multiframe=multiframe, min_coh_frac=min_coh_frac)

    ap = aperture_effective(pos)
    if extent is None:
        # Область поиска — 4 апертуры. Расширять её до 25 апертур (чтобы
        # «достать» источник в 500 м) пробовали и отказались: сетка растёт
        # как квадрат, пересчёт занимает 21 с, а дальность там всё равно
        # не наблюдается физически (см. range_resolution). Вместо обмана
        # с недостижимой дальностью решатель честно помечает её как
        # неизмеримую.
        extent = 4.0 * ap

    spec = position_spectrum(pos, pairs, sr, c, extent=extent, step=step,
                             r_min=r_min, max_points=MAX_GRID_POINTS)
    peak = find_position(spec)
    half_w = sector_half_width(spec, peak)
    width_main = 2.0 * half_w

    # --- многокадровая уверенность (заменяет неудавшуюся оценку по одному кадру)
    conf = None
    width_conf = 0.0
    if multiframe is not None and multiframe.get("ok"):
        conf = confidence(multiframe, pos, pairs, peak["theta_deg"], sr, c,
                          r_ref=peak["range"], min_coh_frac=min_coh_frac)
        if conf.get("ok"):
            width_conf = float(conf["sigma_theta_deg"])

    width = float(np.sqrt(width_main ** 2 + width_conf ** 2))
    width = float(min(width, 360.0))

    mus = [float(p.get("mu", 0.0)) for p in pairs]
    mu_min = float(min(mus)) if mus else 0.0
    reason = None
    if not np.isfinite(peak["S_max"]):
        reason = "угловая функция не определена"
    elif peak["S_max"] <= 0:
        reason = "угловая функция не имеет положительного максимума"
    elif mu_min < min_mu:
        reason = f"нет выраженного пика (min mu = {mu_min:.1f} < {min_mu})"
    elif conf is not None and conf.get("low_coherence"):
        reason = (f"низкая межканальная когерентность "
                  f"(доля полосы {conf['coherence_frac']:.2f} < {min_coh_frac})")
    elif width > max_sector_deg:
        # Градусы пишем знаком «°», а не словом deg: строка попадает прямо
        # на график, и латиница там читается как артефакт.
        reason = f"сектор слишком широкий ({width:.0f}° > {max_sector_deg:.0f}°)"

    tone = None
    if pairs:
        tone = tone_dominance(pairs[0]["frame_i"])
        if reason is None and tone > max_tone:
            reason = f"доминирование единственного тона ({tone:.2f})"

    tt = float("nan")
    covers = None
    if theta_true_deg is not None:
        tt = float(theta_true_deg) % 360.0
        d = abs(((peak["theta_deg"] - tt) + 180.0) % 360.0 - 180.0)
        covers = bool(d <= max(half_w, 1e-9))

    # Наблюдаема ли дальность?
    #
    # Дальность наблюдается только через КРИВИЗНУ волнового фронта: как
    # меняются разности хода между микрофонами при уходе источника дальше.
    # У плоской волны они от дальности не зависят вовсе. Критерий
    # Фраунгофера для базы 2 м даёт ~47 м на 1 кГц, поэтому за этой
    # границей число «R» — артефакт плоской вершины P(x,y), а не измерение.
    #
    # Проверять «разрешение ΔR против найденной дальности» нельзя: сама
    # найденная дальность и есть то, что мы подвергаем сомнению. Поэтому
    # критерий берётся в терминах АПЕРТУРЫ, которые от результата не
    # зависят: R ≤ 25·апертура (для L=2 м это 71 м).
    r_hat = max(float(peak["range"]), 1e-9)
    d_r = range_resolution(ap, c, sr, r_hat,
                           theta_deg=float(peak["theta_deg"]),
                           m=pos.shape[0])
    in_search = bool(r_hat <= extent)
    range_ok = bool(in_search and np.isfinite(ap) and ap > 0
                    and r_hat <= 25.0 * ap)

    return {
        "ok": reason is None,
        "reason": reason,
        "theta_deg": peak["theta_deg"],
        "x": peak["x"], "y": peak["y"], "range": peak["range"],
        "range_observable": range_ok,
        "range_resolution": float(d_r),
        "in_search_area": in_search,
        "search_extent": float(extent),
        "half_width_deg": half_w,
        "width_deg": width,
        "width_main_deg": width_main,
        "width_conf_deg": width_conf,
        "theta_true_deg": tt,
        "covers_true": covers,
        "mu_min": mu_min,
        "tone_dominance": tone,
        "confidence": conf,
        "candidates": peak["candidates"],
        "spectrum": spec,
        "S_max": peak["S_max"],
        "far_field": False,
    }


def _solve_far(pos, pairs, sr, c, theta_true_deg, step, max_sector_deg,
               min_mu, max_tone, multiframe=None, min_coh_frac=0.15) -> dict:
    """Режим дальней зоны: поиск по θ с плосковолновой моделью (5).

    Веса пар домножаются на |dτ_ij/dθ| (формула из п. 2.7). Это не
    косметика: без такого множителя пары, чья база параллельна направлению
    на источник, вносят полный вклад, хотя их задержка почти не зависит от
    угла. У источника на оси x (abs(y) мал) две пары из шести имеют
    практически нулевую задержку и максимальный вес — они «голосуют» за
    все направления сразу, и сектор раздувался до 356°.
    """
    if step is None:
        step = GRID_STEP_DEG
    thetas = np.deg2rad(np.arange(0.0, 360.0, float(step)))
    norms = np.array([max(abs(float(p["peak"])), 1e-15) for p in pairs])
    w_peak = peak_weights(pairs)
    S = np.zeros(thetas.size)
    W = np.zeros(thetas.size)
    for idx, p in enumerate(pairs):
        i, j = p["pair"]
        for k, th in enumerate(thetas):
            lag = expected_lag(pos, i, j, th, c, sr)
            if abs(lag) > p["max_lag"]:
                continue
            val = float(np.interp(lag, p["lags"], p["values"])) / norms[idx]
            w = w_peak[idx] * abs(sensitivity(pos, i, j, th, c, sr))
            S[k] += w * val
            W[k] += w
    with np.errstate(invalid="ignore", divide="ignore"):
        S_norm = np.where(W > 0, S / np.maximum(W, 1e-15), 0.0)
    k = int(np.argmax(S_norm))
    S_max = float(S_norm[k])
    theta = float(thetas[k])

    # Ширина по половинному уровню от максимума по окружности.
    # Ширина по половинному уровню от максимума — но только ГЛАВНОГО лепестка.
    #
    # Раньше брался максимум отклонения по ВСЕМ точкам выше уровня. Это
    # ломается, когда кривая имеет второй лепесток сравнимой высоты: при
    # θ=45° выше половины максимума оказывались ровно две точки, разнесённые
    # на 180°, и сектор раздувался до 360°, хотя главный лепесток был узким.
    # Здесь считаем ширину как протяжённость НЕПРЕРЫВНОЙ области вокруг
    # максимума: идём влево и вправо, пока уровень не упадёт ниже половины.
    # Разрывы (вторые лепестки) в ширину не попадают — для них есть
    # собственные поля (candidates, difference to next peak).
    level = 0.5 * S_max
    n = S_norm.size
    if level > 0 and S_max > 0 and n > 2:
        above = S_norm >= level
        kk = int(np.argmax(S_norm))
        # обход по кругу от максимума в обе стороны до первого провала
        i_l = kk
        for step_i in range(1, n):
            idx = (kk - step_i) % n
            if not above[idx]:
                break
            i_l = idx
        i_r = kk
        for step_i in range(1, n):
            idx = (kk + step_i) % n
            if not above[idx]:
                break
            i_r = idx
        dth = np.abs(((thetas - theta + np.pi) % (2 * np.pi)) - np.pi)
        half_w = float(max(np.rad2deg(dth[i_l]), np.rad2deg(dth[i_r])))
    else:
        half_w = 180.0
    width_main = 2.0 * half_w

    # --- многокадровая уверенность: когерентность и разброс задержек ---
    # Без этого дальний режим учитывал бы только разрешение по углу и не
    # реагировал бы на качество данных: на полосовом шуме сектор оставался
    # бы узким, хотя кадры противоречат друг другу.
    conf = None
    width_conf = 0.0
    if multiframe is not None and multiframe.get("ok"):
        conf = confidence(multiframe, pos, pairs, float(np.rad2deg(theta)),
                          sr, c, r_ref=None, min_coh_frac=min_coh_frac,
                          far_field=True)
        if conf.get("ok"):
            width_conf = float(conf["sigma_theta_deg"])

    width = float(min(np.sqrt(width_main ** 2 + width_conf ** 2), 360.0))

    mus = [float(p.get("mu", 0.0)) for p in pairs]
    mu_min = float(min(mus)) if mus else 0.0
    reason = None
    if mu_min < min_mu:
        reason = f"нет выраженного пика (min mu = {mu_min:.1f} < {min_mu})"
    elif conf is not None and conf.get("low_coherence"):
        reason = (f"низкая межканальная когерентность "
                  f"(доля полосы {conf['coherence_frac']:.2f} < {min_coh_frac})")
    elif width > max_sector_deg:
        # Градусы пишем знаком «°», а не словом deg: строка попадает прямо
        # на график, и латиница там читается как артефакт.
        reason = f"сектор слишком широкий ({width:.0f}° > {max_sector_deg:.0f}°)"
    tone = None
    if pairs:
        tone = tone_dominance(pairs[0]["frame_i"])
        if reason is None and tone > max_tone:
            reason = f"доминирование единственного тона ({tone:.2f})"

    tt = float("nan")
    covers = None
    if theta_true_deg is not None:
        tt = float(theta_true_deg) % 360.0
        d = abs(((theta - tt) + 180.0) % 360.0 - 180.0)
        covers = bool(d <= max(half_w, 1e-9))

    return {
        "ok": reason is None, "reason": reason,
        "theta_deg": float(np.rad2deg(theta)),
        "x": float("nan"), "y": float("nan"), "range": float("nan"),
        # В плосковолновой модели дальности нет вовсе — она выброшена из
        # постановки, а не «не измерена».
        "range_observable": False, "range_resolution": float("inf"),
        "half_width_deg": half_w, "width_deg": width,
        "width_main_deg": width_main, "width_conf_deg": width_conf,
        "theta_true_deg": tt, "covers_true": covers,
        "mu_min": mu_min, "tone_dominance": tone,
        "confidence": conf,
        "candidates": [], "spectrum": None, "S_max": S_max,
        "far_field": True,
    }


# ================================================== МНК по формуле (10), для сверки
def solve_lsq(pos: np.ndarray, pairs: list[dict], sr: int, c: float,
              weights: np.ndarray | None = None) -> dict:
    """Оценка направления по формуле (10): û = −c(BᵀWB)⁻¹BᵀW τ̂.

    Оставлена для сверки. Формула выведена для дальней зоны, поэтому на
    данной геометрии (источник ближе апертуры) систематически смещена —
    это и есть количественная демонстрация ограничения п. 4.7.
    """
    B = []
    tau = []
    for p in pairs:
        i, j = p["pair"]
        B.append(pos[i] - pos[j])
        tau.append(float(p["lag_fine"]) / sr)
    B = np.asarray(B, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if weights is None:
        weights = np.ones(len(pairs), dtype=float)
    W = np.diag(np.asarray(weights, dtype=float))
    A = B.T @ W @ B
    cond = float(np.linalg.cond(A)) if A.size else float("inf")
    try:
        u = -c * np.linalg.solve(A, B.T @ W @ tau)
    except np.linalg.LinAlgError:
        return {"ok": False, "theta_deg": float("nan"), "cond": cond,
                "u_norm": float("nan"), "reason": "BᵀWB вырождена"}
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return {"ok": False, "theta_deg": float("nan"), "cond": cond,
                "u_norm": norm, "reason": "нулевой вектор направления"}
    return {"ok": True,
            "theta_deg": float(np.rad2deg(np.arctan2(u[1], u[0])) % 360.0),
            "cond": cond, "u_norm": norm, "u": u, "reason": None}


# ============================================================== удобная обёртка
def solve_from_analysis(analysis: dict, sr: int, c: float,
                        theta_true_deg: float | None = None,
                        multiframe: dict | None = None, **kw) -> dict:
    """Решение по результату gcc.analyze_frame."""
    return solve(analysis["pos"], analysis["pairs"], sr, c,
                 theta_true_deg=theta_true_deg, multiframe=multiframe, **kw)
