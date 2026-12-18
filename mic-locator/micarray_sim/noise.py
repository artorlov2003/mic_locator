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

ЗАПИСЬ КАК ИСТОЧНИК ШУМА. Кроме синтетических моделей поддерживается «звук
конкретный» — реальная запись акустического фона (шум улицы), нарезаемая на
куски. Это принципиально другой класс помехи: синтетические модели стационарны
и описываются спектром, а реальная запись нестационарна (проезжающие машины,
шаги, голоса), и именно на ней проверяется, что решатель не опирается на
стационарность фона. Подробности нарезки — в _load_source / _source_noise.
"""

from __future__ import annotations

import os
import threading

import numpy as np

# Полоса по умолчанию для окрашенных моделей — рабочая полоса записи
# вертолёта (как в make_test_wavs.band_noise).
BAND_LO = 500.0
BAND_HI = 4000.0

# Ключ модели «реальная запись» и путь к ней по умолчанию. Путь относительный:
# он разрешается либо в текущем каталоге, либо рядом с пакетом (см. _resolve).
SOURCE_KIND = "source"
SOURCE_PATH = "zvuk-ulicy.wav"

# Список моделей шума для выпадающего списка в UI.
NOISE_KINDS = [
    ("none", "без шума"),
    ("white", "белый"),
    ("pink", "розовый (1/f)"),
    ("band", "полосовой 500…4000 Гц"),
    ("hum", "фон 50 Гц + гармоники"),
    ("wind", "ветер (низкочастотный)"),
    (SOURCE_KIND, "звук конкретный (запись)"),
]

NOISE_LABELS = dict(NOISE_KINDS)

# Длина непрерывного куска из файла-записи, с. Кусок заметно длиннее любого
# анализируемого кадра (кадр по умолчанию 4096 отсчётов ≈ 0.19 с при 22050 Гц),
# поэтому нестационарность внутри куска успевает проявиться, и в то же время
# кусок достаточно короткий, чтобы в записи нашлось место нескольким
# непересекающимся кускам.
SOURCE_SEGMENT_S = 5.0

# Длина стыка, с. Если канал длиннее отведённой ему части записи, кусок
# приходится повторять, а на стыке — сшивать. Прямая склейка даёт разрыв
# (щелчок), и он опасен не сам по себе: щелчок широкополосный и в каждом
# канале свой, то есть вносит некоррелированный импульс именно в тот канал,
# где его нет у соседей, и портит измеряемую задержку. Кроссфейд убирает
# разрыв.
SOURCE_CROSSFADE_S = 0.25


# --------------------------------------------------- кэш файлов-источников
# Файл декодируется один раз на процесс. Кэш нужен не только ради скорости:
# refresh() в GUI собирает каналы ТРИ раза за один показ (отрисовка, analyze_frame,
# analyze_multiframe), и все три обязаны получить бит-в-бит одинаковый шум.
# Повторное чтение с диска дало бы то же самое, но зависело бы от того, что файл
# не изменился между вызовами; кэш убирает и эту зависимость, и лишний ввод-вывод.
_SOURCE_CACHE: dict[str, tuple[np.ndarray, int]] = {}
_SOURCE_CACHE_LOCK = threading.Lock()


def _resolve_source_path(path: str) -> str | None:
    """Найти файл-источник: как указано, затем рядом с пакетом, затем в корне.

    Путь в настройке по умолчанию относительный и не должен зависеть от того,
    из какого каталога запущено приложение (GUI запускается и через run.bat из
    корня, и из IDE). Поэтому пробуем несколько очевидных мест и только потом
    сдаёмся: вызывающий код по контракту обязан получить понятную причину, а не
    исключение из недр чтения wav.
    """
    if not path:
        return None
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None

    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)          # .../mic-locator
    repo_root = os.path.dirname(project_root)     # .../проект (файл лежит и там)

    for base in (os.getcwd(), project_root, here, repo_root):
        candidate = os.path.join(base, path)
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_source(path: str = SOURCE_PATH) -> tuple[np.ndarray, int]:
    """Прочитать файл-источник один раз. Возвращает (моно float, sr).

    Бросает FileNotFoundError/ValueError с понятным текстом: решение о том,
    продолжать ли работу или откатиться на другой шум, принимает вызывающий
    код, а не этот загрузчик.
    """
    resolved = _resolve_source_path(path)
    if resolved is None:
        raise FileNotFoundError(f"файл шума не найден: {path}")

    key = os.path.abspath(resolved)
    with _SOURCE_CACHE_LOCK:
        hit = _SOURCE_CACHE.get(key)
    if hit is not None:
        return hit

    from . import core

    data, sr = core.load_wav(key)
    mono = np.asarray(data, dtype=float).ravel()
    if mono.size == 0:
        raise ValueError(f"файл шума пуст: {key}")
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    # Постоянную составляющую убираем: DC — это не акустический фон, а
    # смещение оцифровки, и оно бесполезно тратит часть мощности σ.
    mono = mono - float(np.mean(mono))

    with _SOURCE_CACHE_LOCK:
        _SOURCE_CACHE[key] = (mono, int(sr))
    return mono, int(sr)


def _resample(mono: np.ndarray, sr_src: int, sr_dst: int) -> np.ndarray:
    """Пересчитать запись на частоту каналов линейной интерполяцией.

    Частота записи (44.1 кГц) и частота синтеза каналов (22.05 кГц в тестовых
    наборах) могут не совпадать. Подать запись «как есть» нельзя: тогда её
    реальная длительность в секундах изменится в sr_dst/sr_src раз. Для шума
    это не вопрос качества звучания, а вопрос корректности — спектр уехал бы по
    частоте, а кусок перестал бы соответствовать заданной длине в секундах.

    Интерполяции достаточно: шум не содержит полезной информации о задержке, и
    мы не претендуем на качество аудиофильского ресемплинга. При совпадении
    частот массив возвращается без копирования.
    """
    if int(sr_src) == int(sr_dst) or mono.size < 2:
        return mono
    n_dst = int(round(mono.size * float(sr_dst) / float(sr_src)))
    if n_dst < 2:
        return mono[:1]
    src_idx = np.arange(mono.size, dtype=float)
    dst_idx = np.linspace(0.0, float(mono.size - 1), n_dst)
    return np.interp(dst_idx, src_idx, mono)


def _read_span(mono: np.ndarray, start: int, length: int) -> np.ndarray:
    """Прочитать length отсчётов с позиции start, зациклив запись при выходе.

    Любая арифметика берётся по модулю длины записи, поэтому функция
    определена для любых start и length, включая length больше записи.
    """
    n = int(mono.size)
    if n <= 0 or length <= 0:
        return np.zeros(0, dtype=float)
    idx = (int(start) + np.arange(int(length))) % n
    return mono[idx]


def _take_segment(mono: np.ndarray, start: int, length: int,
                  fade: int) -> np.ndarray:
    """Кусок длиной length из записи, начиная с start, с сшивкой повторов.

    Если кусок укладывается в запись без заворота — это обычный срез, ничего
    не меняется. Если приходится заворачивать (length больше остатка записи),
    на каждом стыке делается кроссфейд длиной fade. Стык при этом попадает в
    окрестность позиции length − fade, то есть внутрь куска.
    """
    n = int(mono.size)
    length = int(length)
    if length <= 0 or n <= 0:
        return np.zeros(max(0, length), dtype=float)

    if int(start) + length <= n:               # целиком внутри записи
        return np.array(mono[int(start):int(start) + length], dtype=float)

    first = _read_span(mono, start, min(length, n))
    if first.size >= length:
        return first[:length]

    out = np.concatenate([first, _read_span(mono, int(start) + first.size,
                                            length - first.size)])
    if fade > 1 and out.size > fade:
        # Сшиваем начало с «хвостом», который в исходной записи идёт сразу за
        # концом первого прохода: тогда переход непрерывен по фазе waveform.
        boundary = first.size
        lo = max(0, boundary - fade // 2)
        hi = min(out.size, boundary + fade // 2)
        if hi - lo > 1:
            ramp = np.linspace(0.0, 1.0, hi - lo)
            before = out[lo:hi].copy()
            after = _read_span(mono, int(start) + lo, hi - lo)
            out[lo:hi] = before * (1.0 - ramp) + after * ramp
    return out


def _source_noise(n: int, sr: int, channels: int, seed: int,
                  path: str = SOURCE_PATH) -> np.ndarray:
    """Шум из реальной записи: свой непересекающийся участок на каждый микрофон.

    Главное требование — куски не должны пересекаться. Если пустить одну и ту
    же запись во все каналы с разными сдвигами, микрофоны получат СИЛЬНО
    скоррелированные помехи: общий фрагмент улицы, попавший в два канала со
    сдвигом, после GCC-PHAT выглядит как источник с собственной задержкой и
    уводит оценку азимута. Поэтому схема такая:

      1. запись делится на M равных НЕПЕРЕСЕКАЮЩИХСЯ участков (M — число
         микрофонов); каждый канал приписан ровно к одному участку;
      2. внутри своего участка канал берёт случайный кусок длиной
         SOURCE_SEGMENT_S, начиная со случайного места;
      3. если канал длиннее участка, кусок повторяется с кроссфейдом, но
         остаётся внутри участка — то есть по-прежнему не пересекается с
         участками соседей.

    Почему участки, а не «случайные блоки»: длина канала заранее неизвестна и
    может превышать всю запись (на дальней зоне канал дополняется тишиной до
    max_tau, и при R = 20 км это 1.3 млн отсчётов против 57 с записи). Схема с
    равными участками гарантирует непересечение при ЛЮБОЙ длине канала, а не
    только пока канал короче куска.

    Если микрофонов больше, чем осмысленных участков, требование ослабляется
    вынужденно: участки начинают повторяться со сдвигом, и в сводке
    проставляется exclusive=False. Молча делать вид, что непересечение
    выполнено, нельзя — от этого зависит интерпретация результата.

    Дисперсия нормируется к единице, как и у синтетических моделей: дальше
    add_noise умножает шум на σ, и абсолютная громкость файла не должна
    влиять на заданный SNR. Нормировка ПОКАНАЛЬНАЯ — разные участки улицы
    имеют разную громкость, и без неё каналы получили бы разный фактический
    SNR при одном заданном.
    """
    mono, sr_src = _load_source(path)
    mono = _resample(mono, sr_src, sr)

    length = int(n)
    m = int(channels)
    if length <= 0 or m <= 0:
        return np.zeros((max(0, m), max(0, length)), dtype=float)

    total = int(mono.size)
    seg_len = int(round(SOURCE_SEGMENT_S * float(sr)))
    seg_len = max(1, min(seg_len, total))
    fade = max(1, int(round(SOURCE_CROSSFADE_S * float(sr))))

    # Участок на канал. Не короче куска: иначе кусок не поместился бы в участок
    # и пришлось бы либо резать его, либо выходить за границы участка.
    span = max(seg_len, total // m)

    rng = np.random.default_rng(int(seed) * 1000 + 7717)
    rows = []
    for ch in range(m):
        base = (ch * span) % total
        # Случайное место внутри своего участка. Верхняя граница — так, чтобы
        # кусок не вышел за участок, когда это возможно.
        room = max(0, min(span, total) - seg_len)
        offset = int(rng.integers(0, room + 1)) if room > 0 else 0
        seg = _take_segment(mono, base + offset, length, fade)

        seg = seg - float(np.mean(seg))
        sd = float(np.std(seg))
        if sd > 0:
            seg = seg / sd
        rows.append(seg[:length])

    return np.asarray(np.vstack(rows), dtype=float)


# ------------------------------------------------------------- генераторы
def _shape_freq(n: int, sr: int, shape: str,
                lo: float = BAND_LO, hi: float = BAND_HI,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Белый шум, окрашенный в частотной области. Дисперсия нормируется к 1."""
    rng = rng if rng is not None else np.random.default_rng(0)
    white = rng.standard_normal(int(n))
    if shape == "white" or n < 4:
        out = white
    elif shape == "hum":
        # Амплитуды гармоник задаём в отсчётах, а не как O(1)-добавки
        # в несмасштабированный ДПФ длины n. Раньше в спектре доминировала
        # широкополосная компонента и режим «50 Гц» фактически был белым.
        t = np.arange(int(n), dtype=float) / float(sr)
        out = 0.08 * white
        for k in range(1, 6):
            f = 50.0 * k
            if f < sr / 2.0:
                phase = rng.uniform(0.0, 2.0 * np.pi)
                out += (1.0 / k) * np.sin(2.0 * np.pi * f * t + phase)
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
        out = np.fft.irfft(X, n=int(n))

    # Нормировка к единичной дисперсии: тогда σ имеет смысл «амплитуды шума»
    # и не зависит от того, какую модель выбрали.
    sd = float(np.std(out))
    if sd > 0:
        out = out / sd
    return np.asarray(out, dtype=float)


def make_noise(n: int, sr: int, kind: str, channels: int = 4,
               seed: int = 0, band: tuple[float, float] | None = None,
               source_path: str = SOURCE_PATH) -> np.ndarray:
    """Независимый шум для каждого канала. Форма (channels, n), дисперсия 1.

    Разный seed на канал — ключевое: шум должен быть несовместным между
    микрофонами. Если подать один и тот же процесс во все каналы, он после
    задержки останется общим и GCC-PHAT его проигнорирует, а SNR будет
    выглядеть плохим при идеальном результате — вводящее в заблуждение.

    Для синтетических моделей независимость даётся разным seed на канал; для
    модели "source" (реальная запись) — разными непересекающимися кусками,
    см. _source_noise. В обоих случаях RNG выводится только из (seed, модель),
    поэтому один и тот же вызов даёт один и тот же результат: на это опирается
    GUI, который собирает каналы три раза за один показ.
    """
    if kind == "none" or channels <= 0 or n <= 0:
        return np.zeros((max(0, channels), max(0, int(n))), dtype=float)

    if kind == SOURCE_KIND:
        return _source_noise(int(n), int(sr), int(channels), int(seed),
                             path=source_path)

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
              ref: np.ndarray | None = None,
              source_path: str = SOURCE_PATH) -> tuple[np.ndarray, dict]:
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
    между запусками. Для модели "source" в сводку добавляются параметры
    нарезки записи (файл, длина куска, выполнено ли непересечение).

    Если файл-запись недоступен, шум НЕ подменяется молча другим: каналы
    возвращаются без шума, enabled=False, а в info["reason"] попадает
    причина. Это осознанный выбор: тихая подмена сделала бы отчёт о SNR
    недостоверным, а падение GUI из-за отсутствующего файла — тем более
    неприятным, чем позже оно обнаружилось бы.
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

    try:
        noise = make_noise(n, sr, kind, channels=m, seed=seed, band=band,
                           source_path=source_path) * sigma
    except (FileNotFoundError, ValueError, OSError) as exc:
        # Не глушим исключение и не подставляем другой шум: расчёт продолжается
        # на честных данных без помехи, а причина видна в сводке.
        info["reason"] = f"шум не добавлен: {exc}"
        return ch, info

    if kind == SOURCE_KIND:
        info.update(_source_info(n, sr, m, path=source_path))

    info.update({
        "enabled": True,
        "sigma": float(sigma),
        "noise_power": float(sigma ** 2),
        # Измеренный SNR — по тому же участку, что и σ, иначе он разойдётся
        # с заданным ровно на ту же величину «тишины».
        "snr_db": snr_db(sig_power, float(sigma ** 2)),
    })
    return ch + noise, info


def _source_info(n: int, sr: int, channels: int,
                 path: str = SOURCE_PATH) -> dict:
    """Параметры фактической нарезки записи — для отчёта, без исключений.

    Считается по тем же правилам, что и _source_noise, но максимально
    осторожно: если файл исчез между генерацией и отчётом, сводка просто не
    дополнится, а не уронит уже выполненный расчёт.
    """
    try:
        mono, sr_src = _load_source(path)
        total = int(mono.size)
        seg_len = int(round(SOURCE_SEGMENT_S * float(sr)))
        seg_len = max(1, min(seg_len, total))
        m = max(1, int(channels))
        span = max(seg_len, total // m)
        return {
            "source_file": os.path.basename(_resolve_source_path(path) or path),
            "source_sr": int(sr_src),
            "source_samples": total,
            "source_seconds": float(total) / float(sr_src) if sr_src else 0.0,
            "segment_seconds": float(seg_len) / float(sr) if sr else 0.0,
            # Сколько раз кусок уложился в отведённый каналу участок записи.
            "span_seconds": float(span) / float(sr) if sr else 0.0,
            "repeat_ratio": float(n) / float(span) if span > 0 else 0.0,
            # Непересечение участков гарантировано, пока участок не короче
            # куска; иначе куски разных каналов неизбежно накладываются.
            "exclusive": bool(span >= seg_len),
        }
    except (FileNotFoundError, ValueError, OSError):
        return {}

