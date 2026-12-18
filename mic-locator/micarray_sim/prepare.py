"""Единая точка подготовки микрофонных каналов: шум + шумоподавление.

ЗАЧЕМ ЭТОТ МОДУЛЬ. Каналы в проекте строятся в нескольких местах
(однокадровый анализ, многокадровый анализ, отрисовка в GUI). Пока
обработка была одна — генерация шума внутри gcc.build_channels, — дублирования
удавалось избежать. С появлением второго независимого этапа (шумоподавление
пакетом acoustic_preprocess) появилась опасность, что фильтрация будет
подключена только в GUI: тогда на экране звук «почищен», а TDOA и азимут
считаются по необработанным данным. Расхождение отображаемого и
обрабатываемого сигнала — самая неприятная из возможных ошибок интеграции,
потому что внешне всё выглядит работающим.

Поэтому подготовка каналов сведена в одну функцию prepare_channels(), и все
потребители (analyze_frame, analyze_multiframe, app.refresh) вызывают только
её. Порядок этапов фиксирован и продиктован физикой:

    1. задержка сигнала по каналам + аддитивный шум микрофонов
       (micarray_sim.noise) — это модель наблюдения, а не обработка;
    2. шумоподавление (acoustic_preprocess) — обработка уже готовой
       многоканальной синхронной записи.

Обратный порядок был бы неверен: шумоподавление обязано видеть реальные
каналы со своим шумом, иначе оно подавляло бы шум, которого в данных ещё нет.

ПОЧЕМУ ФИЛЬТРАЦИЯ ИДЁТ ПО ВСЕЙ ЗАПИСИ, А НЕ ПО КАДРУ. Все методы
acoustic_preprocess некаузальны (sosfiltfilt, STFT/ISTFT): они используют
отсчёты с обеих сторон от текущего. Применять их к уже нарезанному кадру
нельзя — на границах возникают краевые эффекты, а у каждого канала они свои,
что вносит искусственный межканальный фазовый сдвиг и портит именно ту
величину, которую мы измеряем (TDOA). Поэтому фильтрация выполняется над
полной записью, и только после неё кадры нарезаются.

ШУМОВОЙ ЭТАЛОН. Спектральные методы (вычитание, винер) требуют отдельной
записи тех же микрофонов БЕЗ целевого источника. В модели проекта такой
записи нет: каналы синтезируются из одного файла. Поэтому эталон строится
синтетически — тем же генератором шума, что и шум на каналах, но с отдельным
seed и без сигнала. Это ЧЕСТНАЯ модель «запись фона отдельно»: она
воспроизводит именно тот случай, для которого спектральные методы выведены
(шум известен и стационарен), и НЕ выдаётся за реальную запись фонового
акустического окружения. Побочный эффект, который надо понимать: на
синтетическом эталоне вычитание работает в самых благоприятных условиях,
поэтому выигрыш здесь — оптическая верхняя оценка, а не то, что следует
ожидать на натуре.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core, gcc

# Шумоподавление необязательно: без scipy пакет недоступен, и проект должен
# продолжать работать в режиме «без фильтрации» (как и core.load_wav без scipy).
try:
    from acoustic_preprocess import FilterChainConfig, apply_filter_chain
    from acoustic_preprocess import validate_audio as _validate_audio

    AC_PREPROCESS_AVAILABLE = True
    AC_PREPROCESS_ERROR = ""
except Exception as _exc:  # pragma: no cover - зависит от окружения
    FilterChainConfig = None  # type: ignore[assignment]
    apply_filter_chain = None  # type: ignore[assignment]

    AC_PREPROCESS_AVAILABLE = False
    AC_PREPROCESS_ERROR = str(_exc)


# Режимы шумоподавления. Ключи совпадают с флагами apply_filter_chain, чтобы
# не появлялось второго словаря соответствий, который неизбежно разъедется.
#   "off"    — фильтрация выключена (поведение до интеграции);
#   "band"   — только полосовой фильтр Баттерворта (эталон шума не нужен);
#   "spec"   — вычитание + винер по шумовому эталону;
#   "all"    — все три метода последовательно (как в v0.2.0 архива).
DENOISE_MODES = [
    ("off", "выключено"),
    ("band", "полосовой фильтр"),
    ("sub", "спектральное вычитание"),
    ("wiener", "винеровское взвешивание"),
    ("all", "все три метода (экспериментально)"),
]

DENOISE_LABELS = dict(DENOISE_MODES)

# Полоса фильтрации по умолчанию. Это ДЕМОНСТРАЦИОННАЯ настройка, а не
# доказанная оптимальная полоса для локализации БПЛА: 300…4000 Гц покрывает
# рабочий диапазон тестовых записей и заведомо отсекает низкочастотный
# «ветер», который в этой геометрии полезной информации о задержке не несёт.
DEFAULT_LOW_HZ = 300.0
DEFAULT_HIGH_HZ = 4000.0


@dataclass
class DenoiseSettings:
    """Параметры шумоподавления. mode="off" означает «не трогать сигнал»."""

    mode: str = "off"
    low_hz: float = DEFAULT_LOW_HZ
    high_hz: float = DEFAULT_HIGH_HZ
    order: int = 4
    frame_length: int = 1024
    hop_length: int = 256
    subtraction_strength: float = 1.0
    # Отдельный seed для синтетического эталона шума: он обязан отличаться от
    # seed шума на каналах, иначе вычитание вычитало бы ровно ту же
    # реализацию, что уже присутствует в сигнале, и результат был бы
    # неоправданно хорошим.
    reference_seed: int = 10_000
    reference_seconds: float = 1.0


@dataclass
class PrepareResult:
    """Каналы плюс всё, что нужно показать пользователю и передать дальше."""

    channels: list
    noise_info: dict
    denoise_info: dict
    noise_reference: np.ndarray | None = None
    validation: object | None = None
    warnings: list = field(default_factory=list)

    @property
    def matrix(self) -> np.ndarray:
        """Каналы как матрица (M, N). Пустой список даёт (0, 0)."""
        if not self.channels:
            return np.zeros((0, 0), dtype=float)
        return np.vstack([np.asarray(c, dtype=float) for c in self.channels])


def _band_key(low_hz: float, high_hz: float) -> str:
    return f"{float(low_hz):g}…{float(high_hz):g} Гц"


def _make_noise_reference(m: int, n: int, sr: int, settings: DenoiseSettings,
                          noise_kind: str, noise_sigma: float) -> np.ndarray:
    """Синтетический многоканальный эталон шума — те же M каналов, без сигнала.

    Берётся ТОТ ЖЕ тип шума, что наложен на каналы (иначе вычитался бы шум с
    другим спектром), но с независимым seed. При noise_kind == "none" шума в
    каналах нет, и эталон получается нулевым: спектральные методы тогда не
    меняют сигнал, что и требуется.

    Для noise_kind == "source" (реальная запись) эталон строится тем же
    генератором, но с reference_seed: куски берутся из ДРУГИХ участков записи.
    Это ровно тот случай, для которого спектральные методы выведены, — фон
    известен из отдельной записи. Если файл недоступен, add_noise вернёт
    нулевой эталон и не бросит исключение, поэтому здесь достаточно пустой
    проверки: лучше вычесть ноль, чем уронить расчёт.
    """
    from . import noise as noise_mod

    n = max(int(n), int(settings.frame_length))
    m = int(m)
    if noise_kind == "none":
        return np.zeros((m, n), dtype=float)
    if noise_sigma < 0 or not np.isfinite(noise_sigma):
        raise ValueError("Некорректный масштаб фонового шума")

    # Эталон — НЕ та же реализация, что наложена на каналы.
    # Нормированные шумы make_noise имеют единичный масштаб. Умножаем
    # на фактическую sigma из noise_info исходного генератора,
    # а не на единицу (старый код завышал мощность фонового эталона).
    return (noise_mod.make_noise(
        n, sr, noise_kind, channels=m,
        seed=int(settings.reference_seed),
    ) * noise_sigma).astype(np.float64, copy=False)



def _apply_denoise(channels: list, sr: int, settings: DenoiseSettings,
                   noise_kind: str, noise_info: dict) -> tuple[list, np.ndarray | None, dict]:
    """Применить выбранный режим шумоподавления. Возвращает (каналы, эталон, сводка).

    Любая ошибка фильтрации НЕ должна ронять приложение и не должна молча
    подменять данные необработанными. Поэтому при сбое возвращается исходный
    сигнал и в сводке ставится ok=False с текстом причины: пользователь видит,
    что фильтр не применился, а расчёт продолжается на честных данных.
    """
    matrix = np.vstack([np.asarray(c, dtype=float) for c in channels])
    info = {
        "ok": True,
        "applied": False,
        "mode": settings.mode,
        "mode_label": DENOISE_LABELS.get(
            settings.mode,
            "все три метода (старый ключ spec)" if settings.mode == "spec"
            else settings.mode),
        "band": _band_key(settings.low_hz, settings.high_hz),
        "reason": None,
        "rms_before": float(np.sqrt(np.mean(matrix ** 2))) if matrix.size else 0.0,
        "rms_after": float(np.sqrt(np.mean(matrix ** 2))) if matrix.size else 0.0,
        "reference_used": False,
        "warnings": [],
    }

    if settings.mode == "off":
        info["reason"] = "фильтрация выключена"
        return channels, None, info
    if not AC_PREPROCESS_AVAILABLE:
        info.update(ok=False, reason=f"пакет недоступен: {AC_PREPROCESS_ERROR}")
        return channels, None, info

    m, n = matrix.shape
    if m < 2:
        # Контракт acoustic_preprocess: M >= 2. При одном микрофоне
        # направление не оценивается в принципе, поэтому фильтровать нечего.
        info.update(ok=False,
                    reason="нужно минимум 2 микрофона (M >= 2)")
        return channels, None, info
    if n < settings.frame_length:
        info.update(ok=False,
                    reason=(f"запись короче кадра фильтра "
                            f"({n} < {settings.frame_length} отсчётов)"))
        return channels, None, info

    # 'spec' поддержан как совместимый ключ из старой версии: в ней
    # выполнялись ВСЕ три фильтра, хотя подпись сообщала о двух.
    use_band = settings.mode in ("band", "all", "spec")
    use_sub = settings.mode in ("sub", "all", "spec")
    use_wien = settings.mode in ("wiener", "all", "spec")
    if settings.mode not in {"off", "band", "sub", "wiener", "all", "spec"}:
        info.update(ok=False, reason=f"неизвестный режим: {settings.mode}")
        return channels, None, info

    # Полоса должна быть физически допустимой для данной fs, иначе scipy
    # бросит исключение уже внутри. Проверяем заранее и сообщаем понятно.
    nyq = sr / 2.0
    if use_band and not (0 < settings.low_hz < settings.high_hz < nyq):
        info.update(ok=False,
                    reason=(f"полоса {settings.low_hz:g}…{settings.high_hz:g} Гц "
                            f"недопустима при sr = {sr} Гц (Найквист {nyq:g} Гц)"))
        return channels, None, info

    reference = None
    if use_sub or use_wien:
        # Эталон по длине ограничен: держать вторую полную копию записи в
        # памяти незачем, а для оценки стационарного спектра шума секунды
        # более чем достаточно.
        k = int(min(n, max(settings.frame_length,
                           round(settings.reference_seconds * sr))))
        try:
            reference = _make_noise_reference(
                m, k, sr, settings, noise_kind,
                noise_sigma=float(noise_info.get("sigma", 0.0)))
        except (ValueError, FileNotFoundError, OSError) as exc:
            info.update(ok=False, reason=f"нет корректного эталона шума: {exc}")
            return channels, None, info
        info["reference_used"] = True
        info["reference_rms"] = float(np.sqrt(np.mean(reference ** 2)))
        info["noise_sigma"] = float(noise_info.get("sigma", 0.0))

    config = FilterChainConfig(
        low_hz=float(settings.low_hz), high_hz=float(settings.high_hz),
        order=int(settings.order),
        frame_length=int(settings.frame_length),
        hop_length=int(settings.hop_length),
        subtraction_strength=float(settings.subtraction_strength),
        use_bandpass=bool(use_band), use_subtraction=bool(use_sub),
        use_wiener=bool(use_wien),
    )

    # Структурная валидация должна управлять вычислениями, а не только
    # показывать предупреждение. NaN и некорректные данные не фильтруем.
    # У синтетических float-каналов амплитуда не ограничена шкалой PCM,
    # поэтому без явно известного масштаба клиппирование не предполагаем.
    report = _validate_audio(matrix, sr, clip_level=None)
    if report.warnings:
        info["warnings"] = list(report.warnings)
    if not report.valid:
        info.update(ok=False, reason="ошибка входного сигнала: "
                    + "; ".join(report.errors))
        return channels, reference, info

    try:
        filtered = apply_filter_chain(matrix, reference, sr, config=config)
    except Exception as exc:
        info.update(ok=False, reason=f"фильтр не применён: {exc}")
        return channels, reference, info

    filtered = np.asarray(filtered, dtype=float)
    if filtered.shape != matrix.shape:
        info.update(ok=False,
                    reason=(f"форма результата {filtered.shape} "
                            f"не совпала с входом {matrix.shape}"))
        return channels, reference, info

    info["applied"] = True
    info["use_bandpass"] = bool(use_band)
    info["working_band_hz"] = (
        (float(settings.low_hz), float(settings.high_hz)) if use_band else None)
    info["rms_after"] = float(np.sqrt(np.mean(filtered ** 2))) if filtered.size else 0.0
    if info["rms_before"] > 0:
        info["gain_db"] = float(20.0 * np.log10(
            max(info["rms_after"], 1e-15) / info["rms_before"]))
    else:
        info["gain_db"] = 0.0

    return [filtered[i] for i in range(filtered.shape[0])], reference, info


def prepare_channels(samples: np.ndarray, sr: int, taus: np.ndarray,
                     noise_kind: str = "none", snr_db: float = 20.0,
                     noise_seed: int = 0,
                     denoise: DenoiseSettings | None = None) -> PrepareResult:
    """Построить M каналов и (необязательно) подавить шум — единая точка входа.

    M берётся из длины taus: сколько задержек, столько каналов. Это и есть
    поддержка произвольного числа микрофонов — никаких констант на 4 канала
    ни здесь, ни в вызывающем коде быть не должно.

    samples — моно-сигнал-источник, sr — частота дискретизации, taus — времена
    прихода волны на каждый микрофон (с).
    """
    settings = denoise if denoise is not None else DenoiseSettings(mode="off")

    channels, noise_info = gcc.build_channels(
        samples, sr, taus, noise_kind, snr_db, noise_seed)

    if not channels:
        return PrepareResult(channels=[], noise_info=noise_info,
                             denoise_info={"ok": True, "applied": False,
                                           "mode": settings.mode,
                                           "mode_label":
                                               DENOISE_LABELS.get(settings.mode,
                                                                  settings.mode),
                                           "reason": "нет каналов"},
                             noise_reference=None)

    # Проверяем формат независимо от того, включено ли шумоподавление.
    # Эта проверка не заменяет проверку когерентности, тональности и TDOA.
    validation = None
    if AC_PREPROCESS_AVAILABLE:
        validation = _validate_audio(np.vstack(channels), int(sr), clip_level=None)

    filtered, reference, denoise_info = _apply_denoise(
        channels, int(sr), settings, noise_kind, noise_info)

    if validation is not None and not validation.valid:
        denoise_info["ok"] = False
        denoise_info["reason"] = ("ошибка валидации: "
                                 + "; ".join(validation.errors))
        denoise_info["applied"] = False
        filtered = channels

    return PrepareResult(channels=filtered, noise_info=noise_info,
                         denoise_info=denoise_info,
                         noise_reference=reference,
                         validation=validation,
                         warnings=list(denoise_info.get("warnings") or []))
