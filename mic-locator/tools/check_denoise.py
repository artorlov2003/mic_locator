"""Проверка интеграции шумодава: N микрофонов работают вместе с фильтром.

Проверяется ровно то, что заявлено в задаче:
  1. Режимы шумоподавления запускаются для разного числа микрофонов
     (3, 4, 5, 6, 8) — «M микрофонов» и «шумодав» независимы.
  2. Режим по умолчанию (off) не меняет сигнал: каналы бит-в-бит совпадают
     с тем, что даёт gcc.build_channels. Поведение до интеграции сохранено.
  3. Краевые случаи (тишина, M=1, короткая запись, полоса выше Найквиста)
     не роняют приложение и дают внятную причину отказа.

ОГОВОРКА ПРО ТОЧНОСТЬ. Этот скрипт НЕ проверяет, что шумодав улучшает
азимут: при включённых режимах пик PHAT может уехать к нулевому лагу, и
оценка задержки на тональных сигналах становится хуже. Шумодав оставлен
как экспериментальный инструмент (по умолчанию выключен). Проверять за
ним «улучшение TDOA» было бы неправдой.

Запуск:  .venv\\Scripts\\python.exe tools\\check_denoise.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micarray_sim import core, gcc, prepare  # noqa: E402

# Консоль Windows часто cp1251 и не умеет кириллицу и «×» — переводим в UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SR = 22050
C = core.SPEED_OF_SOUND


def _make_source(dur: float = 0.4, seed: int = 3) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    rng = np.random.default_rng(seed)
    x = np.zeros_like(t)
    for f in (400.0, 900.0, 1700.0, 3100.0):
        x += np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    x += 0.3 * rng.standard_normal(t.size)
    env = np.minimum(1.0, t * 30.0) * np.minimum(1.0, (dur - t) * 30.0)
    return x * env


def main() -> None:
    samples = _make_source()
    failures = []

    print("=" * 74)
    print("1. Режимы шумоподавления × число микрофонов")
    print("=" * 74)
    print(f"{'M':>3} {'пар':>4} {'режим':<7}{'применён':>10}  полоса")
    for m in (3, 4, 5, 6, 8):
        taus = core.arrival_times(core.distances(-2.0, 1.5, 2.0, m), C)
        for mode in ("off", "band", "spec", "all"):
            dn = prepare.DenoiseSettings(mode=mode)
            try:
                res = gcc.analyze_frame(samples, SR, -2.0, 1.5, 2.0, C, 4096,
                                        noise_kind="none", snr_db=20.0,
                                        denoise=dn, m=m)
            except Exception as exc:
                failures.append(f"M={m} mode={mode}: исключение {exc}")
                print(f"{m:>3} {'':>4} {mode:<7}{'ИСКЛЮЧЕНИЕ':>10}  {exc}")
                continue
            info = res.get("denoise") or {}
            n_pairs = len(res["pairs"])
            applied = "да" if info.get("applied") else "нет"
            band = info.get("band") or info.get("reason") or ""
            print(f"{m:>3} {n_pairs:>4} {mode:<7}{applied:>10}  {band}")
            if mode != "off" and not info.get("applied"):
                failures.append(
                    f"M={m} mode={mode}: фильтр не применён ({info.get('reason')})")

    print()
    print("=" * 74)
    print("2. Режим off не меняет сигнал относительно gcc.build_channels")
    print("=" * 74)
    for m in (2, 4, 8):
        taus = core.arrival_times(core.distances(-2.0, 1.5, 2.0, m), C)
        legacy, _ = gcc.build_channels(samples, SR, taus, "white", 20.0, 7)
        prep = prepare.prepare_channels(
            samples, SR, taus, "white", 20.0, 7,
            denoise=prepare.DenoiseSettings(mode="off"))
        same = (len(legacy) == len(prep.channels)
                and all(np.array_equal(a, b)
                        for a, b in zip(legacy, prep.channels)))
        print(f"  M={m}: каналы совпадают бит-в-бит: {same}")
        if not same:
            failures.append(f"M={m}: режим off изменил сигнал")

    print()
    print("=" * 74)
    print("3. Краевые случаи не должны ронять приложение")
    print("=" * 74)
    cases = [
        ("тишина", np.zeros(8192), 4, prepare.DenoiseSettings(mode="all")),
        ("M=1 (нет пар)", _make_source(), 1,
         prepare.DenoiseSettings(mode="all")),
        ("короткая запись", _make_source()[:300], 4,
         prepare.DenoiseSettings(mode="all")),
        ("полоса выше Найквиста", _make_source(), 4,
         prepare.DenoiseSettings(mode="band", low_hz=100.0, high_hz=99000.0)),
        ("шум + спектральный режим", _make_source(), 4,
         prepare.DenoiseSettings(mode="spec")),
    ]
    for label, sig, mm, dn in cases:
        taus = core.arrival_times(core.distances(-2.0, 1.5, 2.0, mm), C)
        try:
            ps = prepare.prepare_channels(sig, SR, taus, "white", 20.0, 0,
                                          denoise=dn)
            info = ps.denoise_info
            print(f"  {label:<26} ok={info.get('ok')} "
                  f"applied={info.get('applied')} :: {info.get('reason')}")
            if not info.get("ok") and info.get("reason") is None:
                failures.append(f"{label}: отказ без причины")
        except Exception as exc:
            failures.append(f"{label}: НЕОБРАБОТАННОЕ исключение {exc}")
            print(f"  {label:<26} ИСКЛЮЧЕНИЕ: {exc}")

    print()
    print("=" * 74)
    if failures:
        print(f"ПРОВАЛЕНО ({len(failures)}):")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()
