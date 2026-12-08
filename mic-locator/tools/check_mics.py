"""Проверка параметризации по числу микрофонов (headless, без GUI).

Гоняет полный тракт core → gcc → solve на синтетическом сигнале для
нескольких M и печатает ошибку оценки угла против эталона.

Запуск:  .venv\\Scripts\\python.exe tools\\check_mics.py [wav]
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micarray_sim import core, gcc, solve  # noqa: E402

SR = 22050
N = 4096
L = 2.0
C = core.SPEED_OF_SOUND
# Источник ДАЛЕКО от решётки: целевой сценарий — направление на удалённый
# аппарат. При близком источнике плосковолновая модель (5), на которой
# работает решатель по умолчанию, закономерно неприменима, и проверка
# мерила бы не то.
THETA_TRUE_DEG = 143.13
R_SRC = 50.0
SX = R_SRC * np.cos(np.deg2rad(THETA_TRUE_DEG))
SY = R_SRC * np.sin(np.deg2rad(THETA_TRUE_DEG))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    wav = sys.argv[1] if len(sys.argv) > 1 else None
    if wav and os.path.isfile(wav):
        samples, sr = core.load_wav(wav)
        sr = int(sr)
        tag = os.path.basename(wav)
    else:
        sr = SR
        samples = core.synth_sine(0.5, sr, 300.0, 4000.0)
        tag = "синтетика (чирп 300…4000 Гц)"

    theta_true = float(np.rad2deg(np.arctan2(SY, SX)) % 360.0)
    print(f"Источник R = {R_SRC:.0f} м под углом {theta_true:.2f}°")
    print(f"Сигнал: {tag}, sr = {sr} Гц, D = {L} м, n = {N}\n")

    hdr = (f"{'M':>3}{'пар':>6}{'аперт.':>9}{'кадров':>8}"
           f"{'азимут':>10}{'ошибка':>9}{'сектор':>9}  статус")
    print(hdr)
    print("-" * len(hdr))

    bad = []
    for m in range(1, 9):
        try:
            res = gcc.analyze_frame(samples, sr, SX, SY, L, C, N, m=m)
            mf = gcc.analyze_multiframe(samples, sr, SX, SY, L, C, N,
                                        n_frames=5, m=m)
            sol = solve.solve_from_analysis(
                res, sr, C, theta_true_deg=theta_true, multiframe=mf,
                far_field=True)
        except Exception as e:
            print(f"{m:>3}{'—':>6}{'—':>9}{'—':>8}{'—':>10}{'—':>9}{'—':>9}  "
                  f"ОШИБКА: {type(e).__name__}: {e}")
            bad.append((m, f"{type(e).__name__}: {e}"))
            continue

        ap = solve.aperture_effective(res["pos"])
        n_pairs = len(res["pairs"])
        est = sol["theta_deg"]
        err = abs(((est - theta_true) + 180.0) % 360.0 - 180.0)
        ok = "OK" if sol["ok"] else f"откл: {sol['reason']}"
        if m == 1:
            ok = "M=1: угол не определён (ожидаемо)"
        print(f"{m:>3}{n_pairs:>6}{ap:>9.3f}{mf.get('n_frames_used', 0):>8}"
              f"{est:>10.2f}{err:>9.2f}{sol['width_deg']:>9.2f}  {ok}")

        # Транзитивность и антисимметрия должны держаться при любом M.
        if n_pairs:
            tr = gcc.check_transitivity(res["pairs"], m)
            worst_tr = max((abs(t["diff"]) for t in tr), default=0.0)
            worst_err = max(abs(r["lag_fine"] - r["lag_true"])
                            for r in res["pairs"])
            print(f"     проверки: транзитивность ≤ {worst_tr:.3f} отс, "
                  f"худшая ошибка лага {worst_err:.3f} отс")

    print()
    if bad:
        print(f"ПРОВАЛЕНО для M = {[m for m, _ in bad]}")
        for m, msg in bad:
            print(f"  M={m}: {msg}")
        return 1
    print("Все M от 1 до 8 прошли без исключений.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
