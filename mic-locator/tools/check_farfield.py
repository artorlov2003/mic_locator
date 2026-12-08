"""Проверка дальнего режима на ДАЛЁКОМ источнике (целевой сценарий).

Задача — направление на удалённый аппарат, поэтому проверять надо именно
дальнюю зону: там плосковолновая модель (5) адекватна. Здесь источник
отодвигается на десятки апертур, и сравниваются модель (5), модель (4) и
МНК (10).
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from micarray_sim import core, gcc, solve  # noqa: E402

L = 2.0
C = 343.0
N = 4096


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    samples, sr = core.load_wav("test_white_noise.wav")

    # Направление 143.13° сохраняем, но отодвигаем источник на R.
    th = np.deg2rad(143.13)
    print(f"{'R, м':>8}{'R/аперт':>9}{'M':>4}{'пар':>5}"
          f"{'модель(5)':>11}{'ошибка':>9}{'сектор':>9}  проверка")
    print("-" * 78)

    for R in (10.0, 25.0, 50.0, 200.0):
        sx, sy = R * np.cos(th), R * np.sin(th)
        for m in (4, 6, 8):
            res = gcc.analyze_frame(samples, sr, sx, sy, L, C, N, m=m)
            pos = res["pos"]
            ap = solve.aperture_effective(pos)
            theta_true = float(np.rad2deg(np.arctan2(sy, sx)) % 360.0)

            far = solve.solve(pos, res["pairs"], sr, C,
                              theta_true_deg=theta_true, far_field=True)
            near = solve.solve(pos, res["pairs"], sr, C,
                               theta_true_deg=theta_true, far_field=False)

            est = far["theta_deg"]
            err = abs(((est - theta_true) + 180.0) % 360.0 - 180.0)
            nerr = abs(((near["theta_deg"] - theta_true) + 180.0) % 360.0
                       - 180.0)
            note = "OK" if err < 2.0 else "ПРОВЕРИТЬ"
            print(f"{R:>8.0f}{R / ap:>9.1f}{m:>4}{len(res['pairs']):>5}"
                  f"{est:>11.2f}{err:>9.2f}{far['half_width_deg'] * 2:>8.2f}°  "
                  f"{note}   (модель 4: {nerr:.1f}°)")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
