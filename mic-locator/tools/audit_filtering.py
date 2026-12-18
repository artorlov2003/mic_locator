"""Воспроизводимый аудит фильтрации на синтетической акустической сцене.

Команда: python tools/audit_filtering.py
Метрики: средняя абсолютная ошибка TDOA по всем парам и ошибка азимута.
Результаты записываются в tools/audit_filtering_results.csv.
Это не оценка качества на реальных БПЛА и не доказательство превосходства фильтра.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from micarray_sim import core, gcc, prepare, solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODES = ("off", "band", "sub", "wiener", "all")
NOISES = ("white", "pink", "wind", "hum")
SNRS = (0, 10)
SEEDS = (3, 5, 7)


def angular_error(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def main() -> None:
    source, sr = core.load_wav(str(ROOT / "test_drone_like.wav"))
    sx, sy, L, c = -20.0, 15.0, 2.0, 343.0
    true_theta = np.degrees(np.arctan2(sy, sx)) % 360
    rows = []
    for kind in NOISES:
        for snr in SNRS:
            for seed in SEEDS:
                for mode in MODES:
                    analysis = gcc.analyze_frame(
                        source, sr, sx, sy, L, c, n=4096,
                        noise_kind=kind, snr_db=snr, noise_seed=seed,
                        denoise=prepare.DenoiseSettings(mode=mode), m=4,
                    )
                    denoise = analysis.get("denoise") or {}
                    errors = [abs(float(p["lag_fine"]) - float(p["lag_true"]))
                              for p in analysis["pairs"]]
                    result = solve.solve_from_analysis(analysis, sr, c,
                        far_field=True, theta_true_deg=true_theta)
                    rows.append({
                        "noise": kind, "snr_db": snr, "seed": seed,
                        "mode": mode, "denoise_applied": bool(denoise.get("applied")),
                        "denoise_ok": bool(denoise.get("ok")),
                        "tdoa_mae_samples": float(np.mean(errors)),
                        "azimuth_accepted": bool(result.get("ok")),
                        "azimuth_error_deg": (angular_error(result["theta_deg"], true_theta)
                            if result.get("ok") else float("nan")),
                        "denoise_gain_db": float(denoise.get("gain_db", 0.0)),
                    })
    path = ROOT / "tools" / "audit_filtering_results.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Число экспериментов:", len(rows))
    print(f"{'Шум':<8} {'SNR':>4} {'Фильтр':<8} {'MAE TDOA':>12} {'Принятых':>9} {'MAE θ':>8}")
    for kind in NOISES:
        for snr in SNRS:
            for mode in MODES:
                a = [r for r in rows if r["noise"] == kind and
                     r["snr_db"] == snr and r["mode"] == mode]
                vals = [r["azimuth_error_deg"] for r in a
                        if r["azimuth_accepted"]]
                print(f"{kind:<8} {snr:>4} {mode:<8} "
                      f"{np.mean([r['tdoa_mae_samples'] for r in a]):>12.3f} "
                      f"{len(vals):>6}/{len(a):<2} "
                      f"{np.mean(vals) if vals else float('nan'):>8.2f}")
    print("CSV:", path)


if __name__ == "__main__":
    main()
