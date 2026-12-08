"""Headless-проверка GUI: построение окна и переключение числа микрофонов.

Не требует видимого дисплея (QT_QPA_PLATFORM=offscreen). Проверяет, что
MainWindow строится, что смена M пересобирает список пар и что перерисовка
не падает ни на одном M.

Запуск:  .venv\\Scripts\\python.exe tools\\check_gui.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication  # noqa: E402

from micarray_sim import app as app_mod  # noqa: E402
from micarray_sim import core  # noqa: E402
from micarray_sim import prepare  # noqa: E402


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    wav = "test_white_noise.wav"
    qapp = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow(wav)
    win.show()

    print(f"окно построено, стартовое M = {win.mic_count()}, "
          f"пар в списке = {win.cmb_pair.count()}")
    assert win.cmb_pair.count() == len(core.pairs(win.mic_count())), \
        "список пар не совпадает с M"

    bad = []
    for m in range(1, app_mod.MAX_MICS + 1):
        try:
            win.slider_mics.setValue(m)
            qapp.processEvents()
            n_pairs = len(core.pairs(m))
            got = win.cmb_pair.count()
            vis_m = win.views.n_mics
            ok = (got == n_pairs and vis_m == m)
            status = "OK" if ok else "РАСХОЖДЕНИЕ"
            if not ok:
                bad.append((m, f"пар={got} (ждали {n_pairs}), "
                               f"views.n_mics={vis_m}"))
            print(f"  M={m:>2}: пар={got:>3} (ждали {n_pairs:>3})  "
                  f"каналов на графике={vis_m:>2}  {status}")
        except Exception as e:
            bad.append((m, f"{type(e).__name__}: {e}"))
            print(f"  M={m:>2}: ОШИБКА {type(e).__name__}: {e}")

    # Первый кадр: проверяем, что решение вообще посчиталось.
    sol = getattr(win, "solution", None)
    if sol is not None:
        print(f"\nпоследнее решение: азимут {sol['theta_deg']:.2f}°, "
              f"сектор ±{sol['half_width_deg']:.2f}°, ok={sol['ok']}")
    print(f"истинный азимут:   {win._true_bearing():.2f}°")

    # --- Шумоподавление: панель должна переключаться на каждом M ---
    # Это ВТОРАЯ независимая ось: фильтр обязан работать при любом числе
    # микрофонов, а не только при 4 по умолчанию.
    print("\nрежимы шумоподавления (при M = 4):")
    bad_den = []
    win.slider_mics.setValue(4)
    qapp.processEvents()
    if not prepare.AC_PREPROCESS_AVAILABLE:
        print("  пакет acoustic_preprocess недоступен — пропускаем")
    else:
        for idx, (key, label) in enumerate(prepare.DENOISE_MODES):
            try:
                win.cmb_denoise.setCurrentIndex(idx)
                qapp.processEvents()
                info = getattr(win, "denoise_info", None) or {}
                got_mode = win.denoise_mode()
                ok = (got_mode == key)
                if key != "off" and not info.get("applied"):
                    ok = False
                status = "OK" if ok else "РАСХОЖДЕНИЕ"
                if not ok:
                    bad_den.append(
                        (key, f"режим={got_mode}, applied={info.get('applied')}, "
                              f"reason={info.get('reason')}"))
                print(f"  {label:<26} applied={str(info.get('applied')):<5} "
                      f"{info.get('band') or info.get('reason') or '':<14} {status}")
            except Exception as e:
                bad_den.append((key, f"{type(e).__name__}: {e}"))
                print(f"  {label:<26} ОШИБКА {type(e).__name__}: {e}")
        bad.extend(bad_den)

    win.close()
    print()
    if bad:
        print("ПРОВАЛЕНО:")
        for m, msg in bad:
            print(f"  {m}: {msg}")
        return 1
    print("GUI: все M от 1 до "
          f"{app_mod.MAX_MICS} отработали без ошибок.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
