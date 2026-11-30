"""Диаграмма архитектуры кода GCC-PHAT — рисуется matplotlib'ом.

Запуск:  python -m micarray_sim.make_diagram
Результат: docs/architecture.png  (и .svg рядом)

Почему не graphviz: установленный dot 16.1.0 падает с нарушением доступа
даже на тривиальном digraph из трёх узлов, поэтому рисуем сами.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ палитра
BG = "#ffffff"
INK = "#1b1f27"
MUTED = "#6b7280"

MODULE_STYLE = {
    "core": dict(fc="#e8f0fe", ec="#3b6fd4", title="core.py — геометрия и прямая задача (эталон)"),
    "gcc": dict(fc="#f1e9fd", ec="#7a4fd4", title="gcc.py — ядро алгоритма GCC-PHAT"),
    "vis": dict(fc="#e6f6ec", ec="#2f9e5a", title="visualize.py — отрисовка (matplotlib, QtAgg)"),
    "app": dict(fc="#fdeceb", ec="#d1544b", title="app.py — GUI на PySide6"),
}

NODE_STYLE = {
    "in":     dict(fc="#fff4cc", ec="#c9a227"),   # входные данные
    "ref":    dict(fc="#d6e4ff", ec="#3b6fd4"),   # эталон
    "algo":   dict(fc="#ffffff", ec="#6b7280"),   # шаги алгоритма
    "accent": dict(fc="#ffd9d9", ec="#d1544b"),   # ключевые шаги
    "peak":   dict(fc="#ffe6c2", ec="#e08a2b"),   # поиск пика
    "out":    dict(fc="#eceff1", ec="#90a4ae"),   # выход
}

CANVAS_W, CANVAS_H = 1620, 1180
FIG_W, FIG_H = 16.2, 11.8
DPI = 100

# --------------------------------------------------------------- размещение
# (x, y) в пикселях, начало координат — левый верхний угол.
MODULES = {
    "core": (30, 120, 330, 430),
    "gcc":  (395, 90, 620, 700),
    "app":  (1050, 120, 540, 430),
    "vis":  (1050, 600, 540, 300),
}

NODES = {
    # --- вход
    "wav":    (55, 45, 250, 46, "WAV-файл\n22050 Гц · моно · 31571 отсч.", "in"),
    "userin": (1240, 45, 250, 46, "Ввод пользователя\nsx, sy, L, c, n, сдвиг", "in"),

    # --- core.py
    "mics":  (55, 165, 280, 40, "mic_positions(L) — квадрат M1..M4, h = L/2", "ref"),
    "dist":  (55, 222, 280, 40, "distances(sx, sy, L) — дальности d_i", "ref"),
    "arr":   (55, 279, 280, 40, "arrival_times(d, c) — τ_i = d_i / c", "ref"),
    "pd":    (55, 336, 280, 40, "pair_delays(τ) — τ_ij = τ_i − τ_j  (6 пар)", "ref"),
    "mpl":   (55, 393, 280, 40, "max_pair_lag(…) — |k_ij| ≤ f_s·d_ij/c   (2)", "ref"),
    "shift": (55, 450, 280, 40, "shift_signal(x, τ, f_s) — дробная задержка", "algo"),
    "load":  (55, 507, 280, 34, "load_wav(path) — scipy, иначе wave", "algo"),

    # --- gcc.py: подготовка
    "nfft":  (420, 165, 250, 40, "nfft_for(n) — nfft ≥ 2n−1   (3)", "algo"),
    "frame": (420, 222, 250, 40, "обрезка кадра — 4 канала по одним границам   (1)", "algo"),
    "analyze": (420, 279, 250, 52, "analyze_frame(…)\nоркестратор: эталон + 6 пар + проверки", "accent"),

    # --- gcc.py: ядро пары
    "fwd":   (695, 165, 295, 40, "fft(x_i), fft(x_j) — прямое преобразование Фурье   (3)", "algo"),
    "cross": (695, 222, 295, 40, "G = X_i · conj(X_j) — кросс-спектр   (4)", "ref"),
    "phatn": (695, 279, 295, 40, "W = G / (|G| + ε) — PHAT, ε = 1e−12   (5)", "accent"),
    "inv":   (695, 336, 295, 40, "corr = ifft(W) — обратное преобразование   (6)", "algo"),
    "reidx": (695, 393, 295, 40, "reindex_lags(corr) — отриц. · 0 · положит.   (7)", "algo"),
    "peak":  (695, 450, 295, 40, "find_peak(…) — максимум ТОЛЬКО в |k| ≤ k_ij   (8)", "peak"),
    "parab": (695, 507, 295, 40, "parabolic_refine(…) — по 3 точкам   (9)", "algo"),

    # --- gcc.py: вспомогательное
    "spec":   (420, 356, 250, 44, "spectrogram(frame[0])\nводопад |STFT|", "algo"),
    "checks": (420, 418, 250, 56, "check_transitivity / check_errors\nτ13 = τ12 + τ23, ошибка к эталону   (11)", "algo"),
    "cli":    (420, 505, 250, 34, "main() — CLI   (10)", "out"),

    # --- app.py
    "mw":      (1075, 165, 490, 42, "MainWindow — QTabWidget: «Звук» | «GCC-PHAT»", "accent"),
    "ctrls":   (1075, 222, 490, 40, "_build_controls() — ползунки n и сдвига, sx, sy, L, c, пара", "algo"),
    "refresh": (1075, 279, 490, 44, "refresh() — единая точка пересчёта", "accent"),
    "table":   (1075, 336, 490, 40, "_update_table() — 6 задержек рядом с истинными   (12)", "algo"),
    "corr":    (1075, 393, 490, 40, "_update_corr() — график корреляции выбранной пары", "algo"),

    # --- visualize.py
    "v1": (1075, 645, 490, 44, "make_canvas() → FigureViews — вкладка «Звук»", "algo"),
    "v2": (1075, 700, 490, 44, "make_gcc_canvas() → GccViews — вкладка «GCC-PHAT»", "algo"),
    "v3": (1075, 755, 490, 34, "save(path) — экспорт PNG", "out"),

    # --- выходы
    "outtab":  (1075, 845, 490, 44, "таблица: τ найдено / τ истина", "out"),
    "outplot": (1075, 900, 490, 60, "графики: водопад, спектры, кросс-спектр,\nPHAT, фаза, корреляция, кадры", "out"),
}

# Подписи, которым тесно на дуге: рисуем в заданной точке.
# name -> (x, y)
FIXED_LABELS = {
    "mpl->peak": (522, 551),
    "parab->analyze": (300, 620),
}

# ------------------------------------------------------------------ стрелки
# (откуда, куда, подпись, изгиб)
EDGES = [
    ("wav", "load", "", 0.0),
    ("load", "shift", "samples, sr", 0.0),
    ("userin", "mics", "", 0.0),

    ("mics", "dist", "pos", 0.0),
    ("dist", "arr", "d_i", 0.0),
    ("arr", "pd", "τ_i", 0.0),
    ("mics", "mpl", "d_ij", 0.18),
    ("pd", "analyze", "τ_ij — эталон", -0.12),
    ("mpl", "analyze", "предел лага k_ij", 0.14),
    ("arr", "shift", "τ_i — модель прихода", 0.30),

    ("shift", "frame", "", 0.0),
    ("analyze", "nfft", "", 0.0),
    ("analyze", "frame", "", 0.0),
    ("frame", "fwd", "x_i, x_j", 0.0),

    ("fwd", "cross", "", 0.0),
    ("cross", "phatn", "", 0.0),
    ("phatn", "inv", "", 0.0),
    ("inv", "reidx", "", 0.0),
    ("reidx", "peak", "", 0.0),
    ("peak", "parab", "", 0.0),
    ("nfft", "fwd", "длина преобразования", -0.30),
    ("mpl", "peak", "физический предел", 0.34),
    ("parab", "analyze", "lag_fine → τ_ij", 0.42),

    ("analyze", "spec", "", 0.0),
    ("analyze", "checks", "", 0.28),
    ("analyze", "cli", "", 0.0),
    ("mw", "ctrls", "", 0.0),
    ("ctrls", "refresh", "значения виджетов", 0.0),
    ("refresh", "table", "", 0.0),
    ("refresh", "corr", "", 0.10),
    ("table", "mw", "", -0.30),
    ("corr", "mw", "", -0.34),

    ("refresh", "v1", "params, signals, sr", -0.22),
    ("refresh", "v2", "analysis, номер пары", 0.16),

    ("table", "outtab", "", 0.0),
    ("v1", "outplot", "", 0.0),
    ("v2", "outplot", "", 0.10),
    ("v1", "v3", "", 0.0),
    ("v2", "v3", "", 0.0),
]

# Длинные связи между панелями — рисуются отдельно, вне панелей,
# чтобы подписи не падали на текст блоков.
# (откуда, куда, точки маршрута, подпись, место подписи)
ROUTES = [
    ("refresh", "analyze",
     [(1600, 301), (1600, 835), (300, 835), (300, 305)],
     "samples, sr, sx, sy, L, c, n, сдвиг", (900, 835), "#e07b39"),
    ("analyze", "refresh",
     [(370, 305), (370, 905), (1580, 905), (1580, 323)],
     "analysis (dict)", (1000, 905), "#2f9e5a"),
    ("checks", "v2",
     [(676, 435), (676, 660), (1075, 660), (1075, 722)],
     "проверки (11)", (880, 660), "#2f9e5a"),
]


def _box(ax, x, y, w, h, text, style, fontsize=8.6, bold=False):
    st = NODE_STYLE[style]
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=6",
        linewidth=1.3, facecolor=st["fc"], edgecolor=st["ec"], zorder=3))
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize, zorder=4, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def _center(name):
    x, y, w, h, *_ = NODES[name]
    return x + w / 2, y + h / 2, x, y, w, h


def _anchor(a, b):
    """Точка на границе прямоугольника a в направлении b."""
    ax_, ay_, ax0, ay0, aw, ah = _center(a)
    bx_, by_ = _center(b)[0], _center(b)[1]
    dx, dy = bx_ - ax_, by_ - ay_
    if dx == 0 and dy == 0:
        return ax_, ay_
    sx = (aw / 2) / abs(dx) if dx else float("inf")
    sy = (ah / 2) / abs(dy) if dy else float("inf")
    s = min(sx, sy)
    return ax_ + dx * s, ay_ + dy * s


def _anchor_pt(a, pt):
    """Точка на границе прямоугольника a в направлении точки pt."""
    ax_, ay_, ax0, ay0, aw, ah = _center(a)
    dx, dy = pt[0] - ax_, pt[1] - ay_
    if dx == 0 and dy == 0:
        return ax_, ay_
    sx = (aw / 2) / abs(dx) if dx else float("inf")
    sy = (ah / 2) / abs(dy) if dy else float("inf")
    s = min(sx, sy)
    return ax_ + dx * s, ay_ + dy * s


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    outdir = root / "docs"
    outdir.mkdir(exist_ok=True)

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)          # инверсия: y растёт вниз
    ax.axis("off")

    ax.text(CANVAS_W / 2, 16, "Архитектура кода GCC-PHAT (micarray_sim)",
            ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    ax.text(CANVAS_W / 2, 42,
            "цвет рамки — модуль   ·   номера (1)…(12) — пункты плана алгоритма   ·   "
            "зелёные стрелки — возврат результата",
            ha="center", va="top", fontsize=9.5, color=MUTED)

    # ---------------------------------------------------------- контейнеры
    for key, (mx, my, mw_, mh) in MODULES.items():
        st = MODULE_STYLE[key]
        ax.add_patch(mpatches.FancyBboxPatch(
            (mx, my), mw_, mh,
            boxstyle="round,pad=0,rounding_size=10",
            linewidth=1.6, facecolor=st["fc"], edgecolor=st["ec"],
            alpha=0.55, zorder=1))
        ax.text(mx + 12, my + 15, st["title"],
                ha="left", va="center", fontsize=10.5, fontweight="bold",
                color=st["ec"], zorder=2)

    # ---------------------------------------------------------- узлы
    for name, (x, y, w, h, text, style) in NODES.items():
        _box(ax, x, y, w, h, text, style,
             bold=(style in ("accent", "peak")))

    # ---------------------------------------------------------- стрелки
    def _label(x, y, text, colour="#374151", ha="center", va="center"):
        ax.text(x, y, text, ha=ha, va=va, fontsize=7.6, color=colour,
                zorder=7,
                bbox=dict(boxstyle="round,pad=0.16", fc="white",
                          ec="#e5e7eb", linewidth=0.5, alpha=0.94))

    for a, b, lbl, bend in EDGES:
        p0 = _anchor(a, b)
        p1 = _anchor(b, a)
        colour = "#2f9e5a" if "найдено" in lbl or "analysis" in lbl else "#3b6fd4"
        arrow = mpatches.FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={bend}",
            arrowstyle="-|>", mutation_scale=11,
            linewidth=1.3, color=colour, zorder=2,
            shrinkA=1.5, shrinkB=2.5)
        ax.add_patch(arrow)
        if lbl:
            fixed = FIXED_LABELS.get(f"{a}->{b}")
            if fixed is not None:
                _label(fixed[0], fixed[1], lbl, colour)
                continue
            # Точка на самой дуге (bezier) и нормаль к ней — так подпись
            # всегда лежит на своей стрелке, а не на чужом блоке.
            cxp = (p0[0] + p1[0]) / 2 - bend * (p1[1] - p0[1])
            cyp = (p0[1] + p1[1]) / 2 + bend * (p1[0] - p0[0])
            t = 0.5
            bx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * cxp + t ** 2 * p1[0]
            by = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * cyp + t ** 2 * p1[1]
            tdx = 2 * (1 - t) * (cxp - p0[0]) + 2 * t * (p1[0] - cxp)
            tdy = 2 * (1 - t) * (cyp - p0[1]) + 2 * t * (p1[1] - cyp)
            nx, ny = -tdy, tdx
            nrm = (nx ** 2 + ny ** 2) ** 0.5 or 1.0
            off = 12.0 * (1 if bend >= 0 else -1)
            _label(bx + nx / nrm * off, by + ny / nrm * off, lbl, colour)

    # ---------------------------------------------------- длинные маршруты
    for a, b, pts, lbl, lpos, colour in ROUTES:
        start = _anchor_pt(a, pts[0])
        end = _anchor_pt(b, pts[-1])
        path = [start, *pts, end]
        for k in range(len(path) - 1):
            seg = path[k:k + 2]
            if k == len(path) - 2:
                ax.add_patch(mpatches.FancyArrowPatch(
                    seg[0], seg[1], arrowstyle="-|>", mutation_scale=11,
                    linewidth=1.5, color=colour, zorder=2,
                    connectionstyle="arc3,rad=0"))
            else:
                ax.add_line(Line2D([seg[0][0], seg[1][0]],
                                   [seg[0][1], seg[1][1]],
                                   linewidth=1.5, color=colour, zorder=2,
                                   solid_capstyle="round"))
        _label(lpos[0], lpos[1], lbl, colour)

    # ---------------------------------------------------------- легенда
    handles = [
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["in"]["fc"],
               markeredgecolor=NODE_STYLE["in"]["ec"], label="входные данные"),
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["ref"]["fc"],
               markeredgecolor=NODE_STYLE["ref"]["ec"], label="эталон (истина)"),
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["algo"]["fc"],
               markeredgecolor=NODE_STYLE["algo"]["ec"], label="шаг алгоритма"),
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["accent"]["fc"],
               markeredgecolor=NODE_STYLE["accent"]["ec"], label="ключевой шаг"),
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["peak"]["fc"],
               markeredgecolor=NODE_STYLE["peak"]["ec"], label="поиск пика"),
        Line2D([], [], marker="s", linestyle="none", markersize=10,
               markerfacecolor=NODE_STYLE["out"]["fc"],
               markeredgecolor=NODE_STYLE["out"]["ec"], label="выход / CLI"),
    ]
    leg = ax.legend(handles=handles, loc="lower left",
                    bbox_to_anchor=(0.018, 0.012), ncol=3, fontsize=9,
                    frameon=True, facecolor="white", edgecolor="#d1d5db")
    leg.set_zorder(6)

    png = outdir / "architecture.png"
    fig.savefig(png, dpi=DPI, facecolor=BG)
    fig.savefig(outdir / "architecture.svg", facecolor=BG)
    plt.close(fig)
    print(f"OK  {png}  ({png.stat().st_size} байт)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
