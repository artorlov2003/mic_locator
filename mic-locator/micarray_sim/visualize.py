"""Построение графиков симулятора (тёмная тема) — быстрые пообъектные обновления.

Графики:
  (a) Плоскость — источник и микрофоны, контур задержек.
  (b) Главный сигнальный график — сдвинутые каналы в выбранном окне времени.
  (c) Overview-полоса внизу — полный сигнал с перетаскиваемым окном (drag =
      сдвиг, края = изменение ширины / зум). Колёсико мыши над (b) зумит,
      перетаскивание на (b) панорамирует — как в звуковом редакторе.

Дизайн: все артисты создаются один раз, обновления идут через set_data /
set_offsets / set_array — миллисекунды на кадр.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from . import core

# Тёмная палитра
BG = "#16181d"
FG = "#e8e8e8"
GRID = "#3a3f4b"
ACCENTS = ["#4c8bf5", "#ff6b6b", "#58d68d", "#f5c169"]
SRC_COLOR = "#ffffff"
CMAP = "plasma"

PLANE_GRID_N = 260
PLANE_EXTENT = 34.0

# Вертикальный оффсет между дорожками каналов
CH_OFFSET = 2.0

# Окно времени
MIN_WIN_MS = 5.0
EDGE_PX = 10.0  # допуск захвата краёв окна (в пикселях)
OVERVIEW_ALPHA = 0.35

# Фиксированный размер вкладки GCC-PHAT (дюймы) и плотность вывода.
# Вкладка прокручивается, поэтому размер не зависит от размера окна.
GCC_FIG_W = 15.0
GCC_FIG_H = 11.0
GCC_DPI = 100


def _setup_dark() -> None:
    if getattr(_setup_dark, "done", False):
        return
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": FG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": FG,
            "xtick.color": FG,
            "ytick.color": FG,
            "grid.color": GRID,
            "grid.alpha": 0.4,
            "axes.grid": True,
        }
    )
    _setup_dark.done = True


def make_canvas(world_extent=PLANE_EXTENT) -> "FigureViews":
    """Создать канвас с четырьмя субаплотами. Возвращает связку views.canvas."""
    _setup_dark()
    fig = Figure(figsize=(15, 9))
    fig.patch.set_facecolor(BG)
    canvas = FigureCanvas(fig)
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1.0, 1.15, 1.15], height_ratios=[1.25, 0.30],
        left=0.055, right=0.99, top=0.96, bottom=0.07,
        wspace=0.22, hspace=0.55,
    )
    ax_plane = fig.add_subplot(gs[0, 0])
    ax_signals = fig.add_subplot(gs[0, 1])
    ax_corr = fig.add_subplot(gs[0, 2])
    ax_overview = fig.add_subplot(gs[1, :])

    return FigureViews(fig, canvas, ax_plane, ax_signals, ax_overview,
                       world_extent, ax_corr)


class FigureViews:
    """Все графики; артисты создаются один раз, данные обновляются на месте."""

    def __init__(self, fig, canvas, ax_plane, ax_signals, ax_overview, extent,
                 ax_corr=None):
        self.fig = fig
        self.canvas = canvas
        self.ax_plane = ax_plane
        self.ax_signals = ax_signals
        self.ax_overview = ax_overview
        self.ax_corr = ax_corr
        self.extent = extent

        self._build_plane()
        self._build_signals()
        self._build_overview()
        if self.ax_corr is not None:
            self._build_corr()
        self._connect_events()

        # состояние окна времени (мс); sentinel x1<x0 = ещё не задано → весь сигнал
        self.win_x0 = 0.0
        self.win_x1 = -1.0
        self.total_ms = 1.0
        self._press = None  # dict для интеракции

    # ------------------------------------------------------------ build
    def _build_plane(self):
        ax = self.ax_plane
        e = self.extent
        n = PLANE_GRID_N
        xs = np.linspace(-e, e, n + 1)
        ys = np.linspace(-e, e, n + 1)
        X, Y = np.meshgrid(xs, ys)
        self.grid = (X, Y)
        Z = np.zeros_like(X[:-1, :-1], dtype=float)
        self.delay_image = ax.pcolormesh(X, Y, Z, cmap=CMAP, shading="auto", alpha=0.55)

        self.mic_scatter = ax.scatter(np.zeros(4), np.zeros(4), s=150,
                                      c=ACCENTS[:4], edgecolors="white",
                                      linewidths=1.2, zorder=6)
        self.mic_labels = [
            ax.text(0, 0, m, color=ACCENTS[i], fontsize=9, weight="bold", zorder=7)
            for i, m in enumerate(core.mic_labels())
        ]
        self.mic_lines = [
            ax.plot([], [], ls="--", color=ACCENTS[i], lw=1.3, alpha=0.9, zorder=4)[0]
            for i in range(4)
        ]
        self.dist_texts = [
            ax.text(0, 0, "", color=ACCENTS[i], fontsize=8, zorder=8) for i in range(4)
        ]
        self.src_scatter = ax.scatter([], [], s=250, c=SRC_COLOR, marker="*",
                                      edgecolors="black", linewidths=0.6, zorder=6)
        self.src_label = ax.text(0, 0, "", color=SRC_COLOR, fontsize=9,
                                 weight="bold", zorder=8)

        ax.set_xlabel("x, м")
        ax.set_ylabel("y, м")
        ax.set_title("Плоскость: источник и микрофоны")
        ax.set_aspect("equal")

        # cbar = self.fig.colorbar(self.delay_image, ax=ax, orientation="vertical",
        #                          fraction=0.05, pad=0.04)
        # cbar.set_label("задержка, мс")
        # cbar.ax.tick_params(colors=FG)
        # cbar.outline.set_visible(False)

    def _build_signals(self):
        ax = self.ax_signals
        self.sig_lines = [ax.plot([], [], lw=1.1, color=c)[0] for c in ACCENTS]
        self.t0_line = ax.axvline(0.0, color=FG, lw=1.0, ls=":", alpha=0.7)
        ax.set_xlabel("время, мс")
        ax.set_ylabel("амплитуда (канал с оффсетом)")
        ax.set_title("Сигналы микрофонов")
        ax.legend(self.sig_lines, core.mic_labels(), loc="upper right",
                  framealpha=0.3, facecolor=BG, edgecolor=GRID, labelcolor=FG,
                  fontsize=8)

    def _build_corr(self):
        """Панель корреляционной функции GCC-PHAT для выбранной пары."""
        ax = self.ax_corr
        # Физический предел — заливка.
        self.corr_limit = ax.axvspan(-1.0, 1.0, color="#58d68d", alpha=0.12,
                                     zorder=1)
        self.corr_line = ax.plot([], [], lw=1.0, color=ACCENTS[0], zorder=3)[0]
        self.corr_dot = ax.plot([], [], "o", color="#ff6b6b", ms=6, zorder=6)[0]
        # Истина и пик — ТОЧКАМИ сверху и снизу, чтобы не перекрывать пик
        # и друг друга. Истина — сверху (жёлтая), найденный пик — снизу (красный).
        self.corr_true = ax.plot([], [], marker="v", color="#f5c169", ms=10,
                                 ls="none", zorder=6,
                                 label="истина")[0]
        self.corr_peak = ax.plot([], [], marker="^", color="#ff6b6b", ms=10,
                                 ls="none", zorder=6,
                                 label="найденный пик")[0]
        ax.set_xlabel("лаг, отсчёты")
        ax.set_ylabel("PHAT-корреляция")
        ax.set_title("Корреляция (выбранная пара)")
        ax.legend([self.corr_limit, self.corr_true, self.corr_peak, self.corr_dot],
                  ["физический предел", "истина", "найденный пик", "максимум"],
                  loc="upper right", framealpha=0.3, facecolor=BG,
                  edgecolor=GRID, labelcolor=FG, fontsize=8)
        self.corr_note = ax.text(0.02, 0.03, "", transform=ax.transAxes,
                                 color=FG, fontsize=8, va="bottom", zorder=7)

    def update_corr(self, pair_result: dict | None, zoom: int | None = None) -> None:
        """Обновить панель корреляции по результату одной пары.

        zoom — сколько отсчётов влево/вправо от пика показывать; None = предел.
        """
        if self.ax_corr is None:
            return
        if pair_result is None:
            self.corr_line.set_data([], [])
            self.corr_note.set_text("")
            self.canvas.draw_idle()
            return

        lags = pair_result["lags"]
        vals = pair_result["values"]
        lag = pair_result["lag"]
        lag_fine = pair_result["lag_fine"]
        lag_true = pair_result["lag_true"]
        ml = pair_result["max_lag"]

        # Окно показа центрируем на ИСТИННОЙ задержке: так одновременно видны
        # и физический предел, и найденный пик, и их расхождение.
        span = int(zoom) if zoom else max(int(ml * 1.6), 12)
        span = max(span, 5)
        center = lag_true if np.isfinite(lag_true) else lag
        lo, hi = center - span, center + span
        mask = (lags >= lo) & (lags <= hi)
        self.corr_line.set_data(lags[mask], vals[mask])

        self.corr_limit.remove()
        self.corr_limit = self.ax_corr.axvspan(-ml, ml, color="#58d68d",
                                               alpha=0.12, zorder=1)
        self.corr_dot.set_data([lag], [pair_result["peak"]])
        self.ax_corr.set_xlim(lo, hi)

        # Масштаб по Y — по видимому окну, с опорой на найденный пик.
        # Робастно: берём максимум в окне, но не даём случайному выбросу
        # «съесть» масштаб. Пик и его окрестность должны быть видны отчётливо.
        vis = vals[mask]
        if vis.size:
            vmax = float(np.max(np.abs(vis)))
            if vmax > 0:
                self.ax_corr.set_ylim(-1.15 * vmax, 1.15 * vmax)

        # Точки ставим у самой верхней и самой нижней границы осей: тогда они
        # не перекрывают кривую, пик и друг друга. Позиция пересчитывается
        # после каждого изменения ylim.
        y0, y1 = self.ax_corr.get_ylim()
        self.corr_true.set_data([lag_true], [y1 * 0.92])
        self.corr_peak.set_data([lag_fine], [y0 * 0.92])

        err = lag_fine - lag_true
        self.corr_note.set_text(
            f"истина {lag_true:+.2f}   найдено {lag_fine:+.2f}   "
            f"ошибка {err:+.3f} отс"
        )
        self.canvas.draw_idle()

    def _build_overview(self):
        ax = self.ax_overview
        self.ov_lines = [ax.plot([], [], lw=0.9, color=c, alpha=OVERVIEW_ALPHA)[0]
                         for c in ACCENTS]
        # окно: полупрозрачная заливка + яркие края
        ymin, ymax = self._channel_ylim()
        self.win_rect = Rectangle((0, ymin), 1, ymax - ymin,
                                  facecolor=ACCENTS[0], alpha=0.18,
                                  edgecolor=ACCENTS[0], lw=1.2, zorder=3)
        self.handle_l = ax.axvline(0.0, color=ACCENTS[0], lw=2.5, zorder=5)
        self.handle_r = ax.axvline(1.0, color=ACCENTS[0], lw=2.5, zorder=5)
        # Границы анализируемого фрагмента GCC-PHAT на полной длине сигнала.
        self.frame_span = ax.axvspan(0.0, 1.0, color="#ff6b6b", alpha=0.30,
                                     zorder=4)
        self.frame_l = ax.axvline(0.0, color="#ff6b6b", lw=1.6, ls="--",
                                  zorder=5)
        self.frame_r = ax.axvline(1.0, color="#ff6b6b", lw=1.6, ls="--",
                                  zorder=5)
        ax.add_patch(self.win_rect)
        ax.set_xlabel("время, мс")
        ax.set_title("Обзор сигнала (красное — фрагмент, поданный в GCC-PHAT)")
        ax.tick_params(labelleft=False)
        ax.set_ylim(ymin, ymax)

    def set_frame_span(self, start: int, n: int, sr: int) -> None:
        """Показать на обзоре, какой именно фрагмент подан в GCC-PHAT."""
        t0 = start / sr * 1000.0
        t1 = (start + n) / sr * 1000.0
        self.frame_span.set_bounds((t0, self._channel_ylim()[0],
                                    max(t1 - t0, 1e-6),
                                    self._channel_ylim()[1] - self._channel_ylim()[0]))
        self.frame_l.set_xdata([t0, t0])
        self.frame_r.set_xdata([t1, t1])
        self.canvas.draw_idle()

    # --------------------------------------------------------- helpers
    @staticmethod
    def _channel_ylim():
        return -0.7, CH_OFFSET * 3 + 0.7

    # -------------------------------------------------------- events
    def _connect_events(self):
        c = self.canvas
        self._cids = [
            c.mpl_connect("button_press_event", self._on_press),
            c.mpl_connect("button_release_event", self._on_release),
            c.mpl_connect("motion_notify_event", self._on_motion),
            c.mpl_connect("scroll_event", self._on_scroll),
        ]

    def _on_press(self, ev):
        if ev.button != 1:
            return
        self._press = {"xdata": ev.xdata, "x0": self.win_x0, "x1": self.win_x1}
        if ev.inaxes is self.ax_overview:
            mx = self._overview_display_x(ev.x)
            if mv := self._edge_mode(ev.x):
                self._press["mode"] = mv
            elif self.win_x0 <= ev.xdata <= self.win_x1:
                self._press["mode"] = "move"
            elif ev.xdata is not None:
                # клик вне окна — центрируем на него для скорости
                self._press["mode"] = "jump"
        elif ev.inaxes is self.ax_signals:
            self._press["mode"] = "pan-main"

    def _on_release(self, ev):
        self._press = None

    def _on_motion(self, ev):
        if not self._press or ev.xdata is None:
            return
        mode = self._press.get("mode")
        x0, x1 = self._press["x0"], self._press["x1"]
        if mode == "move":
            dx = ev.xdata - self._press["xdata"]
            self.set_window(x0 + dx, x1 + dx)
        elif mode == "resize-left":
            nx0 = min(max(ev.xdata, 0.0), x1 - MIN_WIN_MS)
            self.set_window(nx0, x1)
        elif mode == "resize-right":
            nx1 = max(min(ev.xdata, self.total_ms), x0 + MIN_WIN_MS)
            self.set_window(x0, nx1)
        elif mode == "jump":
            w = x1 - x0
            self.set_window(ev.xdata, ev.xdata + w)
        elif mode == "pan-main":
            dx = ev.xdata - self._press["xdata"]
            self.set_window(x0 + dx, x1 + dx)

    def _on_scroll(self, ev):
        if ev.inaxes is not self.ax_signals or ev.step == 0:
            return
        factor = 1.0 / 1.25 if ev.step > 0 else 1.25
        self.zoom_around(ev.xdata, factor)

    def _edge_mode(self, px):
        """'resize-left' / 'resize-right' / None по близости к краю в пикселях."""
        xl = self.ax_overview.transData.transform([[self.win_x0, 0]])[0][0]
        xr = self.ax_overview.transData.transform([[self.win_x1, 0]])[0][0]
        if abs(px - xl) <= EDGE_PX:
            return "resize-left"
        if abs(px - xr) <= EDGE_PX:
            return "resize-right"
        return None

    def _overview_display_x(self, px):
        return px

    # ------------------------------------------------------- window
    def set_window(self, x0, x1):
        if self.total_ms <= 0:
            return
        w = min(x1 - x0, self.total_ms)
        if w < MIN_WIN_MS:
            w = MIN_WIN_MS
        x0 = min(max(x0, 0.0), self.total_ms - w)
        x1 = x0 + w
        self.win_x0, self.win_x1 = x0, x1
        self.ax_signals.set_xlim(x0, x1)
        self._redraw_window()
        self.canvas.draw_idle()

    def zoom_around(self, cx, factor):
        if cx is None or self.total_ms <= 0:
            return
        w = self.win_x1 - self.win_x0
        nw = min(max(w * factor, MIN_WIN_MS), self.total_ms)
        ratio = 0.5 if w <= 0 else (cx - self.win_x0) / w
        x0 = cx - ratio * nw
        self.set_window(x0, x0 + nw)

    def reset_view(self):
        self.set_window(0.0, self.total_ms)

    def set_total_ms(self, total):
        if total <= 0:
            total = 1.0
        self.total_ms = float(total)
        # первая инициализация (sentinel) → весь сигнал
        if self.win_x1 - self.win_x0 < MIN_WIN_MS and self.win_x1 < self.win_x0:
            self.win_x0, self.win_x1 = 0.0, total
            self.ax_signals.set_xlim(0.0, total)
            self._redraw_window()
            return
        # если старое окно больше не в пределах — сжимаем
        if self.win_x1 - self.win_x0 > total:
            self.win_x0, self.win_x1 = 0.0, total
        else:
            self.set_window(self.win_x0, self.win_x1)

    def _redraw_window(self):
        ymin, ymax = self._channel_ylim()
        self.win_rect.set_bounds((self.win_x0, ymin,
                                  self.win_x1 - self.win_x0, ymax - ymin))
        self.handle_l.set_xdata([self.win_x0, self.win_x0])
        self.handle_r.set_xdata([self.win_x1, self.win_x1])

    # ------------------------------------------------------------ update
    def update(self, params: dict, signals: list, sr: int) -> None:
        self._update_plane(params)

        maxlen = max(len(s) for s in signals) if signals else 0
        self.set_total_ms(maxlen / sr * 1000.0)
        self._update_signals(signals, sr)
        self._update_overview(signals, sr)
        self.canvas.draw_idle()

    def set_corr_pair(self, pair_result: dict | None, zoom: int | None = None):
        """Показать корреляционную функцию выбранной пары."""
        self.update_corr(pair_result, zoom=zoom)

    def _update_plane(self, p):
        sx, sy, L = p["sx"], p["sy"], p["L"]
        mics = core.mic_positions(L)
        dists = core.distances(sx, sy, L)
        taus = core.arrival_times(dists, p["c"])

        X, Y = self.grid
        Z = np.hypot(X[:-1, :-1] - sx, Y[:-1, :-1] - sy) / p["c"] * 1000.0
        self.delay_image.set_array(Z.ravel())

        self.mic_scatter.set_offsets(mics)
        for i, (mx, my) in enumerate(mics):
            self.mic_lines[i].set_data([sx, mx], [sy, my])
            self.mic_labels[i].set_position((mx, my))
            midx, midy = (sx + mx) / 2, (sy + my) / 2
            self.dist_texts[i].set_position((midx, midy))
            self.dist_texts[i].set_text(f"d={dists[i]:.2f} м  τ={taus[i] * 1000:.2f} мс")

        self.src_scatter.set_offsets([(sx, sy)])
        self.src_label.set_position((sx, sy))
        self.src_label.set_text(f"S ({sx:.2f}, {sy:.2f})")

        pts = np.vstack([mics, [sx, sy]])
        cx, cy = pts.mean(axis=0)
        half = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))) / 2
        span = max(half * 1.35, 3.0)
        self.ax_plane.set_xlim(cx - span, cx + span)
        self.ax_plane.set_ylim(cy - span, cy + span)

    def _update_signals(self, signals, sr):
        for i, (line, sig) in enumerate(zip(self.sig_lines, signals)):
            t_ms = np.arange(len(sig)) / sr * 1000.0
            line.set_data(t_ms, sig + i * CH_OFFSET)
        ymin, ymax = self._channel_ylim()
        self.ax_signals.set_ylim(ymin, ymax)

    def _update_overview(self, signals, sr):
        for i, (line, sig) in enumerate(zip(self.ov_lines, signals)):
            t_ms = np.arange(len(sig)) / sr * 1000.0
            line.set_data(t_ms, sig + i * CH_OFFSET)
        self.ax_overview.set_xlim(0, self.total_ms)
        self._redraw_window()


def new_qt_app():
    """Создать/вернуть QApplication (идемпотентно)."""
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# ==========================================================================
#  Вкладка GCC-PHAT: графики промежуточных шагов алгоритма
# ==========================================================================
def make_gcc_canvas() -> "GccViews":
    """Канвас второй вкладки: шаги алгоритма от Фурье до корреляции.

    Раскладка 3x3:
      (0,0) водопад |STFT|        (0,1) спектры каналов |X_i|, |X_j|
      (0,2) корреляция PHAT        (1,0) кросс-спектр |G| и его фаза
      (1,1) веса PHAT              (1,2) фазовый наклон
      (2,:) фрагменты двух каналов во времени

    Размер фигуры фиксированный и намеренно большой: вкладка прокручивается,
    поэтому панели не сжимаются под размер окна.
    """
    _setup_dark()
    fig = Figure(figsize=(GCC_FIG_W, GCC_FIG_H))
    fig.patch.set_facecolor(BG)
    canvas = FigureCanvas(fig)
    canvas.setMinimumSize(int(GCC_FIG_W * GCC_DPI), int(GCC_FIG_H * GCC_DPI))
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.15, 1.0, 0.75],
        left=0.055, right=0.985, top=0.955, bottom=0.06,
        wspace=0.24, hspace=0.62,
    )
    axs = {
        "waterfall": fig.add_subplot(gs[0, 0]),
        "spectra": fig.add_subplot(gs[0, 1]),
        "corr": fig.add_subplot(gs[0, 2]),
        "cross": fig.add_subplot(gs[1, 0]),
        "weights": fig.add_subplot(gs[1, 1]),
        "phase": fig.add_subplot(gs[1, 2]),
        "frames": fig.add_subplot(gs[2, :]),
    }
    return GccViews(fig, canvas, axs)


class GccViews:
    """Графики промежуточных расчётов GCC-PHAT."""

    def __init__(self, fig, canvas, axs: dict):
        self.fig = fig
        self.canvas = canvas
        self.axs = axs
        self._sr = 22050  # перезаписывается в update_all
        self._build()

    # ------------------------------------------------------------- build
    def _build(self):
        a = self.axs

        # --- водопад (спектрограмма) ---
        ax = a["waterfall"]
        _x = np.zeros(3)
        _y = np.zeros(2)
        self.wf_mesh = ax.pcolormesh(_x, _y, np.zeros((1, 2)),
                                     cmap=CMAP, shading="auto")
        ax.set_xlabel("время, мс")
        ax.set_ylabel("частота, Гц")
        ax.set_title("Водопад |STFT| (канал M1), дБ")

        # --- спектры двух каналов ---
        ax = a["spectra"]
        self.sp_i = ax.plot([], [], lw=0.9, color=ACCENTS[0])[0]
        self.sp_j = ax.plot([], [], lw=0.9, color=ACCENTS[1])[0]
        self.sp_pair_lbl = ax.text(0.02, 0.94, "", transform=ax.transAxes,
                                   color=FG, fontsize=8, va="top")
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("|X|, дБ")
        ax.set_title("Спектры каналов (шаг: БПФ)")
        ax.legend([self.sp_i, self.sp_j], ["канал i", "канал j"],
                  loc="upper right", framealpha=0.3, facecolor=BG,
                  edgecolor=GRID, labelcolor=FG, fontsize=8)

        # --- кросс-спектр: модуль и фаза ---
        ax = a["cross"]
        self.cs_mag = ax.plot([], [], lw=0.8, color=ACCENTS[3])[0]
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("|G|", color=ACCENTS[3])
        ax.set_title("Кросс-спектр G = X_i · conj(X_j)")
        ax2 = ax.twinx()
        self.cs_phase = ax2.plot([], [], lw=0.8, color=ACCENTS[2], alpha=0.8)[0]
        ax2.set_ylabel("фаза G, рад", color=ACCENTS[2])
        ax2.tick_params(axis="y", colors=ACCENTS[2])
        ax2.set_ylim(-np.pi, np.pi)
        ax2.grid(False)
        self.ax_cross_phase = ax2

        # --- веса PHAT ---
        ax = a["weights"]
        self.w_freq = ax.plot([], [], lw=0.8, color=ACCENTS[2])[0]
        self.w_limit = ax.axhline(1.0, color=FG, ls=":", lw=1.0, alpha=0.7)
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("|Ψ| = 1/(|G|+ε)")
        ax.set_title("Веса PHAT: модуль убран, осталась фаза")

        # --- фазовый наклон ---
        ax = a["phase"]
        self.ph_line = ax.plot([], [], lw=1.0, color=ACCENTS[0])[0]
        self.ph_ideal = ax.plot([], [], lw=1.2, color="#f5c169", ls="--")[0]
        self.ph_txt = ax.text(0.02, 0.05, "", transform=ax.transAxes,
                              color=FG, fontsize=8, va="bottom")
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("фаза, рад")
        ax.set_title("Фазовый наклон → задержка")

        # --- корреляция ---
        ax = a["corr"]
        self.c_limit = ax.axvspan(-1, 1, color="#58d68d", alpha=0.12, zorder=1)
        self.c_line = ax.plot([], [], lw=1.0, color=ACCENTS[0], zorder=3)[0]
        self.c_dot = ax.plot([], [], "o", color="#ff6b6b", ms=6, zorder=6)[0]
        self.c_true = ax.plot([], [], marker="v", color="#f5c169", ms=10,
                              ls="none", zorder=6, label="истина")[0]
        self.c_peak = ax.plot([], [], marker="^", color="#ff6b6b", ms=10,
                              ls="none", zorder=6, label="найденный пик")[0]
        self.c_txt = ax.text(0.02, 0.05, "", transform=ax.transAxes,
                             color=FG, fontsize=8, va="bottom", zorder=7)
        ax.set_xlabel("лаг, отсчёты")
        ax.set_ylabel("корреляция")
        ax.set_title("Обратное БПФ → корреляция по лагам")
        ax.legend([self.c_limit, self.c_true, self.c_peak],
                  ["физический предел", "истина", "найденный пик"],
                  loc="upper right", framealpha=0.3, facecolor=BG,
                  edgecolor=GRID, labelcolor=FG, fontsize=8)

        # --- фрагменты двух каналов ---
        ax = a["frames"]
        self.fr_i = ax.plot([], [], lw=0.9, color=ACCENTS[0])[0]
        self.fr_j = ax.plot([], [], lw=0.9, color=ACCENTS[1], alpha=0.85)[0]
        ax.set_xlabel("время, мс")
        ax.set_ylabel("амплитуда")
        ax.set_title("Фрагмент: два канала, поданные на вход")
        ax.legend([self.fr_i, self.fr_j], ["канал i", "канал j"],
                  loc="upper right", framealpha=0.3, facecolor=BG,
                  edgecolor=GRID, labelcolor=FG, fontsize=8)

    # ------------------------------------------------------------ update
    def update_all(self, analysis: dict, pair_index: int = 0) -> None:
        """Обновить все панели по результату analyze_frame."""
        if not analysis or not analysis.get("pairs"):
            return
        pairs = analysis["pairs"]
        idx = int(np.clip(pair_index, 0, len(pairs) - 1))
        r = pairs[idx]
        sr = analysis["sr"]
        self._sr = sr
        self._waterfall(analysis)
        self._spectra(r)
        self._cross(r)
        self._weights(r)
        self._phase(r)
        self._corr(r)
        self._frames(r, sr)
        self.canvas.draw_idle()

    def _waterfall(self, analysis):
        """Водопад по ВСЕЙ полосе записи, до частоты Найквиста.

        Раньше полоса обрезалась 4 кГц — это скрывало большую часть спектра:
        у записи вертолёта 99 % энергии лежит ниже ~8 кГц, а у шумовых
        тестовых файлов спектр заполнен вплоть до Найквиста.
        """
        f = analysis.get("spec_freqs")
        t = analysis.get("spec_times")
        db = analysis.get("spec_db")
        if f is None or db is None or f.size < 2:
            return
        # Вся полоса до Найквиста: ничего не отбрасываем.
        k = int(f.size)
        self.wf_mesh.remove()
        ax = self.axs["waterfall"]
        self.wf_mesh = ax.pcolormesh(t, f[:k], db[:k, :], cmap=CMAP,
                                     shading="auto")
        # Контраст по перцентилям, а не по абсолютным min/max: одиночный
        # выброс иначе «съедает» всю цветовую шкалу и водопад выглядит серым.
        vmin = float(np.percentile(db[:k, :], 5.0))
        vmax = float(np.percentile(db[:k, :], 99.5))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(db.min()), float(db.max())
        self.wf_mesh.set_clim(vmin, vmax)
        ax.set_xlabel("время, мс")
        ax.set_ylabel("частота, Гц")
        ax.set_xlim(t[0] if t.size else 0, t[-1] if t.size else 1)
        ax.set_ylim(0, f[k - 1] if k else 1)
        ax.set_title(f"Водопад |STFT| (канал M1), 0…{f[k-1]:.0f} Гц, дБ")

    def _band(self, nfft: int) -> tuple[np.ndarray, int]:
        """Полоса показа спектров и кросс-спектра — вся, до частоты Найквиста.

        Обрезать её нельзя: у записи вертолёта 99 % энергии лежит ниже ~8 кГц,
        а тестовый белый шум заполнен вплоть до 11 кГц.
        """
        sr = self._sr
        df = sr / nfft
        k_hi = max(4, int((sr / 2.0) / df) + 1)
        return np.arange(k_hi) * df, k_hi

    def _phase_band(self, nfft: int) -> tuple[np.ndarray, int]:
        """Полоса ТОЛЬКО для фазового наклона.

        Здесь ограничение осмысленно: фаза линейна по частоте лишь там, где
        кросс-спектр значим, а на краю полосы он обычно уже шумовой. Границу
        берём по энергии кросс-спектра, а не жёсткой константой.
        """
        sr = self._sr
        df = sr / nfft
        k_hi = max(4, int((sr / 2.0) / df) + 1)
        return np.arange(k_hi) * df, k_hi

    def _spectra(self, r):
        """Спектры двух каналов в дБ."""
        st = r.get("steps")
        if not st:
            return
        f, k_hi = self._band(st["nfft"])

        def mag_db(X):
            m = np.abs(X[:k_hi])
            ref = m.max() if m.size and m.max() > 0 else 1.0
            return 20.0 * np.log10(np.maximum(m / ref, 1e-4))

        self.sp_i.set_data(f, mag_db(st["Xi"]))
        self.sp_j.set_data(f, mag_db(st["Xj"]))
        ax = self.axs["spectra"]
        ax.set_xlim(0, f[-1] if f.size else 1)
        # Масштаб по фактическому минимуму кривых, с небольшим запасом,
        # вместо жёстких −60..5 дБ (иначе график «висит» в пустоте).
        lo = min(float(np.min(mag_db(st["Xi"]))), float(np.min(mag_db(st["Xj"]))))
        ax.set_ylim(max(lo - 3.0, -100.0), 5.0)
        self.sp_pair_lbl.set_text(f"пара {r['label']}   (0 дБ = максимум)")

    def _cross(self, r):
        """Кросс-спектр: модуль в дБ и фаза там, где |G| значим."""
        st = r.get("steps")
        if not st:
            return
        f, k_hi = self._band(st["nfft"])
        G = st["G"][:k_hi]
        mag = np.abs(G)
        ref = mag.max() if mag.size and mag.max() > 0 else 1.0
        db = 20.0 * np.log10(np.maximum(mag / ref, 1e-4))
        self.cs_mag.set_data(f, db)

        # Фаза только над порогом: в провалах |G| аргумент — чистый шум.
        sel = mag >= 0.05 * ref
        self.cs_phase.set_data(f[sel], np.angle(G)[sel])

        ax = self.axs["cross"]
        ax.set_xlim(0, f[-1] if f.size else 1)
        ax.set_ylim(max(float(np.min(db)) - 3.0, -100.0), 5.0)
        self.ax_cross_phase.set_ylim(-np.pi, np.pi)

    def _weights(self, r):
        """Веса PHAT: |W| = 1 в значимых частотах."""
        st = r.get("steps")
        if not st:
            return
        f, k_hi = self._band(st["nfft"])
        W = np.abs(st["W"][:k_hi])
        self.w_freq.set_data(f, W)
        self.axs["weights"].set_xlim(0, f[-1] if f.size else 1)
        self.axs["weights"].set_ylim(0, 1.25)
        self.axs["weights"].set_title(
            "Веса PHAT: |G|/|G| = 1 — остаётся только фаза")



    def _phase(self, r):
        """Фазовый наклон: развёрнутая фаза и прямая −2πfτ для истинной τ.

        Разворот обязателен: без него переходы через ±π дают вертикальные
        полосы вместо наклонной прямой. Полоса — до верхней границы, где
        кросс-спектр ещё значим (по энергии, не по константе).
        """
        st = r.get("steps")
        if not st:
            return
        f, k_hi = self._phase_band(st["nfft"])
        G = st["G"][:k_hi]
        mag = np.abs(G)
        ref = mag.max() if mag.size and mag.max() > 0 else 1.0
        sel = mag >= 0.05 * ref
        if np.count_nonzero(sel) >= 4:
            fx = f[sel]
            ph = np.unwrap(np.angle(G)[sel])
        else:
            fx, ph = f, np.unwrap(np.angle(G))

        self.ph_line.set_data(fx, ph)
        tau_true = r["tau_true"]
        ideal = np.array([])
        if fx.size:
            ideal = -2.0 * np.pi * fx * tau_true
            self.ph_ideal.set_data(fx, ideal)
            self.ph_ideal.set_label(
                f"идеал: −2πfτ, τ={tau_true*1e6:+.0f} мкс")
            self.axs["phase"].legend(loc="upper right", framealpha=0.3,
                                     facecolor=BG, edgecolor=GRID,
                                     labelcolor=FG, fontsize=8)
        ax = self.axs["phase"]
        ax.set_xlim(0, f[-1] if f.size else 1)
        # Масштаб по ОБЕИМ кривым: и измеренной фазе, и идеальной прямой,
        # иначе одна из них уходит за границу осей.
        parts = [a for a in (ph, ideal) if a.size]
        if parts:
            lo = float(min(a.min() for a in parts))
            hi = float(max(a.max() for a in parts))
            pad = 0.08 * max(1e-9, hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
        self.ph_txt.set_text(f"τ пары (истина) = {tau_true*1e6:+.1f} мкс")


    def _corr(self, r):
        lags, vals = r["lags"], r["values"]
        ml = r["max_lag"]
        lag, lag_fine, lag_true = r["lag"], r["lag_fine"], r["lag_true"]
        span = max(int(ml * 1.6), 12)
        center = lag_true if np.isfinite(lag_true) else lag
        lo, hi = center - span, center + span
        mask = (lags >= lo) & (lags <= hi)
        self.c_line.set_data(lags[mask], vals[mask])

        self.c_limit.remove()
        ax = self.axs["corr"]
        self.c_limit = ax.axvspan(-ml, ml, color="#58d68d", alpha=0.12, zorder=1)
        self.c_dot.set_data([lag], [r["peak"]])
        ax.set_xlim(lo, hi)
        vis = vals[mask]
        if vis.size:
            vmax = float(np.max(np.abs(vis)))
            if vmax > 0:
                ax.set_ylim(-1.15 * vmax, 1.15 * vmax)
        y0, y1 = ax.get_ylim()
        self.c_true.set_data([lag_true], [y1 * 0.92])
        self.c_peak.set_data([lag_fine], [y0 * 0.92])
        err = lag_fine - lag_true
        self.c_txt.set_text(f"истина {lag_true:+.2f}  найдено {lag_fine:+.2f}  "
                            f"ошибка {err:+.3f} отс")

    def _frames(self, r, sr):
        """Два канала фрагмента: i сверху, j снизу, каждый со своим масштабом.

        Смещение задаётся в единицах амплитуды по фактическому размаху
        сигнала, поэтому графики не вылетают за пределы осей.
        """
        fi = r.get("frame_i")
        fj = r.get("frame_j")
        if fi is None or fj is None or fi.size == 0 or fj.size == 0:
            return
        t_i = np.arange(len(fi)) / sr * 1000.0
        t_j = np.arange(len(fj)) / sr * 1000.0

        amp = float(max(np.max(np.abs(fi)), np.max(np.abs(fj))))
        if not np.isfinite(amp) or amp <= 0:
            amp = 1.0
        # Разводим каналы: j остаётся вокруг нуля, i поднимается вверх.
        off = 1.5 * amp
        yi = fi + off
        yj = fj
        self.fr_i.set_data(t_i, yi)
        self.fr_j.set_data(t_j, yj)

        ax = self.axs["frames"]
        ax.set_xlim(0, t_i[-1] if t_i.size else 1)
        # Границы — строго по фактически нарисованным данным обоих каналов:
        # каналы могут иметь разную амплитуду, общий amp их не покрывает.
        lo = float(min(yi.min(), yj.min()))
        hi = float(max(yi.max(), yj.max()))
        pad = 0.06 * max(1e-9, hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"Фрагмент: два канала, поданные на вход  ({r['label']})")


    def save(self, path: str) -> None:
        self.fig.savefig(path, dpi=90)
