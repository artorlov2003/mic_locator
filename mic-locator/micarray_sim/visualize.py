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


def _palette(m: int) -> list:
    """Цвета для m каналов/микрофонов.

    Первые четыре берём из ACCENTS — историческая палитра четырёхканальной
    решётки, чтобы вид не менялся. Дальше (M > 4) добираем цвета из tab20,
    пропуская слишком тёмные для тёмной темы. Раньше ACCENTS[i] падал с
    IndexError уже на пятом микрофоне.
    """
    m = int(m)
    if m <= len(ACCENTS):
        return ACCENTS[:m]
    extra = [c for c in plt.get_cmap("tab20").colors
             if 0.35 < float(np.mean(c[:3])) < 0.9]
    out = list(ACCENTS)
    k = 0
    while len(out) < m and extra:
        out.append(extra[k % len(extra)])
        k += 1
    while len(out) < m:                      # страховка на очень большие M
        out.append(ACCENTS[len(out) % len(ACCENTS)])
    return out[:m]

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

        # Текущее число микрофонов. Художники (artists) для каналов создаются
        # под него и ПЕРЕсоздаются, только если M изменилось: перерисовка
        # «на месте» через set_data остаётся быстрой, а смена конфигурации —
        # редкое событие.
        self.n_mics = 0
        self.mic_colors: list = []
        self.mic_labels: list = []
        self.sig_lines: list = []
        self.ov_lines: list = []
        self._sig_legend = None
        self._build_plane_static()
        self._build_signals_axes()
        self._build_overview_axes()
        self._build_mics(4)
        self._build_corr()
        self._connect_events()

        # состояние окна времени (мс); sentinel x1<x0 = ещё не задано → весь сигнал
        self.win_x0 = 0.0
        self.win_x1 = -1.0
        self.total_ms = 1.0
        self._press = None  # dict для интеракции
        self._zoomed = False  # True = кадр плоскости задан кнопкой зума
        self._last_L = 0.0    # последняя база решётки (для зума)

    # ------------------------------------------------------------ build
    def _build_mics(self, m: int):
        """Создать/пересоздать художников для m микрофонов.

        Вызывается при первом построении и при смене числа микрофонов.
        Всё, что не зависит от M (сетка задержек, источник, результат
        решателя), создаётся один раз в _build_plane_static.
        """
        m = int(m)
        if m == self.n_mics:
            return
        self._teardown_mics()
        self.n_mics = m
        self.mic_colors = _palette(m)

        ax = self.ax_plane
        if self.n_mics == 0:
            self.mic_scatter = ax.scatter([], [], s=150, edgecolors="white",
                                          linewidths=1.2, zorder=6)
            self.mic_labels = []
            self.sig_lines = []
            self.ov_lines = []
            return

        self.mic_scatter = ax.scatter(np.zeros(m), np.zeros(m), s=150,
                                      c=self.mic_colors, edgecolors="white",
                                      linewidths=1.2, zorder=6)
        # Линии «источник → микрофон» и подписи задержек убраны намеренно:
        # при нескольких микрофонах это 2M пересекающихся подписей поверх
        # источника, из-за которых сам источник и сектор не читались.
        # Числа задержек доступны в таблице боковой панели.
        self.mic_labels = [
            ax.text(0, 0, lab, color=self.mic_colors[i], fontsize=9,
                    weight="bold", zorder=7, clip_on=True)
            for i, lab in enumerate(core.mic_labels(m))
        ]

        # Дорожки сигналов: столько же, сколько каналов.
        axs = self.ax_signals
        self.sig_lines = [axs.plot([], [], lw=1.1, color=c)[0]
                          for c in self.mic_colors]
        self._sig_legend = axs.legend(self.sig_lines, core.mic_labels(m),
                                      loc="upper right",
                                      framealpha=0.3, facecolor=BG,
                                      edgecolor=GRID, labelcolor=FG, fontsize=8)
        self._sync_channel_ylim()

        axo = self.ax_overview
        self.ov_lines = [axo.plot([], [], lw=0.9, color=c,
                                  alpha=OVERVIEW_ALPHA)[0]
                         for c in self.mic_colors]
        self._redraw_window_band()

    def _teardown_mics(self):
        """Убрать художников каналов перед пересозданием (смена M)."""
        for name in ("mic_scatter",):
            art = getattr(self, name, None)
            if art is not None:
                art.remove()
        for lab in getattr(self, "mic_labels", []) or []:
            lab.remove()
        for line in getattr(self, "sig_lines", []) or []:
            line.remove()
        for line in getattr(self, "ov_lines", []) or []:
            line.remove()
        # Легенда панели сигналов: при пересоздании линий остаётся старая.
        if getattr(self, "_sig_legend", None) is not None:
            try:
                self._sig_legend.remove()
            except Exception:
                pass
            self._sig_legend = None

    def _build_plane_static(self):
        """Художники плоскости, не зависящие от числа микрофонов."""
        ax = self.ax_plane
        e = self.extent
        n = PLANE_GRID_N
        xs = np.linspace(-e, e, n + 1)
        ys = np.linspace(-e, e, n + 1)
        X, Y = np.meshgrid(xs, ys)
        self.grid = (X, Y)
        Z = np.zeros_like(X[:-1, :-1], dtype=float)
        self.delay_image = ax.pcolormesh(X, Y, Z, cmap=CMAP, shading="auto", alpha=0.55)

        self.src_scatter = ax.scatter([], [], s=250, c=SRC_COLOR, marker="*",
                                      edgecolors="black", linewidths=0.6, zorder=6)
        self.src_label = ax.text(0, 0, "", color=SRC_COLOR, fontsize=9,
                                 weight="bold", zorder=8, clip_on=True)

        # --- результат решателя: вектор, сектор, найденная точка ---
        # Сектор неопределённости (заливка) и его границы.
        self.sector_patch = None      # создаётся в update_solution
        self.est_scatter = ax.scatter([], [], s=170, facecolors="none",
                                      edgecolors="#58d68d", linewidths=2.0,
                                      marker="o", zorder=7)
        self.est_arrow = ax.annotate(
            "", xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color="#58d68d", lw=2.2),
            zorder=7)

        # Отдельная метка результата — вынесена в угол, чтобы не наезжать
        # Метка результата — в ЛЕВОМ ВЕРХНЕМ углу осей. В левом нижнем она
        # попадала ровно на источник, который при типовых координатах
        # (отрицательный x, положительный y) оказывается именно там.
        self.est_label = ax.text(0.015, 0.975, "", transform=ax.transAxes,
                                 color="#58d68d", fontsize=8, va="top",
                                 ha="left", zorder=10,
                                 bbox=dict(boxstyle="round,pad=0.3",
                                           facecolor=BG, edgecolor=GRID,
                                           alpha=0.85))

        ax.set_xlabel("x, м")
        ax.set_ylabel("y, м")
        ax.set_title("Плоскость: источник и микрофоны")
        ax.set_aspect("equal")

        # cbar = self.fig.colorbar(self.delay_image, ax=ax, orientation="vertical",
        #                          fraction=0.05, pad=0.04)
        # cbar.set_label("задержка, мс")
        # cbar.ax.tick_params(colors=FG)
        # cbar.outline.set_visible(False)

    def _build_signals_axes(self):
        """Оси панели сигналов — без линий каналов (их создаёт _build_mics)."""
        ax = self.ax_signals
        self.t0_line = ax.axvline(0.0, color=FG, lw=1.0, ls=":", alpha=0.7)
        ax.set_xlabel("время, мс")
        ax.set_ylabel("амплитуда (канал с оффсетом)")
        ax.set_title("Сигналы микрофонов")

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

    def _build_overview_axes(self):
        """Оси обзорной полосы — без линий каналов (их создаёт _build_mics)."""
        ax = self.ax_overview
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
    def _channel_ylim(self):
        """Границы по вертикали для дорожек каналов: по числу каналов.

        Раньше было жёстко CH_OFFSET * 3 (четыре дорожки). Теперь — от
        фактического M, иначе при M > 4 верхние дорожки уходили за кадр.
        """
        k = max(int(self.n_mics), 1)
        return -0.7, CH_OFFSET * (k - 1) + 0.7

    def _sync_channel_ylim(self):
        ymin, ymax = self._channel_ylim()
        self.ax_signals.set_ylim(ymin, ymax)
        self.ax_overview.set_ylim(ymin, ymax)

    def _redraw_window_band(self):
        """Пересоздать прямоугольник окна под новые границы каналов."""
        ymin, ymax = self._channel_ylim()
        try:
            self.win_rect.set_bounds((self.win_x0, ymin,
                                      max(self.win_x1 - self.win_x0, 1e-6),
                                      ymax - ymin))
        except AttributeError:
            pass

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
        # Вернуть и автоподбор кадра плоскости: кнопка «Сброс зума» должна
        # снимать и приближение к оценке.
        self._zoomed = False
        self.fit_plane_limits()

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

    def update_solution(self, solution: dict | None):
        """Нарисовать результат решателя: вектор, сектор неопределённости, точку.

        Сектор — это угловой интервал [theta - half, theta + half], внутри
        которого результат считается достоверным. Если решение отклонено
        (solution['ok'] == False), сектор рисуется, но приглушённо: он
        показывает, что данные не позволили сузить направление.
        """
        ax = self.ax_plane
        if self.sector_patch is not None:
            self.sector_patch.remove()
            self.sector_patch = None

        # Отклонённая оценка не может отображаться как измеренный луч.
        if (solution is None or not solution.get("ok", False)
                or not np.isfinite(solution.get("theta_deg", np.nan))):
            self.est_scatter.set_offsets(np.empty((0, 2)))
            self.est_label.set_text("")
            self.est_arrow.set_position((0, 0))
            self.est_arrow.xy = (0, 0)
            self.canvas.draw_idle()
            return

        th = np.deg2rad(solution["theta_deg"])
        half = np.deg2rad(solution.get("half_width_deg", 0.0))
        ok = bool(solution.get("ok", False))

        # Радиус, до которого тянем вектор и сектор: реальная дальность, но не
        # меньше половины апертуры, иначе вектор вырождается в точку.
        r = float(solution.get("range", 1.0))
        if not np.isfinite(r) or r <= 0:
            r = 1.0

        color = "#58d68d" if ok else "#ff6b6b"

        # Кадр подгоняется ДО отрисовки луча: луч тянется до края видимой
        # области, поэтому ему нужны итоговые границы, а не прошлые. Раньше
        # автоподгонка вызывалась в конце, и на первом кадре луч получал
        # устаревшие пределы.
        if not getattr(self, "_zoomed", False):
            self.fit_plane_limits()

        # Радиус видимой части луча.
        #
        # Раньше он равнялся найденной дальности. На крупном масштабе это
        # делает луч неразличимым: при решётке 2 м и оценке 14 м на кадре
        # ±200 м луч занимает 3 % ширины и пропадает рядом с микрофонами.
        # Поэтому луч всегда тянется до края видимой области — он передаёт
        # НАПРАВЛЕНИЕ, а не дальность (дальность показана числом и точкой
        # оценки). Направление от длины не зависит, поэтому это корректно.
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        # Край кадра по этому направлению: до пересечения с границей.
        ct, st = np.cos(th), np.sin(th)
        lim = []
        if abs(ct) > 1e-12:
            lim += [(x1 - 0.0) / ct if ct > 0 else (x0 - 0.0) / ct]
        if abs(st) > 1e-12:
            lim += [(y1 - 0.0) / st if st > 0 else (y0 - 0.0) / st]
        lim = [v for v in lim if np.isfinite(v) and v > 0]
        r_edge = min(lim) * 0.98 if lim else max(x1 - x0, y1 - y0)
        # Луч не должен быть короче самой оценки: иначе он «не дотягивается»
        # до нарисованной точки.
        r_vis = max(r_edge, r) if np.isfinite(r) and r > 0 else r_edge

        # --- сектор неопределённости ---
        # Сектор короче луча (55 % его длины) и лежит ПОД ним. При широком
        # секторе (а при отклонённом решении он доходит до 180°) заливка на
        # всю длину луча закрывала собой микрофоны и подписи, и направление
        # читалось хуже, чем без неё.
        # if half > np.deg2rad(0.05):
        #     from matplotlib.patches import Wedge
        #     w = Wedge((0.0, 0.0), 0.55 * r_vis,
        #               np.rad2deg(th - half), np.rad2deg(th + half),
        #               facecolor=color, alpha=0.22 if ok else 0.12,
        #               edgecolor=color, lw=1.0, zorder=3,
        #               clip_on=True)
        #     ax.add_patch(w)
        #     self.sector_patch = w

        # --- вектор направления ---
        self.est_arrow.remove()
        self.est_arrow = ax.annotate(
            "", xy=(r_vis * np.cos(th), r_vis * np.sin(th)), xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                            shrinkA=0, shrinkB=0),
            annotation_clip=True, zorder=7)
        try:
            self.est_arrow.set_clip_on(True)
            self.est_arrow.set_clip_box(ax.bbox)
        except Exception:
            pass

        # --- найденная точка ---
        ex = float(solution.get("x", np.nan))
        ey = float(solution.get("y", np.nan))
        far = bool(solution.get("far_field", False))
        # В дальней зоне координат нет вовсе (ищем только азимут), поэтому
        # точку ставим на луче — иначе оценка не была бы видна на плоскости.
        if far:
            ex, ey = 0.55 * r_vis * np.cos(th), 0.55 * r_vis * np.sin(th)
        if np.isfinite(ex) and np.isfinite(ey):
            self.est_scatter.set_offsets([(ex, ey)])
            if far:
                # Координаты в плосковолновой модели бессмысленны: их нет в
                # постановке. Показываем азимут и сектор.
                lines = [f"азимут {solution['theta_deg']:.2f}°",
                         f"сектор ±{solution.get('half_width_deg', 0):.2f}°"]
            else:
                # Компактная метка: широкие строки «оценка (x; y)» перекрывали
                # половину плоскости и налезали на подписи микрофонов.
                # Если дальность на этой решётке не наблюдается, вместо числа
                # пишем «R не изм.» — иначе на графике появляется уверенное
                # «R 13.90 м» для источника в 500 м.
                if solution.get("range_observable", True):
                    r_txt = f"R {r:.2f} м"
                else:
                    r_txt = "R не изм."
                lines = [f"({ex:.2f}; {ey:.2f})",
                         f"угол {solution['theta_deg']:.2f}°",
                         f"{r_txt}   сектор ±{solution.get('half_width_deg', 0):.1f}°"]
            if not ok:
                # Причина обрезается по СЛОВУ, а не по символу: иначе
                # строка рвётся посреди слова («широкий (3»).
                rsn = str(solution.get("reason", ""))
                if len(rsn) > 26:
                    cut = rsn[:26].rsplit(" ", 1)[0]
                    rsn = (cut or rsn[:26]) + "…"
                lines.append("ОТКЛОНЕНО: " + rsn)
            # self.est_label.set_text("\n".join(lines))
            # self.est_label.set_color(color)
        else:
            self.est_scatter.set_offsets(np.empty((0, 2)))
            self.est_label.set_text("")

        self.canvas.draw_idle()

    def zoom_to_solution(self, solution: dict | None, pad_frac: float = 0.35):
        """Приблизить плоскость к найденной точке — тогда сектор виден.

        При секторе ±0.5° и дальности 2.5 м поперечный размер сектора —
        сантиметры, и на общем плане он неразличим. Окно выбирается так,
        чтобы сектор занимал заметную часть кадра, но центр решётки при этом
        по возможности оставался в кадре — иначе теряется ориентация.
        """
        if solution is None or not np.isfinite(solution.get("x", np.nan)):
            return
        ex, ey = float(solution["x"]), float(solution["y"])
        r = float(solution.get("range", 1.0))
        if not np.isfinite(r) or r <= 0:
            r = 1.0
        half = max(np.deg2rad(solution.get("half_width_deg", 1.0)), 1e-3)
        # Поперечный размер сектора на этой дальности.
        cross = 2.0 * r * np.sin(min(half, np.pi / 2))
        span = max(cross / pad_frac, r * 0.10)
        # Не даём окну стать настолько узким, что весь вектор не помещается:
        # оставляем хотя бы четверть дальности.
        span = max(span, r * 0.25)

        # Центр кадра — середина между решёткой и оценкой, а не сама оценка:
        # иначе центр решётки уходит за границу и теряется ориентация.
        L = getattr(self, "_last_L", 0.0)
        # Диапазон, который обязан попасть в кадр: начало координат (решётка)
        # и найденная точка.
        need = max(2.0 * abs(ex), 2.0 * abs(ey), 1e-6)
        cx, cy = ex / 2.0, ey / 2.0
        span = max(span, 0.5 * need)
        # Микрофоны обязаны остаться в кадре: без них теряется ориентация,
        # а их подписи выносятся наружу от центра решётки и при слишком
        # тесном окне упирались в рамку. Учитываем апертуру конфигурации:
        # для круговой решётки крайняя точка лежит на радиусе D/2, а не на
        # диагонали квадрата, поэтому множитель берётся от фактического
        # размаха координат, а не от √2·L.
        if L > 0:
            span = max(span, 0.75 * L + 0.35 * L)
        self.ax_plane.set_xlim(cx - span, cx + span)
        self.ax_plane.set_ylim(cy - span, cy + span)
        self._zoomed = True
        self.canvas.draw_idle()

    # ------------------------------------------------------------- limits
    def fit_plane_limits(self, pad_frac: float = 0.18) -> None:
        """Подобрать границы плоскости так, чтобы всё содержимое влезло с запасом.

        Раньше границы считались по габаритам «микрофоны + источник» с
        коэффициентом 1.35 и минимумом 3 м. Этого не хватало: подписи
        микрофонов и метка источника выносятся НАРУЖУ от своих точек и
        упирались в рамку. Здесь границы берутся по фактическим ограничивающим
        боксам всех видимых артистов (включая текст), а затем расширяются на
        pad_frac — так запас есть всегда, независимо от геометрии.

        ВАЖНО: метка оценки (est_label) привязана к углу осей через
        transAxes и в этот пересчёт НЕ входит. Её бокс задан в координатах
        осей, а оси мы как раз и меняем — получалась положительная обратная
        связь: каждый пересчёт расширял кадр, метка «уезжала», кадр
        расширялся снова. Пределы росли неограниченно (до тысяч метров), а
        содержимое всё равно не помещалось. Метка позиционируется в углу
        осей отдельно, поэтому в подгонке не нуждается.
        """
        ax = self.ax_plane
        fig = self.fig
        # Границы артистов считаются в пикселях, поэтому нужен актуальный
        # рендер: иначе text.get_window_extent() вернёт устаревшие размеры.
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        except Exception:
            return

        items = [self.mic_scatter, self.src_scatter, self.est_scatter]
        items += list(self.mic_labels) + [self.src_label]
        # Сектор в подгонку НЕ входит: при отклонённом решении он занимает
        # почти весь круг, и кадр растягивался бы до размеров сектора, теряя
        # микрофоны и источник. Границы сектора учитываются отдельно, в
        # zoom_to_solution, куда пользователь попадает по кнопке.

        # Переводим пиксели в ДАННЫЕ и считаем габарит прямо в данных. Так
        # смена пределов не влияет на уже измеренные боксы (в пикселях они
        # бы «поплыли» вместе с осями) — итерация сходится за один проход.
        inv = ax.transData.inverted()
        x0 = y0 = np.inf
        x1 = y1 = -np.inf
        for a in items:
            try:
                if not a.get_visible():
                    continue
                bb = a.get_window_extent(renderer=renderer)
            except Exception:
                continue
            if not np.all(np.isfinite([bb.x0, bb.x1, bb.y0, bb.y1])):
                continue
            (dx0, dy0) = inv.transform((bb.x0, bb.y0))
            (dx1, dy1) = inv.transform((bb.x1, bb.y1))
            # Экстремальные выбросы (например, залитый сектор на всю
            # плоскость при отклонённом решении) не должны определять кадр.
            if not np.all(np.isfinite([dx0, dx1, dy0, dy1])):
                continue
            x0, x1 = min(x0, min(dx0, dx1)), max(x1, max(dx0, dx1))
            y0, y1 = min(y0, min(dy0, dy1)), max(y1, max(dy0, dy1))
        if not np.all(np.isfinite([x0, x1, y0, y1])):
            return
        if x1 <= x0 or y1 <= y0:
            x0, x1 = x0 - 0.5, x1 + 0.5
            y0, y1 = y0 - 0.5, y1 + 0.5

        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        half = max(x1 - x0, y1 - y0) / 2.0 * (1.0 + pad_frac)
        half = max(half, 1e-6)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)

    def _update_plane(self, p):
        sx, sy, L = p["sx"], p["sy"], p["L"]
        m = int(p.get("m", 4))
        self._last_L = float(L)
        # Смена числа микрофонов → пересоздать художников каналов.
        if m != self.n_mics:
            self._build_mics(m)
        mics = core.mic_positions(L, m)

        X, Y = self.grid
        Z = np.hypot(X[:-1, :-1] - sx, Y[:-1, :-1] - sy) / p["c"] * 1000.0
        self.delay_image.set_array(Z.ravel())

        self.mic_scatter.set_offsets(mics)
        for i, (mx, my) in enumerate(mics):
            # Подписи микрофонов выносятся наружу от центра решётки: раньше
            # они стояли точно на маркерах, перекрывая их и друг друга, а
            # периферийные ещё и ложились на вектор сектора.
            #
            # Центральный микрофон (M1 в круговой решётке) лежит ровно в
            # начале координат, поэтому «наружу» для него не определено:
            # раньше он попадал в ветку else и его подпись садилась точно на
            # маркер. Уводим её влево-вниз по диагонали.
            nrm = float(np.hypot(mx, my))
            k = 0.22 * max(L, 1e-6)
            if nrm > 1e-9:
                self.mic_labels[i].set_position((mx + k * mx / nrm,
                                                 my + k * my / nrm))
            else:
                self.mic_labels[i].set_position((-0.55 * k, -0.55 * k))

        self.src_scatter.set_offsets([(sx, sy)])
        # Подпись источника поднимаем над звездой: иначе она закрывает её,
        # а при совпадении с оценкой — ещё и метку сектора.
        span_y = max(abs(sy), L, 1e-6)
        self.src_label.set_position((sx, sy + 0.09 * span_y))
        # На больших координатах полный формат даёт 12 символов («19997.24»),
        # и подпись наезжает на решётку в центре. Округляем до целых метров,
        # но БЕЗ научной нотации: формат .3g давал «1.73e+04; 1e+04».
        big = max(abs(sx), abs(sy)) >= 1000.0
        if big:
            self.src_label.set_text(f"S ({sx:.0f}; {sy:.0f})")
        else:
            self.src_label.set_text(f"S ({sx:.2f}, {sy:.2f})")

        # Новые параметры → режим приближения сбрасывается, кадр снова
        # подбирается автоматически по всему содержимому.
        self._zoomed = False
        self.fit_plane_limits()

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
        "angle": fig.add_subplot(gs[2, 0:2]),
        "frames": fig.add_subplot(gs[2, 2]),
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

        # --- угловая функция P(theta) и сектор ---
        ax = a["angle"]
        self.ang_line = ax.plot([], [], lw=1.3, color=ACCENTS[0])[0]
        self.ang_true = ax.axvline(0.0, color="#f5c169", ls="--", lw=1.4)
        self.ang_est = ax.axvline(0.0, color="#58d68d", lw=1.6)
        self.ang_left = ax.axvline(0.0, color="#58d68d", ls=":", lw=1.2)
        self.ang_right = ax.axvline(0.0, color="#58d68d", ls=":", lw=1.2)
        self.ang_band = ax.axvspan(0.0, 1.0, color="#58d68d", alpha=0.16)
        self.ang_txt = ax.text(0.02, 0.95, "", transform=ax.transAxes,
                               color=FG, fontsize=8, va="top", zorder=9)
        ax.set_xlabel("угол, градусы")
        ax.set_ylabel("P, угловая функция")
        ax.set_title("Угловая функция и сектор уверенности")
        ax.set_xlim(0, 360)
        ax.legend([self.ang_line, self.ang_true, self.ang_est],
                  ["P(θ)", "истина", "оценка"],
                  loc="upper right", framealpha=0.3, facecolor=BG,
                  edgecolor=GRID, labelcolor=FG, fontsize=8)

    # ------------------------------------------------------------ update
    def update_all(self, analysis: dict, pair_index: int = 0,
                   solution: dict | None = None) -> None:
        """Обновить все панели по результату analyze_frame и решателя."""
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
        self._angle(solution)
        self.canvas.draw_idle()

    def _angle(self, solution: dict | None):
        """Панель угловой функции P(θ) и сектора уверенности.

        P(θ) получается сечением найденной пространственной функции по
        окружности радиуса найденной дальности: именно это сечение и
        определяет, насколько острым получился угол.
        """
        ax = self.axs["angle"]
        if not solution or solution.get("spectrum") is None:
            self.ang_line.set_data([], [])
            self.ang_txt.set_text("")
            self.canvas.draw_idle()
            return

        spec = solution["spectrum"]
        S = spec["S_norm"]
        X, Y = spec["X"], spec["Y"]
        R = np.hypot(X, Y)

        # Сечение по окружности радиуса найденной дальности.
        r = float(solution.get("range", 1.0))
        if not np.isfinite(r) or r <= 0:
            r = max(float(np.nanmax(R)) * 0.3, 1e-3)
        band = np.abs(R - r) <= spec["step"]
        if not np.any(band):
            self.ang_line.set_data([], [])
            self.canvas.draw_idle()
            return

        th = np.rad2deg(np.arctan2(Y[band], X[band])) % 360.0
        vals = S[band]
        order = np.argsort(th)
        th, vals = th[order], vals[order]

        self.ang_line.set_data(th, vals)

        ok = bool(solution.get("ok", False))
        theta = float(solution["theta_deg"])
        half = float(solution.get("half_width_deg", 0.0))
        col = "#58d68d" if ok else "#ff6b6b"

        self.ang_est.set_xdata([theta, theta])
        self.ang_est.set_color(col)
        self.ang_left.set_xdata([theta - half, theta - half])
        self.ang_right.set_xdata([theta + half, theta + half])
        self.ang_left.set_color(col)
        self.ang_right.set_color(col)
        self.ang_band.remove()
        self.ang_band = ax.axvspan(theta - half, theta + half,
                                   color=col, alpha=0.16, zorder=0)

        tt = solution.get("theta_true_deg", float("nan"))
        if np.isfinite(tt):
            self.ang_true.set_xdata([tt, tt])
            self.ang_true.set_visible(True)
        else:
            self.ang_true.set_visible(False)

        fin = vals[np.isfinite(vals)]
        if fin.size:
            ax.set_ylim(float(fin.min()) - 0.05 * float(np.ptp(fin) or 1.0),
                        float(fin.max()) + 0.15 * float(np.ptp(fin) or 1.0))

        if np.isfinite(tt):
            err = abs(((theta - tt) + 180.0) % 360.0 - 180.0)
            self.ang_txt.set_text(
                f"оценка {theta:.2f}°  сектор ±{half:.2f}°  "
                f"истина {tt:.2f}°  ошибка {err:.2f}°")
        else:
            self.ang_txt.set_text(f"оценка {theta:.2f}°  сектор ±{half:.2f}°")
        self.ang_txt.set_color(col)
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
