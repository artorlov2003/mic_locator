"""Точка входа: интерактивное приложение на PySide6 + matplotlib.

Запуск:  python -m micarray_sim.app [wav_path]

Графики встроены в окно (FigureCanvasQTAgg), панель управления слева.
График сигналов можно зумить и таскать через панель matplotlib (зим/пан).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QDoubleSpinBox, QPushButton, QLineEdit, QFileDialog,
    QGroupBox, QFrame, QSplitter, QComboBox, QTabWidget, QScrollArea,
)

from . import core, gcc, visualize

DEFAULT_C = core.SPEED_OF_SOUND
DEFAULT_L = 2.0
DEFAULT_SX = -2.0
DEFAULT_SY = 1.5
DEFAULT_N = 4096
SX_RANGE = 10.0
TEST_DUR = 0.5
TEST_SR = 44100


class FloatSliderRow(QWidget):
    """Подпись + QSlider + QDoubleSpinBox, синхронизированные. Излучает float."""

    valueChanged = Signal(float)

    def __init__(self, name: str, vmin: float, vmax: float, value: float,
                 decimals: int = 1, step: float | None = None, parent=None):
        super().__init__(parent)
        self._mul = 10 ** decimals
        self._value = float(value)
        if step is None:
            step = 1 / self._mul

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lab = QLabel(name)
        lab.setMinimumWidth(82)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(vmin * self._mul), int(vmax * self._mul))
        self.slider.setValue(int(round(self._value * self._mul)))

        self.spin = QDoubleSpinBox()
        self.spin.setRange(vmin, vmax)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setValue(self._value)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)

        lay.addWidget(lab)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)

    def _on_slider(self, v: int):
        self._set(float(v) / self._mul)

    def _on_spin(self, v: float):
        self._set(float(v))

    def _set(self, v: float):
        if abs(v - self._value) < 1e-9:
            return
        self._value = float(v)
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * self._mul)))
        self.slider.blockSignals(False)
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(self._value)

    def value(self) -> float:
        return self._value


class MainWindow(QMainWindow):
    def __init__(self, wav_path: str | None = None):
        super().__init__()
        self.setWindowTitle("Локализация звука решёткой микрофонов")
        self.resize(1360, 820)

        self.samples, self.sr, self.source_name = self._load_source(wav_path)
        self.views = visualize.make_canvas()
        self.views.canvas.setParent(self)
        self.gcc_views = visualize.make_gcc_canvas()
        self.gcc_views.canvas.setParent(self)
        self.analysis = None

        self._build_ui()
        self._connect_ui()

        self.params = {"sx": DEFAULT_SX, "sy": DEFAULT_SY,
                       "L": DEFAULT_L, "c": DEFAULT_C}
        self.refresh()

    # ------------------------------------------------------------- source
    @staticmethod
    def _load_source(path):
        if path and os.path.isfile(path):
            samples, sr = core.load_wav(path)
            name = os.path.basename(path)
        else:
            sr = TEST_SR
            samples = np.zeros(0, dtype=float)  # пусто: ничего не рисуем
            name = ""
            if path:
                print(f"[micarray_sim] wav не найден: {path!r} — сигнал не загружен",
                      file=sys.stderr)
        return samples, sr, name

    # ----------------------------------------------------------------- UI
    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)

        controls = self._build_controls()
        left = QFrame()
        left.setMinimumWidth(300)
        llay = QVBoxLayout(left)
        llay.addWidget(controls)
        llay.addStretch(1)

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.views.canvas, "Звук")

        # Вкладка GCC-PHAT прокручивается в ОБОИХ направлениях, а канвас
        # сохраняет фиксированный размер, поэтому панели не сжимаются.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.gcc_views.canvas)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tabs.addTab(scroll, "GCC-PHAT")
        rlay.addWidget(self.tabs, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([320, 1040])
        self.setCentralWidget(splitter)

        self.setStyleSheet(self._dark_css())

    def _build_controls(self) -> QWidget:
        box = QGroupBox("Параметры")
        lay = QVBoxLayout(box)
        lay.setSpacing(10)

        self.row_sx = FloatSliderRow("sx", -SX_RANGE, SX_RANGE, DEFAULT_SX, 1)
        self.row_sy = FloatSliderRow("sy", -SX_RANGE, SX_RANGE, DEFAULT_SY, 1)
        self.row_L = FloatSliderRow("L, м", 0.2, 12.0, DEFAULT_L, 1)
        self.row_c = FloatSliderRow("c, м/с", 100.0, 2000.0, DEFAULT_C, 0)

        lay.addLayout(self._group("Источник", [self.row_sx, self.row_sy]))
        lay.addLayout(self._group("Геометрия", [self.row_L]))
        lay.addLayout(self._group("Среда", [self.row_c]))

        # ---- GCC-PHAT: длина фрагмента n, выбор пары, таблица задержек ----
        g_phat = QGroupBox("GCC-PHAT")
        vp = QVBoxLayout(g_phat)

        self.slider_n = QSlider(Qt.Horizontal)
        self.slider_n.setRange(256, 16384)
        self.slider_n.setValue(DEFAULT_N)
        self.lbl_n = QLabel()
        self._sync_n_label()
        h_n = QHBoxLayout()
        h_n.addWidget(QLabel("n"))
        h_n.addWidget(self.slider_n, 1)
        h_n.addWidget(self.lbl_n)
        vp.addLayout(h_n)

        # Точка отсчёта внутри записи: сдвиг начала фрагмента в отсчётах.
        # 0 = начало совпадает с приходом волны на ближний микрофон.
        # Диапазон всегда неотрицательный, точные границы ставит
        # _update_start_range() по длине записи.
        self.slider_start = QSlider(Qt.Horizontal)
        self.slider_start.setRange(0, 4000)
        self.slider_start.setValue(0)
        self.lbl_start = QLabel()
        self._sync_start_label()
        h_s = QHBoxLayout()
        h_s.addWidget(QLabel("сдвиг"))
        h_s.addWidget(self.slider_start, 1)
        h_s.addWidget(self.lbl_start)
        vp.addLayout(h_s)
        self._update_start_range()

        h_pair = QHBoxLayout()
        h_pair.addWidget(QLabel("пара"))
        self.cmb_pair = QComboBox()
        self.cmb_pair.addItems(core.pair_labels())
        h_pair.addWidget(self.cmb_pair, 1)
        vp.addLayout(h_pair)

        self.lbl_table = QLabel("—")
        self.lbl_table.setFont(QFont("Consolas", 8))
        self.lbl_table.setWordWrap(False)
        vp.addWidget(self.lbl_table)

        lay.addWidget(g_phat)

        # wav
        g_wav = QGroupBox("WAV")
        vw = QVBoxLayout(g_wav)
        hw = QHBoxLayout()
        self.ed_path = QLineEdit(self.source_name)
        btn_browse = QPushButton("Обзор…")
        btn_browse.clicked.connect(self._browse)
        hw.addWidget(self.ed_path, 1)
        hw.addWidget(btn_browse)
        btn_load = QPushButton("Загрузить")
        btn_load.clicked.connect(self._load_from_ui)
        vw.addLayout(hw)
        vw.addWidget(btn_load)
        lay.addWidget(g_wav)

        # actions
        h_act = QHBoxLayout()
        btn_reset = QPushButton("Сброс зума")
        btn_reset.clicked.connect(self.reset_view)
        btn_rand = QPushButton("Случайный источник")
        btn_rand.clicked.connect(self._random_source)
        h_act.addWidget(btn_reset)
        h_act.addWidget(btn_rand)
        lay.addLayout(h_act)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        return box

    @staticmethod
    def _group(title: str, widgets: list) -> QVBoxLayout:
        g = QGroupBox(title)
        v = QVBoxLayout(g)
        v.setSpacing(6)
        for w in widgets:
            v.addWidget(w)
        outer = QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(g)
        return outer

    def _connect_ui(self):
        self.row_sx.valueChanged.connect(lambda _: self.refresh())
        self.row_sy.valueChanged.connect(lambda _: self.refresh())
        self.row_L.valueChanged.connect(lambda _: self.refresh())
        self.row_c.valueChanged.connect(lambda _: self.refresh())
        self.slider_n.valueChanged.connect(self._on_n_changed)
        self.slider_start.valueChanged.connect(self._on_start_changed)
        self.cmb_pair.currentIndexChanged.connect(lambda _: self._update_corr())

    def _sync_n_label(self):
        self.lbl_n.setText(str(self.slider_n.value()))

    def _sync_start_label(self):
        v = self.slider_start.value()
        self.lbl_start.setText(str(v))

    def _update_start_range(self):
        """Диапазон сдвига: 0 … (конец записи минус длина фрагмента).

        Отрицательные значения не нужны: ноль уже соответствует приходу
        волны на ближний микрофон, а сдвиг влево лишь добавлял бы ведущую
        тишину, ничего не меняя в оценке задержки.
        """
        if self.samples.size == 0:
            return
        try:
            dists = core.distances(self.row_sx.value(), self.row_sy.value(),
                                   self.row_L.value())
            taus = core.arrival_times(dists, self.row_c.value())
            start0 = max(0, int(np.floor(float(taus.min()) * self.sr)))
        except Exception:
            start0 = 0
        total = self.samples.size + int(np.ceil(
            float(self.samples.size) * 0.02))  # запас на добивку хвоста
        hi = max(0, total - start0 - self.slider_n.value())
        self.slider_start.blockSignals(True)
        self.slider_start.setRange(0, int(hi))
        self.slider_start.setValue(int(np.clip(self.slider_start.value(),
                                               0, max(hi, 0))))
        self.slider_start.blockSignals(False)
        self._sync_start_label()

    def _on_n_changed(self, _v):
        self._sync_n_label()
        self._update_start_range()
        self.refresh()

    def _on_start_changed(self, _v):
        self._sync_start_label()
        self.refresh()

    # ------------------------------------------------------------- actions
    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать WAV", "", "WAV (*.wav);;Все файлы (*.*)")
        if path:
            self.ed_path.setText(path)

    def _load_from_ui(self):
        p = self.ed_path.text().strip()
        if not p:
            self.lbl_status.setText("Путь пуст.")
            return
        try:
            self.samples, self.sr, self.source_name = self._load_source(p)
        except Exception as e:  # pragma: no cover
            self.lbl_status.setText(f"Не удалось загрузить {p!r}: {e}")
            return
        self.lbl_status.setText(f"Источник: {self.source_name}")
        self.refresh()

    def _random_source(self):
        import random
        sx = random.uniform(-SX_RANGE, SX_RANGE)
        sy = random.uniform(-SX_RANGE, SX_RANGE)
        self.row_sx._set(sx)
        self.row_sy._set(sy)
        self.refresh()

    def reset_view(self):
        self.views.reset_view()

    # ------------------------------------------------------------ refresh
    def refresh(self):
        self.params["sx"] = self.row_sx.value()
        self.params["sy"] = self.row_sy.value()
        self.params["L"] = self.row_L.value()
        self.params["c"] = self.row_c.value()

        dists = core.distances(self.params["sx"], self.params["sy"], self.params["L"])
        taus = core.arrival_times(dists, self.params["c"])
        max_tau = float(taus.max())
        signals = [
            core.shift_signal(self.samples, float(t), self.sr, max_tau)
            for t in taus
        ]
        self.views.update(self.params, signals, self.sr)

        # GCC-PHAT по одному фрагменту (только при загруженном сигнале)
        self.analysis = None
        if self.samples.size > 0:
            try:
                self.analysis = gcc.analyze_frame(
                    self.samples, self.sr,
                    self.params["sx"], self.params["sy"],
                    self.params["L"], self.params["c"],
                    self.slider_n.value(),
                    start_offset=self.slider_start.value(),
                )
            except Exception as e:
                self.lbl_table.setText(f"GCC-PHAT: {e}")
                self.views.set_corr_pair(None)
                return
            # Показать на обзоре, какой фрагмент ушёл в GCC-PHAT.
            self.views.set_frame_span(self.analysis["start"],
                                      self.analysis["n"], self.sr)
            self._update_table()
        else:
            self.lbl_table.setText("нет данных")
            self.gcc_views.update_all(None)

    def _update_table(self):
        """Таблица 6 задержек рядом с истинными + строка проверок."""
        res = self.analysis
        if res is None:
            self.lbl_table.setText("—")
            return
        lines = [
            f"n={res['n']}  nfft={res['nfft']}",
            f"отсчёт [{res['start']}..{res['start']+res['n']-1}]  "
            f"сдвиг={res['start_offset']:+d}",
            f"{'пара':<7}{'истина':>9}{'предел':>7}{'найдено':>9}{'ошиб':>7}",
            "-" * 41,
        ]
        worst = 0.0
        for r in res["pairs"]:
            err = r["lag_fine"] - r["lag_true"]
            worst = max(worst, abs(err))
            lines.append(
                f"{r['label']:<7}{r['lag_true']:>9.2f}{r['max_lag']:>7}"
                f"{r['lag_fine']:>9.2f}{err:>+7.2f}"
            )
        tr = gcc.check_transitivity(res["pairs"])
        ok_tr = all(t["ok"] for t in tr)
        max_tr = max(abs(t["diff"]) for t in tr) if tr else 0.0
        lines.append("-" * 41)
        lines.append(f"худшая ошибка: {worst:.2f} отс ({worst / res['sr'] * 1e6:.1f} мкс)")
        lines.append(f"транзитивность: {'OK' if ok_tr else 'FAIL'} (макс {max_tr:.2f})")
        self.lbl_table.setText("\n".join(lines))
        self._update_corr()

    def _update_corr(self):
        """Показать корреляцию выбранной пары на обеих вкладках."""
        if not self.analysis:
            return
        idx = self.cmb_pair.currentIndex()
        pairs = self.analysis["pairs"]
        if 0 <= idx < len(pairs):
            self.views.set_corr_pair(pairs[idx])
            self.gcc_views.update_all(self.analysis, idx)

    @staticmethod
    def _dark_css() -> str:
        return """
        QWidget { background-color: #16181d; color: #e8e8e8; font-size: 12px; }
        QGroupBox { border: 1px solid #3a3f4b; border-radius: 6px;
                    margin-top: 10px; padding-top: 6px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px;
                           color: #9aa3b2; }
        QSlider::groove:horizontal { height: 6px; background: #343a46;
                                     border-radius: 3px; }
        QSlider::handle:horizontal { width: 15px; height: 15px; margin: -5px 0;
                                     background: #4c8bf5; border-radius: 7px; }
        QDoubleSpinBox, QLineEdit { background: #21242b; border: 1px solid #3a3f4b;
                                    border-radius: 4px; padding: 2px 6px; }
        QPushButton { background: #21242b; border: 1px solid #4c8bf5;
                      border-radius: 4px; padding: 4px 10px; }
        QPushButton:hover { background: #2a2f3a; }
        QPushButton:pressed { background: #3a3f4b; }
        QSplitter::handle { background: #3a3f4b; }
        QTabWidget::pane { border: 1px solid #3a3f4b; border-radius: 4px; }
        QTabBar::tab { background: #21242b; color: #9aa3b2;
                       padding: 6px 16px; margin-right: 2px;
                       border: 1px solid #3a3f4b; border-bottom: none;
                       border-top-left-radius: 4px;
                       border-top-right-radius: 4px; }
        QTabBar::tab:selected { background: #2a2f3a; color: #e8e8e8;
                                border-bottom: 2px solid #4c8bf5; }
        QTabBar::tab:hover { background: #2a2f3a; }
        """


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Симулятор локализации звука решёткой микрофонов")
    parser.add_argument("wav", nargs="?", default=None, help="путь к wav (опционально)")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    win = MainWindow(args.wav)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())