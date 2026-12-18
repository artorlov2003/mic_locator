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

from PySide6.QtCore import Qt, Signal, QLocale
from PySide6.QtGui import QFont, QDoubleValidator
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSlider, QPushButton, QLineEdit, QFileDialog,
    QGroupBox, QFrame, QSplitter, QComboBox, QTabWidget, QScrollArea,
    QSizePolicy,
)

from . import core, gcc, solve, visualize, noise, prepare

DEFAULT_C = core.SPEED_OF_SOUND
DEFAULT_L = 2.0
DEFAULT_M = 4
DEFAULT_SX = -2.0
DEFAULT_SY = 1.5
DEFAULT_N = 4096
DEFAULT_FRAMES = 5
TEST_DUR = 0.5
TEST_SR = 44100

# Высота одной строки управления. Фиксируем её, чтобы панель считала свою
# высоту по содержимому и не «прыгала» при перерисовке.
ROW_H = 26
LABEL_W = 84

# Верхняя граница числа микрофонов. Ограничение не физическое, а защитное:
# число пар растёт как M(M−1)/2 (при M=10 это 45 пар), и каждый пересчёт
# становится заметно тяжелее — оцениватель и построение каналов линейны по
# числу пар, а решатель — ещё и по узлам сетки.
MAX_MICS = 10


class FlexibleDoubleValidator(QDoubleValidator):
    """QDoubleValidator, принимающий И точку, И запятую как разделитель.

    Штатный валидатор привязан к локали и признаёт только один разделитель.
    Для геометрии это неудобно: в формулах пишут точку, а набирают на
    русской раскладке запятую. Здесь перед проверкой запятая подменяется
    точкой, а результат переводится в C-локаль.
    """

    def validate(self, text: str, pos: int):
        return super().validate(text.replace(",", "."), pos)

    def fixup(self, text: str) -> str:
        return text.replace(",", ".")


class NumberField(QWidget):
    """Подпись + поле ввода числа без ограничений диапазона.

    Раньше геометрия задавалась слайдером, и это мешало: диапазон слайдера
    (например 0.2…12 м для базы) молча обрезал значения, а «случайный
    источник» не мог выйти за ±10 м. Здесь диапазон не ограничен — значение
    проверяется только на корректность числа и на физическую осмысленность
    (нулевая база или неположительный c отбраковываются уже в расчёте).
    """

    valueChanged = Signal(float)

    def __init__(self, name: str, value: float, decimals: int = 3,
                 minimum: float | None = None, suffix: str = "", parent=None):
        super().__init__(parent)
        self._value = float(value)
        self._decimals = decimals
        self._minimum = minimum

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.setAlignment(Qt.AlignVCenter)
        self.setFixedHeight(ROW_H)

        lab = QLabel(name)
        lab.setMinimumWidth(LABEL_W)
        lab.setFixedHeight(ROW_H)

        self.edit = QLineEdit(self._fmt(self._value))
        self.edit.setFixedHeight(ROW_H)
        self.edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # QDoubleValidator по умолчанию следует ЛОКАЛИ и считает разделителем
        # запятую: строки «1.5» и «-1.5» он помечал как Invalid, и точка при
        # вводе просто не набиралась. Переводим валидатор в C-локаль, чтобы
        # принималась точка — как и принято в формулах; запятую тоже
        # поддерживаем, подменяя её в _on_edit.
        v = FlexibleDoubleValidator(-1e12, 1e12, decimals, self)
        v.setNotation(QDoubleValidator.StandardNotation)
        v.setLocale(QLocale.c())
        self.edit.setValidator(v)
        self.edit.editingFinished.connect(self._on_edit)
        self.edit.returnPressed.connect(self._on_edit)

        lay.addWidget(lab)
        lay.addWidget(self.edit, 1)
        if suffix:
            sfx = QLabel(suffix)
            sfx.setFixedHeight(ROW_H)
            lay.addWidget(sfx)

    def _fmt(self, v: float) -> str:
        """Формат без потери смысла: мелкие значения не округляются в «0».

        Раньше 0.0001 при трёх знаках превращалось в «0.000» → «0», и поле
        показывало ноль, хотя внутри лежало ненулевое число. Если при
        заданной точности значение теряется, добавляем значащие цифры.
        """
        s = f"{v:.{self._decimals}f}"
        if float(s or 0.0) == 0.0 and v != 0.0:
            s = f"{v:.12g}"
        elif "." in s:
            # Убираем хвостовые нули: «2.000» читается хуже, чем «2».
            s = s.rstrip("0").rstrip(".")
        return s or "0"

    def _on_edit(self):
        txt = self.edit.text().strip().replace(",", ".")
        try:
            v = float(txt)
        except ValueError:
            self.edit.setText(self._fmt(self._value))  # откат к последнему верному
            return
        if self._minimum is not None and v < self._minimum:
            v = self._minimum
        self._set(v)

    def _set(self, v: float):
        v = float(v)
        if abs(v - self._value) < 1e-12:
            self.edit.setText(self._fmt(v))
            return
        self._value = v
        self.edit.setText(self._fmt(v))
        self.valueChanged.emit(self._value)

    def set_value(self, v: float):
        """Программно установить значение (используется «Случайный источник»)."""
        self._set(v)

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
        self.noise_info = None
        self.denoise_info = None
        self.denoise_settings_obj = None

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

        # Левая панель: содержимое внутри QScrollArea. Своя высота панели
        # фиксирована по содержимому (setWidgetResizable(True) + отсутствие
        # растяжки), а если содержимое выше окна — появляется вертикальный
        # скролл. Раньше панель растягивалась вместе с окном, и на невысоком
        # экране нижние группы (WAV, кнопки) просто уезжали за границу.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(340)
        controls = self._build_controls()
        scroll.setWidget(controls)

        left = QFrame()
        llay = QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.addWidget(scroll)

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.views.canvas, "Звук")

        # Вкладка GCC-PHAT прокручивается в ОБОИХ направлениях, а канвас
        # сохраняет фиксированный размер, поэтому панели не сжимаются.
        gscroll = QScrollArea()
        gscroll.setWidgetResizable(True)
        gscroll.setWidget(self.gcc_views.canvas)
        gscroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        gscroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tabs.addTab(gscroll, "GCC-PHAT")
        rlay.addWidget(self.tabs, 1)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1000])
        self.setCentralWidget(splitter)

        self.setStyleSheet(self._dark_css())

    def _build_controls(self) -> QWidget:
        box = QGroupBox("Параметры")
        lay = QVBoxLayout(box)
        lay.setSpacing(10)

        # Геометрия задаётся ПОЛЯМИ, а не слайдерами: диапазон не ограничен,
        # можно ввести любую базу и любые координаты источника.
        self.row_sx = NumberField("sx, м", DEFAULT_SX, 3)
        self.row_sy = NumberField("sy, м", DEFAULT_SY, 3)
        # L — ДИАМЕТР окружности, на которой стоят микрофоны M2..M_m;
        # M1 всегда в центре. Это и есть «размер решётки».
        self.row_L = NumberField("диаметр, м", DEFAULT_L, 3, minimum=1e-4)
        self.row_c = NumberField("c, м/с", DEFAULT_C, 2, minimum=1e-3)

        # Число микрофонов — целое от 1 до MAX_MICS. Слайдер здесь удобнее
        # поля: значение всегда целое и малое, а перетаскивание сразу
        # показывает, как меняется число пар и картинка.
        h_mics = QHBoxLayout()
        self.lbl_mics_name = QLabel("микрофонов")
        self.lbl_mics_name.setFixedWidth(LABEL_W)
        self.slider_mics = QSlider(Qt.Horizontal)
        self.slider_mics.setRange(1, MAX_MICS)
        self.slider_mics.setValue(DEFAULT_M)
        self.lbl_mics = QLabel()
        self.lbl_mics.setFixedWidth(72)
        h_mics.addWidget(self.lbl_mics_name)
        h_mics.addWidget(self.slider_mics, 1)
        h_mics.addWidget(self.lbl_mics)
        self._sync_mics_label()

        lay.addLayout(self._group("Источник", [self.row_sx, self.row_sy]))
        lay.addLayout(self._group("Геометрия",
                                  [self.row_L, self._wrap(h_mics)]))
        lay.addLayout(self._group("Среда", [self.row_c]))

        # ---- Шум на микрофонах ----
        # Независимый процесс в каждом канале (см. noise.py). Амплитуда
        # задаётся через SNR, а не напрямую: абсолютная амплитуда шума сама
        # по себе ничего не значит, важен её масштаб относительно сигнала.
        g_noise = QGroupBox("Шум на микрофонах")
        vn = QVBoxLayout(g_noise)

        h_nk = QHBoxLayout()
        self.lbl_noise_name = QLabel("тип")
        self.lbl_noise_name.setFixedWidth(LABEL_W)
        self.cmb_noise = QComboBox()
        for key, label in noise.NOISE_KINDS:
            self.cmb_noise.addItem(label, key)
        self.cmb_noise.setCurrentIndex(0)          # «без шума»
        h_nk.addWidget(self.lbl_noise_name)
        h_nk.addWidget(self.cmb_noise, 1)
        vn.addLayout(h_nk)

        h_snr = QHBoxLayout()
        self.lbl_snr_name = QLabel("SNR, дБ")
        self.lbl_snr_name.setFixedWidth(LABEL_W)
        self.slider_snr = QSlider(Qt.Horizontal)
        # −20…40 дБ: от «шум сильнее сигнала в 10 раз» до практически
        # чистого сигнала. Шаг 1 дБ, значение читается справа от ползунка.
        self.slider_snr.setRange(-20, 40)
        self.slider_snr.setValue(20)
        self.lbl_snr_val = QLabel()
        self.lbl_snr_val.setFixedWidth(52)
        h_snr.addWidget(self.lbl_snr_name)
        h_snr.addWidget(self.slider_snr, 1)
        h_snr.addWidget(self.lbl_snr_val)
        vn.addLayout(h_snr)

        # Реализация шума фиксируется seed-ом: при одном и том же seed
        # сравнение параметров (окно, кадры, размер решётки) идёт на ОДНОМ
        # И ТОМ ЖЕ шуме, иначе разброс результата не отличить от смены шума.
        self.row_seed = NumberField("seed", 3, 0, minimum=0)
        vn.addWidget(self.row_seed)

        self.lbl_noise = QLabel("—")
        self.lbl_noise.setFont(QFont("Consolas", 8))
        self.lbl_noise.setWordWrap(True)
        vn.addWidget(self.lbl_noise)

        lay.addWidget(g_noise)

        # ---- Шумоподавление (acoustic_preprocess) ----
        # Отдельная группа, потому что это ВТОРОЙ, независимый этап: сначала
        # на каналы накладывается шум (модель наблюдения), потом из записи
        # пытаются этот шум убрать. Смешивать их в одну группу нельзя —
        # пользователь должен видеть, что это разные вещи: «шум» ухудшает
        # данные для проверки устойчивости, «шумоподавление» пытается
        # улучшить уже имеющиеся.
        g_den = QGroupBox("Шумоподавление")
        vd = QVBoxLayout(g_den)

        h_dm = QHBoxLayout()
        self.lbl_den_name = QLabel("режим")
        self.lbl_den_name.setFixedWidth(LABEL_W)
        self.cmb_denoise = QComboBox()
        for key, label in prepare.DENOISE_MODES:
            self.cmb_denoise.addItem(label, key)
        self.cmb_denoise.setCurrentIndex(0)        # «выключено»
        h_dm.addWidget(self.lbl_den_name)
        h_dm.addWidget(self.cmb_denoise, 1)
        vd.addLayout(h_dm)

        self.row_low = NumberField("низ, Гц", prepare.DEFAULT_LOW_HZ, 1,
                                   minimum=1.0)
        self.row_high = NumberField("верх, Гц", prepare.DEFAULT_HIGH_HZ, 1,
                                    minimum=1.0)
        vd.addWidget(self.row_low)
        vd.addWidget(self.row_high)

        self.lbl_denoise = QLabel("—")
        self.lbl_denoise.setFont(QFont("Consolas", 8))
        self.lbl_denoise.setWordWrap(True)
        vd.addWidget(self.lbl_denoise)

        if not prepare.AC_PREPROCESS_AVAILABLE:
            # Пакет необязателен (нужен scipy). Если его нет, честно пишем
            # это в интерфейсе и гасим управление, вместо того чтобы
            # оставлять рабочие на вид органы, ни на что не влияющие.
            self.lbl_denoise.setText(
                "пакет acoustic_preprocess недоступен")
            self.cmb_denoise.setEnabled(False)

        lay.addWidget(g_den)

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
        self.cmb_pair.addItems(core.pair_labels(DEFAULT_M))
        h_pair.addWidget(self.cmb_pair, 1)
        vp.addLayout(h_pair)

        self.lbl_table = QLabel("—")
        self.lbl_table.setFont(QFont("Consolas", 8))
        self.lbl_table.setWordWrap(False)
        vp.addWidget(self.lbl_table)

        lay.addWidget(g_phat)

        # ---- Решатель: параметры оценки угла и сектора ----
        g_solve = QGroupBox("Решатель (угол и сектор)")
        vs = QVBoxLayout(g_solve)

        h_f = QHBoxLayout()
        h_f.addWidget(QLabel("кадров"))
        self.slider_frames = QSlider(Qt.Horizontal)
        self.slider_frames.setRange(1, 15)
        self.slider_frames.setValue(DEFAULT_FRAMES)
        self.lbl_frames = QLabel()
        h_f.addWidget(self.slider_frames, 1)
        h_f.addWidget(self.lbl_frames)
        vs.addLayout(h_f)

        h_sect = QHBoxLayout()
        h_sect.addWidget(QLabel("макс. сектор"))
        self.slider_sector = QSlider(Qt.Horizontal)
        self.slider_sector.setRange(5, 180)
        self.slider_sector.setValue(60)
        self.lbl_sector = QLabel()
        h_sect.addWidget(self.slider_sector, 1)
        h_sect.addWidget(self.lbl_sector)
        vs.addLayout(h_sect)

        h_coh = QHBoxLayout()
        h_coh.addWidget(QLabel("мин. когер."))
        self.slider_coh = QSlider(Qt.Horizontal)
        self.slider_coh.setRange(0, 100)
        self.slider_coh.setValue(15)
        self.lbl_coh = QLabel()
        h_coh.addWidget(self.slider_coh, 1)
        h_coh.addWidget(self.lbl_coh)
        vs.addLayout(h_coh)

        # Модель выбирает оператор, а НЕ истинная позиция источника.
        # В демонстрационной сцене (-2, 1.5) м база сопоставима с дальностью,
        # поэтому по умолчанию используем точную модель конечной дальности.
        # Для удалённого источника можно явно включить плоскую волну.
        hz = QHBoxLayout()
        hz.addWidget(QLabel("модель"))
        self.cmb_zone = QComboBox()
        self.cmb_zone.addItem("ближняя зона (точные расстояния)", False)
        self.cmb_zone.addItem("дальняя зона (плоская волна)", True)
        self.cmb_zone.setCurrentIndex(0)
        hz.addWidget(self.cmb_zone, 1)
        vs.addLayout(hz)

        self.lbl_solution = QLabel("—")
        self.lbl_solution.setFont(QFont("Consolas", 8))
        self.lbl_solution.setWordWrap(True)
        vs.addWidget(self.lbl_solution)

        lay.addWidget(g_solve)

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

        btn_zoom_sol = QPushButton("Приблизить к оценке (сектор)")
        btn_zoom_sol.clicked.connect(self._zoom_to_solution)
        lay.addWidget(btn_zoom_sol)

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

    @staticmethod
    def _wrap(layout: QHBoxLayout) -> QWidget:
        """Обернуть готовый QHBoxLayout в виджет — _group принимает виджеты."""
        w = QWidget()
        w.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return w

    def _connect_ui(self):
        self.row_sx.valueChanged.connect(lambda _: self.refresh())
        self.row_sy.valueChanged.connect(lambda _: self.refresh())
        self.row_L.valueChanged.connect(lambda _: self.refresh())
        self.row_c.valueChanged.connect(lambda _: self.refresh())
        self.slider_mics.valueChanged.connect(self._on_mics_changed)
        self.slider_n.valueChanged.connect(self._on_n_changed)
        self.slider_start.valueChanged.connect(self._on_start_changed)
        self.cmb_pair.currentIndexChanged.connect(lambda _: self._update_corr())
        self.slider_frames.valueChanged.connect(self._on_solver_changed)
        self.slider_sector.valueChanged.connect(self._on_solver_changed)
        self.slider_coh.valueChanged.connect(self._on_solver_changed)
        self.cmb_zone.currentIndexChanged.connect(self._on_solver_changed)
        self._sync_solver_labels()

        # Шум: тип и SNR меняют каналы, значит влияют и на GCC-PHAT, и на
        # решатель — поэтому refresh(). seed тоже: смена реализации шума при
        # том же SNR даёт другой результат, и это надо видеть сразу.
        self.cmb_noise.currentIndexChanged.connect(self._on_noise_changed)
        self.slider_snr.valueChanged.connect(self._on_noise_changed)
        self.row_seed.valueChanged.connect(self._on_noise_changed)
        self._sync_noise_labels()

        # Шумоподавление меняет те же каналы, что уходят и в отрисовку, и в
        # GCC-PHAT, и в решатель, поэтому любое изменение — refresh().
        self.cmb_denoise.currentIndexChanged.connect(self._on_denoise_changed)
        self.row_low.valueChanged.connect(self._on_denoise_changed)
        self.row_high.valueChanged.connect(self._on_denoise_changed)
        self._sync_denoise_labels()

    # --------------------------------------------------------------- шум
    def noise_kind(self) -> str:
        """Ключ выбранной модели шума ("none", "white", ...)."""
        return self.cmb_noise.currentData() or "none"

    def noise_params(self) -> dict:
        return {
            "noise_kind": self.noise_kind(),
            "snr_db": float(self.slider_snr.value()),
            "noise_seed": int(self.row_seed.value()),
        }

    def _sync_noise_labels(self):
        v = self.slider_snr.value()
        self.lbl_snr_val.setText(f"{v} дБ")
        # При «без шума» ползунок SNR ни на что не влияет — гасим, чтобы это
        # было видно, а не выяснялось по неизменному результату.
        on = self.noise_kind() != "none"
        self.slider_snr.setEnabled(on)
        self.row_seed.setEnabled(on)

    def _update_noise(self):
        """Сводка по шуму: заданный и измеренный SNR, σ.

        Измеренный SNR печатаем рядом с заданным намеренно. Их расхождение —
        не мелочь: σ нормируется по мощности полезного участка сигнала, а
        фильтр шума (например «ветер») убирает часть его мощности, поэтому
        фактический SNR может отличаться на десятые доли дБ. Если расхождение
        больше — значит сигнал в кадре тише, чем в среднем по записи.
        """
        info = getattr(self, "noise_info", None)
        if not info or not info.get("enabled"):
            self.lbl_noise.setText("шум выключен — каналы идеально когерентны")
            return
        self.lbl_noise.setText(
            f"{info['kind_label']}\n"
            f"SNR зад. {info['snr_target_db']:.0f} дБ, "
            f"изм. {info['snr_db']:.2f} дБ\n"
            f"σ = {info['sigma']:.5f}"
        )

    def _on_noise_changed(self, _v=None):
        self._sync_noise_labels()
        self.refresh()

    # ------------------------------------------------------ шумоподавление
    def denoise_mode(self) -> str:
        """Ключ выбранного режима ("off", "band", "spec", "all")."""
        return self.cmb_denoise.currentData() or "off"

    def denoise_settings(self) -> prepare.DenoiseSettings:
        """Собрать параметры фильтрации из органов управления."""
        return prepare.DenoiseSettings(
            mode=self.denoise_mode(),
            low_hz=float(self.row_low.value()),
            high_hz=float(self.row_high.value()),
        )

    def _sync_denoise_labels(self):
        """Погасить полосу, когда она ни на что не влияет.

        При «выключено» границы частот не используются вовсе. Активные на вид
        поля создавали бы ложное впечатление, что настройка действует.
        """
        on = self.denoise_mode() != "off" and prepare.AC_PREPROCESS_AVAILABLE
        self.row_low.setEnabled(on)
        self.row_high.setEnabled(on)

    def _update_denoise(self):
        """Сводка по фильтрации: применена ли, в какой полосе и с каким итогом."""
        info = getattr(self, "denoise_info", None)
        if not info:
            self.lbl_denoise.setText("—")
            return
        if not info.get("ok", True):
            self.lbl_denoise.setText(f"не применено: {info.get('reason')}")
            return
        if not info.get("applied"):
            self.lbl_denoise.setText(info.get("reason") or "выключено")
            return
        lines = [f"{info.get('mode_label')}: {info.get('band')}"]
        if "gain_db" in info:
            lines.append(f"изменение RMS {info['gain_db']:+.2f} дБ")
        if info.get("reference_used"):
            lines.append("эталон шума: синтетический")
        if info.get("warnings"):
            lines.append(f"предупреждений: {len(info['warnings'])}")
        self.lbl_denoise.setText("\n".join(lines))

    def _on_denoise_changed(self, _v=None):
        self._sync_denoise_labels()
        self.refresh()

    def _sync_solver_labels(self):
        self.lbl_frames.setText(str(self.slider_frames.value()))
        self.lbl_sector.setText(f"{self.slider_sector.value()}°")
        self.lbl_coh.setText(f"{self.slider_coh.value() / 100.0:.2f}")

    def _on_solver_changed(self, _v=None):
        self._sync_solver_labels()
        self.refresh()

    def _sync_n_label(self):
        self.lbl_n.setText(str(self.slider_n.value()))

    # ------------------------------------------------------- число микрофонов
    def mic_count(self) -> int:
        """Текущее число микрофонов."""
        return int(self.slider_mics.value())

    def _sync_mics_label(self):
        """Подпись у ползунка: число микрофонов и следующее из него число пар."""
        m = self.mic_count()
        n_pairs = len(core.pairs(m))
        self.lbl_mics.setText(f"{m}  ({n_pairs} пар)")

    def _on_mics_changed(self, _v=None):
        """Смена числа микрофонов: перестроить список пар и пересчитать.

        Список пар пересобирается обязательно: cmb_pair адресуется ИНДЕКСОМ,
        и без пересборки выбранная пара указывала бы на другую пару (или
        вышла бы за границы списка при уменьшении M).
        """
        self._sync_mics_label()
        self._rebuild_pair_combo()
        self.refresh()

    def _rebuild_pair_combo(self):
        """Пересобрать выпадающий список пар под текущее M, сохранив выбор."""
        m = self.mic_count()
        want = self.cmb_pair.currentIndex()
        self.cmb_pair.blockSignals(True)
        self.cmb_pair.clear()
        self.cmb_pair.addItems(core.pair_labels(m))
        n = self.cmb_pair.count()
        if n:
            self.cmb_pair.setCurrentIndex(min(max(want, 0), n - 1))
        self.cmb_pair.blockSignals(False)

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
                                   self.row_L.value(), self.mic_count())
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
        """Случайный источник вокруг начала координат.

        Размах привязан к текущей базе L (примерно ±4 базы), а не к жёсткой
        константе: при большой решётке источник иначе всегда оказывался бы
        внутри апертуры, где плосковолновая модель заведомо неприменима.
        """
        import random
        scale = max(4.0 * self.row_L.value(), 1.0)
        sx = random.uniform(-scale, scale)
        sy = random.uniform(-scale, scale)
        self.row_sx.set_value(sx)
        self.row_sy.set_value(sy)
        self.refresh()

    def reset_view(self):
        self.views.reset_view()

    def _zoom_to_solution(self):
        """Приблизить плоскость к найденной оценке, чтобы увидеть сектор."""
        if self.solution is None:
            self.lbl_status.setText("Сначала нужна оценка (загрузите WAV).")
            return
        self.views.zoom_to_solution(self.solution)

    # ------------------------------------------------------------ refresh
    def refresh(self):
        self.params["sx"] = self.row_sx.value()
        self.params["sy"] = self.row_sy.value()
        self.params["L"] = self.row_L.value()
        self.params["c"] = self.row_c.value()
        self.params["m"] = self.mic_count()

        m = self.params["m"]
        dists = core.distances(self.params["sx"], self.params["sy"],
                               self.params["L"], m)
        taus = core.arrival_times(dists, self.params["c"])
        nz = self.noise_params()
        # ЕДИНАЯ точка подготовки каналов: шум + шумоподавление. Тот же самый
        # prepare_channels вызывается внутри analyze_frame/analyze_multiframe,
        # поэтому на экране и в расчёте гарантированно один и тот же сигнал.
        # Раньше здесь был прямой вызов gcc.build_channels, и после
        # подключения фильтрации экран показывал бы неотфильтрованный звук,
        # тогда как TDOA считался бы по отфильтрованному.
        self.denoise_settings_obj = self.denoise_settings()
        prep = prepare.prepare_channels(
            self.samples, self.sr, taus,
            nz["noise_kind"], nz["snr_db"], nz["noise_seed"],
            denoise=self.denoise_settings_obj)
        signals = prep.channels
        self.noise_info = prep.noise_info
        self.denoise_info = prep.denoise_info
        self._update_noise()
        self._update_denoise()
        self.views.update(self.params, signals, self.sr)

        # GCC-PHAT по одному фрагменту (только при загруженном сигнале)
        self.analysis = None
        self.solution = None
        self.multiframe = None
        if self.samples.size > 0:
            try:
                self.analysis = gcc.analyze_frame(
                    self.samples, self.sr,
                    self.params["sx"], self.params["sy"],
                    self.params["L"], self.params["c"],
                    self.slider_n.value(),
                    start_offset=self.slider_start.value(),
                    noise_kind=nz["noise_kind"], snr_db=nz["snr_db"],
                    noise_seed=nz["noise_seed"], m=m,
                    denoise=self.denoise_settings_obj,
                )
            except Exception as e:
                self.lbl_table.setText(f"GCC-PHAT: {e}")
                self.views.set_corr_pair(None)
                return
            # Показать на обзоре, какой фрагмент ушёл в GCC-PHAT.
            self.views.set_frame_span(self.analysis["start"],
                                      self.analysis["n"], self.sr)
            self._update_table()

            # --- решатель: угол, дальность, сектор ---
            try:
                self.multiframe = gcc.analyze_multiframe(
                    self.samples, self.sr,
                    self.params["sx"], self.params["sy"],
                    self.params["L"], self.params["c"],
                    self.slider_n.value(),
                    n_frames=self.slider_frames.value(),
                    start_offset=self.slider_start.value(),
                    noise_kind=nz["noise_kind"], snr_db=nz["snr_db"],
                    noise_seed=nz["noise_seed"], m=m,
                    denoise=self.denoise_settings_obj,
                )
            except Exception:
                self.multiframe = None
            try:
                self.solution = solve.solve_from_analysis(
                    self.analysis, self.sr, self.params["c"],
                    theta_true_deg=self._true_bearing(),
                    multiframe=self.multiframe,
                    max_sector_deg=float(self.slider_sector.value()),
                    min_coh_frac=self.slider_coh.value() / 100.0,
                    far_field=bool(self.cmb_zone.currentData()),
                )
            except Exception as e:
                self.solution = None
                self.lbl_solution.setText(f"Решатель: {e}")
            self._update_solution()
            self.gcc_views.update_all(
                self.analysis, self.cmb_pair.currentIndex(), self.solution)
            self.views.update_solution(self.solution)
        else:
            self.lbl_table.setText("нет данных")
            self.lbl_solution.setText("нет данных")
            self.gcc_views.update_all(None)
            self.views.update_solution(None)

    def _true_bearing(self) -> float:
        """Истинный азимут источника по заданным координатам (для проверки)."""
        sx, sy = self.params["sx"], self.params["sy"]
        return float(np.rad2deg(np.arctan2(sy, sx)) % 360.0)

    def _update_solution(self):
        """Сводка по решателю в боковой панели."""
        sol = self.solution
        if sol is None:
            self.lbl_solution.setText("—")
            return
        if not sol.get("ok", False):
            # Не выдаём численный максимум за измеренное направление.
            self.lbl_solution.setText(
                "СТАТУС: направление не определено\n"
                + str(sol.get("reason") or "недостоверные данные"))
            return
        conf = sol.get("confidence") or {}
        lines = ["СТАТУС: оценка принята"]
        lines.append(f"азимут {sol['theta_deg']:>8.2f}°")
        # Дальность в плосковолновой модели отсутствует в постановке —
        # её не «не удалось измерить», её там нет вообще. Показываем это
        # явно, чтобы пустое место не читалось как сбой.
        if sol.get("far_field"):
            lines.append("дальн. не оценивается (плоская волна)")
        elif not sol.get("range_observable", True):
            dr = sol.get("range_resolution", float("nan"))
            # Формулировка намеренно про ФИЗИКУ, а не про размер сетки:
            # дальность не наблюдается потому, что фронт на таком удалении
            # неотличим от плоского, а не потому, что «не хватило области
            # поиска». Числа (>11 м) — это край сетки, и они не измерение.
            if np.isfinite(dr) and dr > 0:
                lines.append(f"дальн. не изм. (решётка < {sol.get('search_extent', 0):.0f} м)")
            else:
                lines.append("дальн. не измеряется")
        elif np.isfinite(sol.get("range", np.nan)):
            lines.append(f"дальн. {sol['range']:>8.2f} м")
        lines.append(f"сектор ±{sol['half_width_deg']:.2f}° "
                     f"(ширина {sol['width_deg']:.2f}°)")
        lines.append(f"  разреш. {sol['width_main_deg']:.2f}°  "
                     f"разброс {sol['width_conf_deg']:.2f}°")
        if conf:
            lines.append(f"когер. {conf.get('coherence_frac', 0):.2f}   "
                         f"кадров {conf.get('n_frames_used', 0)}")
        # tone_dominance = None, когда пар нет вовсе (M = 1): тогда тон
        # измерить не по чему. Раньше это роняло форматирование строки с
        # TypeError — на M = 1 панель результата переставала обновляться.
        tone = sol.get("tone_dominance")
        lines.append(f"тон    {tone:.2f}" if tone is not None else "тон    —")
        if np.isfinite(sol.get("theta_true_deg", np.nan)):
            d = abs(((sol["theta_deg"] - sol["theta_true_deg"]) + 180.0)
                    % 360.0 - 180.0)
            lines.append(f"истина {sol['theta_true_deg']:>8.2f}°  ошибка {d:.2f}°")
        # if sol["ok"]:
        #     lines.append("СТАТУС: оценка достоверна")
        # else:
        #     lines.append(f"СТАТУС: отклонено\n  {sol.get('reason', '')}")
        self.lbl_solution.setText("\n".join(lines))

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
        # m берём по фактическому числу пар в анализе, а не по текущему
        # ползунку: между пересборкой каналов и отрисовкой таблицы они могут
        # разойтись, и тогда тройки (i,k) выходят за пределы набора пар.
        m_used = int(res["pos"].shape[0])
        tr = gcc.check_transitivity(res["pairs"], m_used)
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
            self.gcc_views.update_all(self.analysis, idx,
                                      getattr(self, "solution", None))

    @staticmethod
    def _dark_css() -> str:
        return """
        QWidget { background-color: #16181d; color: #e8e8e8; font-size: 12px; }
        QScrollArea { border: none; }
        QScrollBar:vertical { background: #16181d; width: 12px; margin: 0; }
        QScrollBar::handle:vertical { background: #3a3f4b; border-radius: 6px;
                                      min-height: 30px; }
        QScrollBar::handle:vertical:hover { background: #4c8bf5; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0; }
        QScrollBar:horizontal { background: #16181d; height: 12px; margin: 0; }
        QScrollBar::handle:horizontal { background: #3a3f4b; border-radius: 6px;
                                        min-width: 30px; }
        QScrollBar::handle:horizontal:hover { background: #4c8bf5; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
            width: 0; }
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