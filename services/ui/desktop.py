"""PySide6 desktop UI frontend for the Aiona testing service."""

from __future__ import annotations

import html
import math
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from ui.engine import AionaUiEngine, CORONA_BAND_COUNT

BRAND_DIR = Path(__file__).resolve().parents[2] / "assets" / "branding"
WEB_BRAND_DIR = Path(__file__).resolve().parent / "web"


def _resolve_brand_icon_path() -> Optional[Path]:
    """Return the canonical Aiona icon path for window and header branding."""
    for candidate in (
        BRAND_DIR / "logo.svg",
        BRAND_DIR / "favicon.svg",
        WEB_BRAND_DIR / "logo.svg",
        WEB_BRAND_DIR / "favicon.svg",
    ):
        if candidate.is_file():
            return candidate
    return None


def _load_brand_icon() -> QtGui.QIcon:
    path = _resolve_brand_icon_path()
    if path is None:
        return QtGui.QIcon()
    return QtGui.QIcon(str(path))

LOG_SOURCE_COLORS: dict[str, str] = {
    "user": "#6be0d5",
    "ai": "#a7bfff",
    "speaker": "#79e6b4",
    "wakeword": "#f4c47a",
    "stt": "#9cdaf2",
    "tts": "#d6b2f2",
    "register": "#ebb35e",
    "system": "#a7becb",
}

DESKTOP_QSS = """
QMainWindow, QDialog {
    background-color: #0d161c;
    color: #ebf3f7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
QWidget {
    color: #ebf3f7;
}
QFrame#Card, QFrame#TopBar {
    background-color: #14222b;
    border: 1px solid rgba(148, 187, 201, 0.16);
    border-radius: 14px;
}
QFrame#HighlightPanel {
    background-color: #1b2d38;
    border: 1px solid rgba(148, 187, 201, 0.22);
    border-radius: 10px;
}
QFrame#HighlightPanel[matched="true"] {
    border: 1px solid rgba(103, 217, 166, 0.55);
    background-color: #17302d;
}
QFrame#PromptCard {
    background-color: #1b2d38;
    border-left: 3px solid #54c7bc;
    border-radius: 8px;
}
QFrame#WarningBox {
    background-color: rgba(235, 179, 94, 0.15);
    border: 1px solid rgba(235, 179, 94, 0.45);
    border-radius: 8px;
}
QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 700;
    color: #ebf3f7;
}
QLabel#MutedLabel {
    color: #93adb9;
    font-size: 12px;
}
QLabel#ModeBadge {
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 11px;
    background-color: rgba(235, 179, 94, 0.18);
    color: #ebb35e;
}
QLabel#ModeBadge[mode="active"] {
    background-color: rgba(103, 217, 166, 0.18);
    color: #67d9a6;
}
QLabel#ModeBadge[mode="registering"] {
    background-color: rgba(136, 167, 242, 0.18);
    color: #88a7f2;
}
QLabel#Chip {
    background-color: #1b2d38;
    border: 1px solid rgba(148, 187, 201, 0.2);
    border-radius: 10px;
    padding: 3px 9px;
    font-size: 12px;
    color: #a1bac7;
}
QLabel#ErrorChip {
    background-color: rgba(238, 125, 125, 0.16);
    border: 1px solid rgba(238, 125, 125, 0.35);
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #ee7d7d;
}
QPushButton#LogToggleBtn {
    background: transparent;
    border: none;
    padding: 2px 4px;
    font-size: 14px;
    font-weight: 700;
    color: #ebf3f7;
    text-align: left;
}
QPushButton#LogToggleBtn:hover:enabled {
    background: rgba(148, 187, 201, 0.08);
    border-radius: 6px;
}
QLineEdit, QComboBox {
    background-color: #111d24;
    border: 1px solid rgba(148, 187, 201, 0.28);
    border-radius: 8px;
    padding: 6px 10px;
    color: #ebf3f7;
    selection-background-color: rgba(84, 199, 188, 0.35);
}
QTextBrowser {
    background-color: #0b141a;
    border: 1px solid rgba(148, 187, 201, 0.16);
    border-radius: 10px;
    padding: 6px;
    color: #ebf3f7;
}
QPushButton {
    background-color: #1b2d38;
    border: 1px solid rgba(148, 187, 201, 0.26);
    border-radius: 8px;
    padding: 6px 12px;
    color: #ebf3f7;
    font-weight: 600;
}
QPushButton:hover:enabled {
    background-color: #233a48;
}
QPushButton:disabled {
    color: #66808d;
}
QPushButton#PrimaryBtn {
    background-color: #54c7bc;
    color: #08201e;
    border: none;
}
QPushButton#PrimaryBtn:hover:enabled {
    background-color: #6bd7cd;
}
QPushButton#SecondaryBtn {
    background-color: rgba(103, 217, 166, 0.16);
    border: 1px solid rgba(103, 217, 166, 0.4);
    color: #67d9a6;
}
QPushButton#DangerBtn {
    background-color: rgba(238, 125, 125, 0.16);
    border: 1px solid rgba(238, 125, 125, 0.4);
    color: #ee7d7d;
}
QPushButton#FilterPill {
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    background-color: #111d24;
    color: #a1bac7;
}
QPushButton#FilterPill:checked {
    background-color: rgba(84, 199, 188, 0.2);
    border-color: rgba(84, 199, 188, 0.55);
    color: #54c7bc;
}
QProgressBar {
    background-color: #111d24;
    border: 1px solid rgba(148, 187, 201, 0.18);
    border-radius: 5px;
    height: 9px;
    text-align: center;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #54c7bc, stop:1 #67d9a6);
    border-radius: 4px;
}
"""


def _corona_palette(mode: str, phase: str, speaking: bool) -> tuple[str, str, str, str]:
    if speaking or phase == "speaking":
        return "#8ff5e3", "#54c7bc", "#67d9a6", "#ebb35e"
    if phase == "thinking":
        return "#b8ccff", "#88a7f2", "#54c7bc", "#ebb35e"
    if mode == "registering":
        return "#f3d08f", "#88a7f2", "#54c7bc", "#fae3a8"
    if mode == "standby":
        return "#fae3a8", "#ebb35e", "#a87c39", "#f7da9c"
    return "#82ece0", "#54c7bc", "#67d9a6", "#ebb35e"


class CoronaVisualizerWidget(QtWidgets.QWidget):
    """Animated solar-corona visualization driven by live TTS spectral bands."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(172, 172)
        self.setMaximumSize(200, 200)
        self._level = 0.0
        self._target_level = 0.0
        self._bands = [0.0] * CORONA_BAND_COUNT
        self._target_bands = [0.0] * CORONA_BAND_COUNT
        self._speaking = False
        self._mode = "standby"
        self._phase = "idle"
        self._started = time.monotonic()

        self._anim_timer = QtCore.QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start()

    def update_telemetry(
        self,
        level: float,
        bands: list[float],
        speaking: bool,
        mode: str,
        phase: str,
    ) -> None:
        self._target_level = max(0.0, min(1.0, float(level)))
        if len(bands) == CORONA_BAND_COUNT:
            self._target_bands = [max(0.0, min(1.0, float(v))) for v in bands]
        self._speaking = bool(speaking)
        self._mode = mode
        self._phase = phase

    def _tick(self) -> None:
        self._level += (self._target_level - self._level) * 0.25
        for i in range(CORONA_BAND_COUNT):
            self._bands[i] += (self._target_bands[i] - self._bands[i]) * 0.28
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        cx = w * 0.5
        cy = h * 0.5
        core_r = min(w, h) * 0.21
        t = time.monotonic() - self._started
        lvl = self._level

        inner_hex, mid_hex, outer_hex, gold_hex = _corona_palette(self._mode, self._phase, self._speaking)
        inner_col = QtGui.QColor(inner_hex)
        mid_col = QtGui.QColor(mid_hex)
        outer_col = QtGui.QColor(outer_hex)
        gold_col = QtGui.QColor(gold_hex)

        ambient = 0.5 + 0.5 * math.sin(t * (4.2 if self._speaking else 1.7))

        # Outer halo with subtle warm gold blend
        halo_r = core_r * (2.05 + lvl * 0.95 + ambient * 0.08)
        halo_grad = QtGui.QRadialGradient(cx, cy, halo_r)
        halo_mid = QtGui.QColor(mid_col)
        halo_mid.setAlpha(85)
        halo_gold = QtGui.QColor(gold_col)
        halo_gold.setAlpha(40)
        halo_outer = QtGui.QColor(outer_col)
        halo_outer.setAlpha(28)
        halo_end = QtGui.QColor(13, 22, 28, 0)
        halo_grad.setColorAt(0.0, halo_mid)
        halo_grad.setColorAt(0.45, halo_gold)
        halo_grad.setColorAt(0.74, halo_outer)
        halo_grad.setColorAt(1.0, halo_end)
        painter.setBrush(halo_grad)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(QtCore.QPointF(cx, cy), halo_r, halo_r)

        point_count = 64

        def _compute_point(idx: int, layer_scale: float, phase_shift: float) -> tuple[float, float, float, float, float]:
            theta = (idx / point_count) * math.tau
            mirror_pos = abs(((idx % point_count) / point_count) * 2.0 - 1.0)
            band_float = mirror_pos * (CORONA_BAND_COUNT - 1)
            b0 = int(math.floor(band_float))
            b1 = min(CORONA_BAND_COUNT - 1, b0 + 1)
            frac = band_float - b0
            energy = self._bands[b0] * (1.0 - frac) + self._bands[b1] * frac
            ripple = 0.5 * math.sin(theta * 5.0 + t * (4.8 if self._speaking else 1.6) + phase_shift) + 0.5
            idle_breath = 2.0 + ripple * (3.5 if self._mode == "active" else 2.0)
            flare = energy * (22.0 + lvl * 18.0) * layer_scale
            radius = core_r + 5.0 + idle_breath + flare
            return (
                cx + math.cos(theta) * radius,
                cy + math.sin(theta) * radius,
                theta,
                energy,
                radius,
            )

        def _draw_layer(
            layer_scale: float,
            phase_shift: float,
            fill_alpha: int,
            stroke_alpha: int,
            rim_col: QtGui.QColor,
        ) -> None:
            pts = [_compute_point(i, layer_scale, phase_shift) for i in range(point_count)]
            path = QtGui.QPainterPath()
            prev_x, prev_y = pts[-1][0], pts[-1][1]
            curr_x, curr_y = pts[0][0], pts[0][1]
            path.moveTo((prev_x + curr_x) * 0.5, (prev_y + curr_y) * 0.5)
            for i in range(point_count):
                cx_p, cy_p = pts[i][0], pts[i][1]
                nx_p, ny_p = pts[(i + 1) % point_count][0], pts[(i + 1) % point_count][1]
                path.quadTo(cx_p, cy_p, (cx_p + nx_p) * 0.5, (cy_p + ny_p) * 0.5)
            path.closeSubpath()

            layer_grad = QtGui.QRadialGradient(cx, cy, core_r + 46.0)
            c0 = QtGui.QColor(rim_col)
            c0.setAlpha(fill_alpha)
            c1 = QtGui.QColor(mid_col)
            c1.setAlpha(fill_alpha)
            layer_grad.setColorAt(0.0, c0)
            layer_grad.setColorAt(0.65, c1)
            layer_grad.setColorAt(1.0, QtGui.QColor(13, 22, 28, 0))
            stroke_col = QtGui.QColor(rim_col)
            stroke_col.setAlpha(stroke_alpha)

            painter.setBrush(layer_grad)
            painter.setPen(QtGui.QPen(stroke_col, 1.4))
            painter.drawPath(path)

        _draw_layer(1.18, 0.0, 36, 136, gold_col)
        _draw_layer(0.86, 1.4, 56, 170, inner_col)

        if lvl > 0.03:
            for i in range(0, point_count, 2):
                _, _, theta, energy, radius = _compute_point(i, 1.15, 0.4)
                ray_len = 4.0 + energy * (14.0 + lvl * 12.0)
                ray_col = QtGui.QColor(gold_col if (i // 2) % 3 == 0 else inner_col)
                ray_col.setAlpha(min(190, int(52 + energy * 140)))
                pen = QtGui.QPen(ray_col, 1.25, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                x0 = cx + math.cos(theta) * (core_r + 3.0)
                y0 = cy + math.sin(theta) * (core_r + 3.0)
                x1 = cx + math.cos(theta) * (radius + ray_len * 0.35)
                y1 = cy + math.sin(theta) * (radius + ray_len * 0.35)
                painter.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))

        core_grad = QtGui.QRadialGradient(cx - core_r * 0.25, cy - core_r * 0.25, core_r)
        core_grad.setColorAt(0.0, QtGui.QColor("#364b52"))
        core_grad.setColorAt(0.65, QtGui.QColor("#12212a"))
        core_grad.setColorAt(1.0, QtGui.QColor("#0b141a"))
        painter.setBrush(core_grad)
        painter.setPen(QtGui.QPen(inner_col, 2.0 + lvl * 1.4))
        painter.drawEllipse(QtCore.QPointF(cx, cy), core_r, core_r)

        ring_col = QtGui.QColor(gold_col)
        ring_col.setAlpha(153)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.setPen(QtGui.QPen(ring_col, 1.5))
        painter.drawEllipse(QtCore.QPointF(cx, cy), core_r * 0.56, core_r * 0.56)

        center_col = QtGui.QColor(gold_col)
        center_col.setAlpha(204)
        painter.setBrush(center_col)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(QtCore.QPointF(cx, cy), core_r * 0.16, core_r * 0.16)


class _StateBridge(QtCore.QObject):
    """Receives engine snapshots on a background thread and forwards to Qt main thread."""

    state_changed = QtCore.Signal(dict)

    def __init__(self, engine: AionaUiEngine, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._stop = threading.Event()
        self._sub: Optional[queue.Queue[dict[str, Any]]] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._sub = self._engine.subscribe()
        self._thread = threading.Thread(target=self._run, daemon=True, name="qt-state-bridge")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sub is not None:
            self._engine.unsubscribe(self._sub)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        while not self._stop.is_set() and self._sub is not None:
            try:
                snapshot = self._sub.get(timeout=0.5)
            except queue.Empty:
                continue
            self.state_changed.emit(snapshot)


class RegisterSpeakerDialog(QtWidgets.QDialog):
    """Guided speaker registration modal mirroring the web dialog."""

    def __init__(
        self,
        run_action: Callable[[Callable[[], dict[str, Any]]], None],
        engine: AionaUiEngine,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._run_action = run_action
        self._engine = engine
        self._closing_silently = False

        self.setWindowTitle("Register New Speaker")
        self.setModal(True)
        self.resize(500, 380)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        self._stack = QtWidgets.QStackedWidget()
        root.addWidget(self._stack)

        # Page 0: Setup form
        setup_page = QtWidgets.QWidget()
        setup_layout = QtWidgets.QVBoxLayout(setup_page)
        setup_layout.setSpacing(10)

        setup_layout.addWidget(QtWidgets.QLabel("Speaker Name"))
        self._name_edit = QtWidgets.QLineEdit()
        self._name_edit.setPlaceholderText("e.g. Dirk")
        setup_layout.addWidget(self._name_edit)

        row = QtWidgets.QHBoxLayout()
        col1 = QtWidgets.QVBoxLayout()
        col1.addWidget(QtWidgets.QLabel("Samples"))
        self._samples_combo = QtWidgets.QComboBox()
        self._samples_combo.addItem("3 samples (fast)", 3)
        self._samples_combo.addItem("4 samples (recommended)", 4)
        self._samples_combo.addItem("5 samples (thorough)", 5)
        self._samples_combo.setCurrentIndex(1)
        col1.addWidget(self._samples_combo)

        col2 = QtWidgets.QVBoxLayout()
        col2.addWidget(QtWidgets.QLabel("Prompt Language"))
        self._lang_combo = QtWidgets.QComboBox()
        self._lang_combo.addItem("Mixed (DE + EN)", "mixed")
        self._lang_combo.addItem("Deutsch", "de")
        self._lang_combo.addItem("English", "en")
        col2.addWidget(self._lang_combo)
        row.addLayout(col1)
        row.addLayout(col2)
        setup_layout.addLayout(row)

        setup_layout.addWidget(QtWidgets.QLabel("If Speaker Exists"))
        self._collision_combo = QtWidgets.QComboBox()
        self._collision_combo.addItem("Append new voice samples", "append")
        self._collision_combo.addItem("Replace existing profile", "replace")
        setup_layout.addWidget(self._collision_combo)

        self._setup_error = QtWidgets.QLabel("")
        self._setup_error.setStyleSheet("color: #ee7d7d;")
        self._setup_error.setWordWrap(True)
        self._setup_error.hide()
        setup_layout.addWidget(self._setup_error)

        setup_layout.addStretch(1)
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        start_btn = QtWidgets.QPushButton("Start Guided Registration")
        start_btn.setObjectName("PrimaryBtn")
        start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(start_btn)
        setup_layout.addLayout(btn_row)
        self._stack.addWidget(setup_page)

        # Page 1: Guided capture
        capture_page = QtWidgets.QWidget()
        cap_layout = QtWidgets.QVBoxLayout(capture_page)
        cap_layout.setSpacing(10)

        top_step = QtWidgets.QHBoxLayout()
        self._step_chip = QtWidgets.QLabel("Sample 1 / 4")
        self._step_chip.setObjectName("Chip")
        self._phase_label = QtWidgets.QLabel("Ready")
        self._phase_label.setObjectName("MutedLabel")
        top_step.addWidget(self._step_chip)
        top_step.addStretch(1)
        top_step.addWidget(self._phase_label)
        cap_layout.addLayout(top_step)

        prompt_card = QtWidgets.QFrame()
        prompt_card.setObjectName("PromptCard")
        prompt_layout = QtWidgets.QVBoxLayout(prompt_card)
        self._prompt_label = QtWidgets.QLabel("")
        self._prompt_label.setWordWrap(True)
        self._prompt_label.setStyleSheet("font-size: 14px;")
        prompt_layout.addWidget(self._prompt_label)
        cap_layout.addWidget(prompt_card)

        self._voiced_label = QtWidgets.QLabel("Captured Speech: 0.0s / 2.5s")
        self._voiced_label.setObjectName("MutedLabel")
        self._voiced_bar = QtWidgets.QProgressBar()
        self._voiced_bar.setRange(0, 100)
        self._voiced_bar.setTextVisible(False)
        cap_layout.addWidget(self._voiced_label)
        cap_layout.addWidget(self._voiced_bar)

        self._mic_label = QtWidgets.QLabel("Live Microphone Level: -120 dB")
        self._mic_label.setObjectName("MutedLabel")
        self._mic_bar = QtWidgets.QProgressBar()
        self._mic_bar.setRange(0, 100)
        self._mic_bar.setTextVisible(False)
        cap_layout.addWidget(self._mic_label)
        cap_layout.addWidget(self._mic_bar)

        self._status_msg = QtWidgets.QLabel("")
        self._status_msg.setWordWrap(True)
        cap_layout.addWidget(self._status_msg)

        self._capture_error = QtWidgets.QLabel("")
        self._capture_error.setStyleSheet("color: #ee7d7d;")
        self._capture_error.setWordWrap(True)
        self._capture_error.hide()
        cap_layout.addWidget(self._capture_error)

        self._warning_box = QtWidgets.QFrame()
        self._warning_box.setObjectName("WarningBox")
        warn_layout = QtWidgets.QVBoxLayout(self._warning_box)
        self._warning_text = QtWidgets.QLabel("")
        self._warning_text.setWordWrap(True)
        self._warning_text.setStyleSheet("color: #ebb35e;")
        warn_btns = QtWidgets.QHBoxLayout()
        warn_btns.addStretch(1)
        retry_btn = QtWidgets.QPushButton("Re-record Sample")
        retry_btn.setObjectName("SecondaryBtn")
        retry_btn.clicked.connect(lambda: self._run_action(lambda: self._engine.resolve_registration_warning(False)))
        keep_btn = QtWidgets.QPushButton("Keep Anyway")
        keep_btn.clicked.connect(lambda: self._run_action(lambda: self._engine.resolve_registration_warning(True)))
        warn_btns.addWidget(retry_btn)
        warn_btns.addWidget(keep_btn)
        warn_layout.addWidget(self._warning_text)
        warn_layout.addLayout(warn_btns)
        self._warning_box.hide()
        cap_layout.addWidget(self._warning_box)

        cap_layout.addStretch(1)
        cap_btns = QtWidgets.QHBoxLayout()
        abort_btn = QtWidgets.QPushButton("Cancel Registration")
        abort_btn.setObjectName("DangerBtn")
        abort_btn.clicked.connect(self._on_abort)
        self._record_btn = QtWidgets.QPushButton("Record Sample")
        self._record_btn.setObjectName("PrimaryBtn")
        self._record_btn.clicked.connect(lambda: self._run_action(self._engine.trigger_registration_sample))
        cap_btns.addWidget(abort_btn)
        cap_btns.addStretch(1)
        cap_btns.addWidget(self._record_btn)
        cap_layout.addLayout(cap_btns)
        self._stack.addWidget(capture_page)

    def reset_for_open(self) -> None:
        self._setup_error.hide()
        self._capture_error.hide()
        self._warning_box.hide()
        self._stack.setCurrentIndex(0)
        self._name_edit.setFocus()

    def _on_start(self) -> None:
        name = self._name_edit.text().strip()
        if not name:
            self._setup_error.setText("Speaker name cannot be empty.")
            self._setup_error.show()
            return
        self._setup_error.hide()
        samples = int(self._samples_combo.currentData())
        lang = str(self._lang_combo.currentData())
        collision = str(self._collision_combo.currentData())
        try:
            self._engine.start_registration(
                name=name,
                num_samples=samples,
                language=lang,
                collision_mode=collision,
            )
        except Exception as exc:
            self._setup_error.setText(str(exc))
            self._setup_error.show()

    def _on_abort(self) -> None:
        self._run_action(self._engine.cancel_registration)
        self.reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if not self._closing_silently:
            state = self._engine.get_state()
            if (state.get("registration") or {}).get("active"):
                self._engine.cancel_registration()
        super().closeEvent(event)

    def apply_state(self, state: dict[str, Any]) -> None:
        reg = state.get("registration") or {}
        if not reg.get("active"):
            if reg.get("phase") == "done" and self.isVisible():
                self._closing_silently = True
                self.accept()
                self._closing_silently = False
            return

        self._stack.setCurrentIndex(1)
        self._step_chip.setText(f"Sample {reg.get('current_step', 1)} / {reg.get('total_steps', 4)}")
        phase = str(reg.get("phase", ""))
        self._phase_label.setText(phase)
        self._prompt_label.setText(str(reg.get("prompt_text", "")))

        voiced = float(reg.get("voiced_sec", 0.0))
        target = max(0.1, float(reg.get("target_sec", 2.5)))
        self._voiced_label.setText(f"Captured Speech: {voiced:.1f}s / {target:.1f}s")
        self._voiced_bar.setValue(min(100, int(round((voiced / target) * 100))))

        mic = state.get("mic") or {}
        self._mic_bar.setValue(int(round(float(mic.get("level", 0.0)) * 100)))
        self._mic_label.setText(f"Live Microphone Level: {float(mic.get('dbfs', -120.0)):.0f} dB")
        self._status_msg.setText(str(reg.get("message", "")))

        err = reg.get("error")
        if err:
            self._capture_error.setText(str(err))
            self._capture_error.show()
        else:
            self._capture_error.hide()

        if phase == "warning_choice" and reg.get("warning"):
            self._warning_text.setText(str(reg["warning"]))
            self._warning_box.show()
        else:
            self._warning_box.hide()

        self._record_btn.setDisabled(phase in {"recording", "processing", "warning_choice"})
        self._record_btn.setText("Recording..." if phase == "recording" else "Record Sample")


class AionaMainWindow(QtWidgets.QMainWindow):
    """Main PySide6 window exposing standby/active control, corona visualizer, speakers, chat, TTS & debug logs."""

    def __init__(self, engine: AionaUiEngine) -> None:
        super().__init__()
        self._engine = engine
        self._latest_state: dict[str, Any] = {}
        self._active_log_source = "all"
        self._log_search_text = ""
        self._last_chat_sig = ""
        self._last_log_sig = ""
        self._last_log_summary_sig = ""
        self._last_enrolled_sig = ""
        self._syncing_controls = False
        self._settings_expanded = False
        self._log_expanded = False

        self._log_idle_timer = QtCore.QTimer(self)
        self._log_idle_timer.setSingleShot(True)
        self._log_idle_timer.setInterval(45_000)
        self._log_idle_timer.timeout.connect(self._auto_collapse_log)

        self.setWindowTitle(engine.config.ui.title)
        icon = _load_brand_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
        self.resize(1380, 880)

        self._bridge = _StateBridge(engine, self)
        self._bridge.state_changed.connect(
            self._apply_state, QtCore.Qt.ConnectionType.QueuedConnection
        )

        self._register_dialog = RegisterSpeakerDialog(self._handle_action, engine, self)
        self._build_ui()

        self._bridge.start()
        self._apply_state(self._engine.get_state())

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)

        outer.addWidget(self._build_topbar())

        # Row 1: Output Voice Corona & Speakers side-by-side at the same level
        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)
        self._corona_card = self._build_corona_card()
        self._speakers_card = self._build_speakers_card()
        top_row.addWidget(self._corona_card, 1)
        top_row.addWidget(self._speakers_card, 1)
        outer.addLayout(top_row)

        # Row 2: Voice & AI Pipeline + TTS Test Bench
        pipeline_row = QtWidgets.QHBoxLayout()
        pipeline_row.setSpacing(12)
        pipeline_row.addWidget(self._build_chat_card(), 3)
        pipeline_row.addWidget(self._build_tts_card(), 2)
        outer.addLayout(pipeline_row, 1)

        # Row 3: Collapsible Settings drawer (collapsed by default for testing focus)
        outer.addWidget(self._build_settings_card())

        # Row 4: Auto-collapsing Debug Log drawer (starts collapsed)
        outer.addWidget(self._build_log_card())

    def _build_topbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setObjectName("TopBar")
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(12)

        icon = _load_brand_icon()
        if not icon.isNull():
            logo_lbl = QtWidgets.QLabel()
            logo_lbl.setFixedSize(36, 36)
            logo_lbl.setPixmap(icon.pixmap(QtCore.QSize(36, 36)))
            layout.addWidget(logo_lbl)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        self._title_lbl = QtWidgets.QLabel(self._engine.config.ui.title)
        self._title_lbl.setStyleSheet("font-size: 16px; font-weight: 700;")
        self._subtitle_lbl = QtWidgets.QLabel("Standby · Waiting for wake word")
        self._subtitle_lbl.setObjectName("MutedLabel")
        title_col.addWidget(self._title_lbl)
        title_col.addWidget(self._subtitle_lbl)
        layout.addLayout(title_col)

        layout.addStretch(1)

        self._mode_badge = QtWidgets.QLabel("STANDBY")
        self._mode_badge.setObjectName("ModeBadge")
        layout.addWidget(self._mode_badge)

        timer_lbl = QtWidgets.QLabel("Timer:")
        timer_lbl.setObjectName("MutedLabel")
        self._timer_val = QtWidgets.QLabel("--:--")
        self._timer_val.setStyleSheet("font-family: Menlo, Monaco, monospace;")
        layout.addWidget(timer_lbl)
        layout.addWidget(self._timer_val)

        mic_lbl = QtWidgets.QLabel("Mic:")
        mic_lbl.setObjectName("MutedLabel")
        self._mic_bar = QtWidgets.QProgressBar()
        self._mic_bar.setFixedWidth(96)
        self._mic_bar.setRange(0, 100)
        self._mic_bar.setTextVisible(False)
        self._mic_db_lbl = QtWidgets.QLabel("-120 dB")
        self._mic_db_lbl.setObjectName("MutedLabel")
        self._mic_db_lbl.setFixedWidth(56)
        layout.addWidget(mic_lbl)
        layout.addWidget(self._mic_bar)
        layout.addWidget(self._mic_db_lbl)

        self._toggle_mode_btn = QtWidgets.QPushButton("Wake Now")
        self._toggle_mode_btn.setObjectName("SecondaryBtn")
        self._toggle_mode_btn.clicked.connect(self._on_toggle_mode)
        layout.addWidget(self._toggle_mode_btn)

        reg_btn = QtWidgets.QPushButton("Register User")
        reg_btn.setObjectName("PrimaryBtn")
        reg_btn.clicked.connect(self._open_register_dialog)
        layout.addWidget(reg_btn)

        return bar

    def _build_corona_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        row = QtWidgets.QHBoxLayout(card)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(16)

        self._corona = CoronaVisualizerWidget()
        row.addWidget(self._corona)

        info = QtWidgets.QVBoxLayout()
        info.setSpacing(6)
        cap = QtWidgets.QLabel("OUTPUT VOICE CORONA")
        cap.setObjectName("MutedLabel")
        self._corona_headline = QtWidgets.QLabel("Standby · Waiting for wake word")
        self._corona_headline.setStyleSheet("font-size: 15px; font-weight: 700;")
        self._corona_detail = QtWidgets.QLabel("Output waveform flares react in real time when Aiona speaks.")
        self._corona_detail.setObjectName("MutedLabel")
        self._corona_detail.setWordWrap(True)

        chips = QtWidgets.QHBoxLayout()
        self._corona_db_chip = QtWidgets.QLabel("Output: idle")
        self._corona_db_chip.setObjectName("Chip")
        self._corona_voice_chip = QtWidgets.QLabel("Voice: --")
        self._corona_voice_chip.setObjectName("Chip")
        chips.addWidget(self._corona_db_chip)
        chips.addWidget(self._corona_voice_chip)
        chips.addStretch(1)

        info.addStretch(1)
        info.addWidget(cap)
        info.addWidget(self._corona_headline)
        info.addWidget(self._corona_detail)
        info.addLayout(chips)
        info.addStretch(1)
        row.addLayout(info, 1)
        return card

    def _build_speakers_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        head = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Speakers")
        title.setObjectName("SectionTitle")
        self._spk_caption = QtWidgets.QLabel("Continuous identification")
        self._spk_caption.setObjectName("MutedLabel")
        self._spk_count_chip = QtWidgets.QLabel("0 registered")
        self._spk_count_chip.setObjectName("Chip")
        head_text = QtWidgets.QVBoxLayout()
        head_text.setSpacing(1)
        head_text.addWidget(title)
        head_text.addWidget(self._spk_caption)
        head.addLayout(head_text)
        head.addStretch(1)
        head.addWidget(self._spk_count_chip)
        layout.addLayout(head)

        self._spk_panel = QtWidgets.QFrame()
        self._spk_panel.setObjectName("HighlightPanel")
        spk_row = QtWidgets.QHBoxLayout(self._spk_panel)
        spk_row.setContentsMargins(12, 10, 12, 10)
        spk_row.setSpacing(12)

        self._spk_avatar = QtWidgets.QLabel("?")
        self._spk_avatar.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._spk_avatar.setFixedSize(40, 40)
        self._spk_avatar.setStyleSheet(
            "background-color: rgba(84, 199, 188, 0.16); color: #54c7bc; "
            "border-radius: 20px; font-weight: 700; font-size: 15px;"
        )
        spk_meta = QtWidgets.QVBoxLayout()
        spk_top = QtWidgets.QHBoxLayout()
        self._spk_name = QtWidgets.QLabel("No speaker detected yet")
        self._spk_name.setStyleSheet("font-weight: 700;")
        self._spk_score = QtWidgets.QLabel("--")
        self._spk_score.setObjectName("Chip")
        spk_top.addWidget(self._spk_name)
        spk_top.addStretch(1)
        spk_top.addWidget(self._spk_score)
        self._spk_detail = QtWidgets.QLabel("Wake Aiona or speak in active mode.")
        self._spk_detail.setObjectName("MutedLabel")
        spk_meta.addLayout(spk_top)
        spk_meta.addWidget(self._spk_detail)
        spk_row.addWidget(self._spk_avatar)
        spk_row.addLayout(spk_meta, 1)
        layout.addWidget(self._spk_panel)

        self._recent_lbl = QtWidgets.QLabel("Recent Speakers: none")
        self._recent_lbl.setObjectName("MutedLabel")
        self._recent_lbl.setWordWrap(True)
        layout.addWidget(self._recent_lbl)

        self._enrolled_wrap = QtWidgets.QHBoxLayout()
        self._enrolled_wrap.setSpacing(6)
        layout.addLayout(self._enrolled_wrap)
        return card

    def _build_chat_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        head = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(1)
        title = QtWidgets.QLabel("Voice & AI Pipeline")
        title.setObjectName("SectionTitle")
        self._pipeline_sub = QtWidgets.QLabel("STT (Whisper) → Ollama → TTS (Piper)")
        self._pipeline_sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(self._pipeline_sub)
        head.addLayout(title_box)
        head.addStretch(1)

        self._ollama_dot = QtWidgets.QLabel("●")
        self._ollama_dot.setStyleSheet("color: #ee7d7d; font-size: 13px;")
        self._chat_model_chip = QtWidgets.QLabel("Ollama")
        self._chat_model_chip.setObjectName("Chip")
        clear_btn = QtWidgets.QPushButton("Clear")
        clear_btn.clicked.connect(lambda: self._handle_action(self._engine.clear_chat))
        head.addWidget(self._ollama_dot)
        head.addWidget(self._chat_model_chip)
        head.addWidget(clear_btn)
        layout.addLayout(head)

        self._chat_view = QtWidgets.QTextBrowser()
        self._chat_view.setMinimumHeight(180)
        self._chat_view.setOpenExternalLinks(False)
        layout.addWidget(self._chat_view, 1)

        compose = QtWidgets.QHBoxLayout()
        self._chat_input = QtWidgets.QLineEdit()
        self._chat_input.setPlaceholderText("Send a manual prompt to Ollama + TTS...")
        self._chat_input.returnPressed.connect(self._on_send_chat)
        send_btn = QtWidgets.QPushButton("Send")
        send_btn.setObjectName("PrimaryBtn")
        send_btn.clicked.connect(self._on_send_chat)
        compose.addWidget(self._chat_input, 1)
        compose.addWidget(send_btn)
        layout.addLayout(compose)
        return card

    def _build_tts_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        head = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(1)
        title = QtWidgets.QLabel("TTS Test Bench")
        title.setObjectName("SectionTitle")
        self._tts_active_sub = QtWidgets.QLabel("Piper & Chatterbox V3 synthesis & playback")
        self._tts_active_sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(self._tts_active_sub)
        self._tts_autoplay_chip = QtWidgets.QLabel("Auto-speak: On")
        self._tts_autoplay_chip.setObjectName("Chip")
        head.addLayout(title_box)
        head.addStretch(1)
        head.addWidget(self._tts_autoplay_chip)
        layout.addLayout(head)

        speak_row = QtWidgets.QHBoxLayout()
        self._tts_input = QtWidgets.QLineEdit("Hello, I am Aiona. Speech output is working cleanly.")
        self._tts_input.returnPressed.connect(self._on_tts_speak)
        speak_btn = QtWidgets.QPushButton("Speak")
        speak_btn.setObjectName("SecondaryBtn")
        speak_btn.clicked.connect(self._on_tts_speak)
        self._tts_stop_btn = QtWidgets.QPushButton("Stop")
        self._tts_stop_btn.setObjectName("DangerBtn")
        self._tts_stop_btn.clicked.connect(lambda: self._handle_action(self._engine.stop_tts))
        speak_row.addWidget(self._tts_input, 1)
        speak_row.addWidget(speak_btn)
        speak_row.addWidget(self._tts_stop_btn)
        layout.addLayout(speak_row)
        layout.addStretch(1)
        return card

    def _build_settings_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        summary_row = QtWidgets.QHBoxLayout()
        summary_row.setSpacing(8)
        self._settings_toggle_btn = QtWidgets.QPushButton("▸ Settings")
        self._settings_toggle_btn.setObjectName("LogToggleBtn")
        self._settings_toggle_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._settings_toggle_btn.clicked.connect(self._on_toggle_settings_panel)
        summary_row.addWidget(self._settings_toggle_btn)

        self._settings_wakeword_chip = QtWidgets.QLabel("Wakeword: --")
        self._settings_wakeword_chip.setObjectName("Chip")
        self._settings_ollama_chip = QtWidgets.QLabel("LLM: --")
        self._settings_ollama_chip.setObjectName("Chip")
        self._settings_tts_chip = QtWidgets.QLabel("Voice: --")
        self._settings_tts_chip.setObjectName("Chip")
        summary_row.addWidget(self._settings_wakeword_chip)
        summary_row.addWidget(self._settings_ollama_chip)
        summary_row.addWidget(self._settings_tts_chip)
        summary_row.addStretch(1)

        hint_lbl = QtWidgets.QLabel("Wakeword, LLM & TTS configuration")
        hint_lbl.setObjectName("MutedLabel")
        summary_row.addWidget(hint_lbl)
        layout.addLayout(summary_row)

        self._settings_body = QtWidgets.QWidget()
        settings_outer = QtWidgets.QVBoxLayout(self._settings_body)
        settings_outer.setContentsMargins(0, 6, 0, 2)
        settings_outer.setSpacing(10)

        body_layout = QtWidgets.QHBoxLayout()
        body_layout.setSpacing(14)

        # Group 1: Wakeword
        ww_col = QtWidgets.QVBoxLayout()
        ww_col.setSpacing(4)
        ww_lbl = QtWidgets.QLabel("WAKEWORD MODEL")
        ww_lbl.setObjectName("MutedLabel")
        self._wakeword_combo = QtWidgets.QComboBox()
        self._wakeword_combo.currentIndexChanged.connect(self._on_wakeword_changed)
        ww_col.addWidget(ww_lbl)
        ww_col.addWidget(self._wakeword_combo)
        body_layout.addLayout(ww_col, 1)

        # Group 2: Ollama
        llm_col = QtWidgets.QVBoxLayout()
        llm_col.setSpacing(4)
        llm_lbl = QtWidgets.QLabel("OLLAMA MODEL")
        llm_lbl.setObjectName("MutedLabel")
        llm_row = QtWidgets.QHBoxLayout()
        llm_row.setSpacing(6)
        self._ollama_combo = QtWidgets.QComboBox()
        self._ollama_combo.currentTextChanged.connect(self._on_ollama_changed)
        refresh_btn = QtWidgets.QPushButton("Refresh")
        refresh_btn.clicked.connect(lambda: self._handle_action(self._engine.refresh_ollama_status))
        llm_row.addWidget(self._ollama_combo, 1)
        llm_row.addWidget(refresh_btn)
        llm_col.addWidget(llm_lbl)
        llm_col.addLayout(llm_row)
        body_layout.addLayout(llm_col, 1)

        # Group 3: TTS
        tts_col = QtWidgets.QVBoxLayout()
        tts_col.setSpacing(4)
        tts_lbl = QtWidgets.QLabel("SPEECH OUTPUT (TTS)")
        tts_lbl.setObjectName("MutedLabel")
        tts_row = QtWidgets.QHBoxLayout()
        tts_row.setSpacing(8)
        self._tts_voice_combo = QtWidgets.QComboBox()
        self._tts_voice_combo.currentIndexChanged.connect(self._on_tts_voice_changed)
        self._tts_speed_lbl = QtWidgets.QLabel("1.00×")
        self._tts_speed_lbl.setObjectName("MutedLabel")
        self._tts_speed_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._tts_speed_slider.setRange(50, 200)
        self._tts_speed_slider.setValue(100)
        self._tts_speed_slider.valueChanged.connect(
            lambda v: self._tts_speed_lbl.setText(f"{v / 100.0:.2f}×")
        )
        self._tts_speed_slider.sliderReleased.connect(self._on_tts_speed_committed)
        self._tts_autoplay_chk = QtWidgets.QCheckBox("Auto-speak AI replies")
        self._tts_autoplay_chk.toggled.connect(self._on_tts_autoplay_toggled)
        tts_row.addWidget(self._tts_voice_combo, 2)
        tts_row.addWidget(self._tts_speed_slider, 1)
        tts_row.addWidget(self._tts_speed_lbl)
        tts_row.addWidget(self._tts_autoplay_chk)
        tts_col.addWidget(tts_lbl)
        tts_col.addLayout(tts_row)
        body_layout.addLayout(tts_col, 2)
        settings_outer.addLayout(body_layout)

        # Row 2 inside Settings: Chatterbox reference voice (global / per-language) & prosody sliders
        cb_lbl = QtWidgets.QLabel("CHATTERBOX VOICE & PROSODY TUNING")
        cb_lbl.setObjectName("MutedLabel")
        settings_outer.addWidget(cb_lbl)

        cb_row = QtWidgets.QHBoxLayout()
        cb_row.setSpacing(10)

        self._cb_scope_combo = QtWidgets.QComboBox()
        for code, label in (
            ("global", "Global (all)"),
            ("de", "German (de)"),
            ("en", "English (en)"),
            ("fr", "French (fr)"),
            ("es", "Spanish (es)"),
            ("it", "Italian (it)"),
        ):
            self._cb_scope_combo.addItem(label, code)
        self._cb_scope_combo.currentIndexChanged.connect(self._on_cb_scope_changed)

        self._cb_prompt_combo = QtWidgets.QComboBox()
        self._cb_prompt_combo.currentIndexChanged.connect(self._on_cb_prompt_changed)

        self._cb_exag_lbl = QtWidgets.QLabel("Exag: 0.50")
        self._cb_exag_lbl.setObjectName("MutedLabel")
        self._cb_exag_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._cb_exag_slider.setRange(0, 150)
        self._cb_exag_slider.setValue(50)
        self._cb_exag_slider.valueChanged.connect(
            lambda v: self._cb_exag_lbl.setText(f"Exag: {v / 100.0:.2f}")
        )
        self._cb_exag_slider.sliderReleased.connect(self._on_cb_prosody_committed)

        self._cb_cfg_lbl = QtWidgets.QLabel("CFG: 0.50")
        self._cb_cfg_lbl.setObjectName("MutedLabel")
        self._cb_cfg_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._cb_cfg_slider.setRange(0, 100)
        self._cb_cfg_slider.setValue(50)
        self._cb_cfg_slider.valueChanged.connect(
            lambda v: self._cb_cfg_lbl.setText(f"CFG: {v / 100.0:.2f}")
        )
        self._cb_cfg_slider.sliderReleased.connect(self._on_cb_prosody_committed)

        self._cb_temp_lbl = QtWidgets.QLabel("Temp: 0.80")
        self._cb_temp_lbl.setObjectName("MutedLabel")
        self._cb_temp_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._cb_temp_slider.setRange(10, 150)
        self._cb_temp_slider.setValue(80)
        self._cb_temp_slider.valueChanged.connect(
            lambda v: self._cb_temp_lbl.setText(f"Temp: {v / 100.0:.2f}")
        )
        self._cb_temp_slider.sliderReleased.connect(self._on_cb_prosody_committed)

        cb_row.addWidget(self._cb_scope_combo, 1)
        cb_row.addWidget(self._cb_prompt_combo, 2)
        cb_row.addWidget(self._cb_exag_lbl)
        cb_row.addWidget(self._cb_exag_slider, 1)
        cb_row.addWidget(self._cb_cfg_lbl)
        cb_row.addWidget(self._cb_cfg_slider, 1)
        cb_row.addWidget(self._cb_temp_lbl)
        cb_row.addWidget(self._cb_temp_slider, 1)
        settings_outer.addLayout(cb_row)

        self._settings_body.hide()
        layout.addWidget(self._settings_body)
        return card

    def _build_log_card(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        self._log_card = card
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        summary_row = QtWidgets.QHBoxLayout()
        summary_row.setSpacing(8)
        self._log_toggle_btn = QtWidgets.QPushButton("▸ Debug Log")
        self._log_toggle_btn.setObjectName("LogToggleBtn")
        self._log_toggle_btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._log_toggle_btn.clicked.connect(self._on_toggle_log_panel)
        summary_row.addWidget(self._log_toggle_btn)

        self._log_count_chip = QtWidgets.QLabel("0 events")
        self._log_count_chip.setObjectName("Chip")
        summary_row.addWidget(self._log_count_chip)

        self._log_err_chip = QtWidgets.QLabel("0 errors")
        self._log_err_chip.setObjectName("ErrorChip")
        self._log_err_chip.hide()
        summary_row.addWidget(self._log_err_chip)

        self._log_preview_lbl = QtWidgets.QLabel("No events yet")
        self._log_preview_lbl.setObjectName("MutedLabel")
        self._log_preview_lbl.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred
        )
        summary_row.addWidget(self._log_preview_lbl, 1)

        layout.addLayout(summary_row)

        self._log_body = QtWidgets.QWidget()
        self._log_body.setMaximumHeight(240)
        body_layout = QtWidgets.QVBoxLayout(self._log_body)
        body_layout.setContentsMargins(0, 4, 0, 0)
        body_layout.setSpacing(8)

        controls_row = QtWidgets.QHBoxLayout()
        controls_row.setSpacing(6)
        self._filter_group = QtWidgets.QButtonGroup(self)
        self._filter_group.setExclusive(True)
        for src in ("all", "user", "ai", "speaker", "wakeword", "stt", "tts", "register", "system"):
            btn = QtWidgets.QPushButton("All" if src == "all" else src)
            btn.setObjectName("FilterPill")
            btn.setCheckable(True)
            btn.setChecked(src == "all")
            btn.clicked.connect(lambda checked=False, s=src: self._on_filter_source(s))
            self._filter_group.addButton(btn)
            controls_row.addWidget(btn)
        controls_row.addStretch(1)

        self._log_pin_chk = QtWidgets.QCheckBox("Pin open")
        self._log_pin_chk.toggled.connect(self._on_log_pin_toggled)
        self._autoscroll_chk = QtWidgets.QCheckBox("Auto-scroll")
        self._autoscroll_chk.setChecked(True)
        clear_btn = QtWidgets.QPushButton("Clear")
        clear_btn.clicked.connect(self._on_clear_logs)
        controls_row.addWidget(self._log_pin_chk)
        controls_row.addWidget(self._autoscroll_chk)
        controls_row.addWidget(clear_btn)
        body_layout.addLayout(controls_row)

        self._log_search = QtWidgets.QLineEdit()
        self._log_search.setPlaceholderText("Search logs...")
        self._log_search.textChanged.connect(self._on_log_search)
        body_layout.addWidget(self._log_search)

        self._log_view = QtWidgets.QTextBrowser()
        self._log_view.setStyleSheet(
            "font-family: Menlo, Monaco, Consolas, monospace; font-size: 12px;"
        )
        self._log_view.setMinimumHeight(130)
        body_layout.addWidget(self._log_view, 1)

        self._log_card.installEventFilter(self)
        self._log_view.viewport().installEventFilter(self)
        self._log_search.installEventFilter(self)
        self._log_body.hide()
        layout.addWidget(self._log_body)
        return card

    # ------------------------------------------------------------------
    # Actions & State Rendering
    # ------------------------------------------------------------------
    def _handle_action(self, fn: Callable[[], Any]) -> None:
        try:
            res = fn()
            if isinstance(res, dict) and "mode" in res:
                self._apply_state(res)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Aiona UI", str(exc))

    def _on_toggle_mode(self) -> None:
        mode = self._latest_state.get("mode", "standby")
        target = "active" if mode == "standby" else "standby"
        self._handle_action(lambda: self._engine.set_mode(target))

    def _on_wakeword_changed(self, idx: int) -> None:
        if self._syncing_controls or idx < 0:
            return
        model_id = str(self._wakeword_combo.itemData(idx) or self._wakeword_combo.currentText() or "")
        if model_id:
            threading.Thread(
                target=lambda: self._engine.set_wakeword_model(model_id),
                daemon=True,
            ).start()

    def _on_ollama_changed(self, model_name: str) -> None:
        if self._syncing_controls or not model_name:
            return
        self._handle_action(lambda: self._engine.set_ollama_model(model_name))

    def _on_send_chat(self) -> None:
        text = self._chat_input.text().strip()
        if not text:
            return
        self._chat_input.clear()
        self._handle_action(lambda: self._engine.submit_text_prompt(text))

    def _on_tts_autoplay_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self._handle_action(lambda: self._engine.set_tts_settings(play_audio=checked))

    def _on_tts_voice_changed(self, idx: int) -> None:
        if self._syncing_controls or idx < 0:
            return
        voice_id = str(self._tts_voice_combo.itemData(idx) or "")
        if voice_id:
            self._handle_action(lambda: self._engine.set_tts_settings(voice=voice_id, pinned=True))

    def _on_tts_speed_committed(self) -> None:
        if self._syncing_controls:
            return
        speed = self._tts_speed_slider.value() / 100.0
        self._handle_action(lambda: self._engine.set_tts_settings(length_scale=speed))

    def _on_cb_scope_changed(self, idx: int) -> None:
        if self._syncing_controls or idx < 0 or not self._latest_state:
            return
        self._render_chat_and_tts(self._latest_state)

    def _on_cb_prompt_changed(self, idx: int) -> None:
        if self._syncing_controls or idx < 0:
            return
        scope = str(self._cb_scope_combo.currentData() or "global")
        prompt_val = str(self._cb_prompt_combo.itemData(idx) or "")
        if prompt_val:
            self._handle_action(
                lambda: self._engine.set_tts_settings(
                    chatterbox_prompt_lang=scope,
                    chatterbox_audio_prompt=prompt_val,
                )
            )

    def _on_cb_prosody_committed(self) -> None:
        if self._syncing_controls:
            return
        self._handle_action(
            lambda: self._engine.set_tts_settings(
                chatterbox_exaggeration=self._cb_exag_slider.value() / 100.0,
                chatterbox_cfg_weight=self._cb_cfg_slider.value() / 100.0,
                chatterbox_temperature=self._cb_temp_slider.value() / 100.0,
            )
        )

    def _on_tts_speak(self) -> None:
        text = self._tts_input.text().strip()
        if not text:
            return
        voice_id = str(self._tts_voice_combo.currentData() or "")
        speed = self._tts_speed_slider.value() / 100.0
        self._handle_action(lambda: self._engine.test_tts(text, voice=voice_id or None, length_scale=speed))

    def _on_filter_source(self, source: str) -> None:
        self._active_log_source = source
        self._last_log_sig = ""
        self._touch_log_activity()
        if self._latest_state:
            self._render_logs(self._latest_state)

    def _on_log_search(self, text: str) -> None:
        self._log_search_text = text
        self._last_log_sig = ""
        self._touch_log_activity()
        if self._latest_state:
            self._render_logs(self._latest_state)

    def _set_log_expanded(self, expanded: bool) -> None:
        self._log_expanded = expanded
        self._log_toggle_btn.setText("▾ Debug Log" if expanded else "▸ Debug Log")
        self._log_body.setVisible(expanded)
        if expanded:
            self._touch_log_activity()
            if self._autoscroll_chk.isChecked():
                sb = self._log_view.verticalScrollBar()
                sb.setValue(sb.maximum())
        else:
            self._log_idle_timer.stop()

    def _on_toggle_settings_panel(self) -> None:
        self._settings_expanded = not self._settings_expanded
        self._settings_toggle_btn.setText("▾ Settings" if self._settings_expanded else "▸ Settings")
        self._settings_body.setVisible(self._settings_expanded)

    def _on_toggle_log_panel(self) -> None:
        self._set_log_expanded(not self._log_expanded)

    def _on_log_pin_toggled(self, checked: bool) -> None:
        if checked:
            self._log_idle_timer.stop()
        else:
            self._touch_log_activity()

    def _on_clear_logs(self) -> None:
        self._touch_log_activity()
        self._handle_action(self._engine.clear_logs)

    def _touch_log_activity(self) -> None:
        if not self._log_expanded or self._log_pin_chk.isChecked():
            self._log_idle_timer.stop()
            return
        self._log_idle_timer.start()

    def _auto_collapse_log(self) -> None:
        if not self._log_expanded or self._log_pin_chk.isChecked():
            return
        focus_w = QtWidgets.QApplication.focusWidget()
        if self._log_card.underMouse() or (
            focus_w is not None and self._log_card.isAncestorOf(focus_w)
        ):
            self._touch_log_activity()
            return
        self._set_log_expanded(False)

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:  # noqa: N802
        if self._log_expanded and event.type() in {
            QtCore.QEvent.Type.Enter,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QEvent.Type.Wheel,
            QtCore.QEvent.Type.KeyPress,
            QtCore.QEvent.Type.FocusIn,
        }:
            self._touch_log_activity()
        return super().eventFilter(obj, event)

    def _open_register_dialog(self) -> None:
        self._register_dialog.reset_for_open()
        self._register_dialog.show()
        self._register_dialog.raise_()
        self._register_dialog.activateWindow()

    def _sync_combo(
        self,
        combo: QtWidgets.QComboBox,
        items: list[tuple[str, str]],
        current_value: str,
    ) -> None:
        sig = "|".join(v for v, _ in items)
        if combo.property("items_sig") != sig:
            self._syncing_controls = True
            combo.blockSignals(True)
            combo.clear()
            for val, label in items:
                combo.addItem(label, val)
            combo.setProperty("items_sig", sig)
            combo.blockSignals(False)
            self._syncing_controls = False

        idx = combo.findData(current_value)
        if idx >= 0 and combo.currentIndex() != idx and not combo.view().isVisible():
            self._syncing_controls = True
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)
            self._syncing_controls = False

    @QtCore.Slot(dict)
    def _apply_state(self, state: dict[str, Any]) -> None:
        self._latest_state = state
        mode = str(state.get("mode", "standby"))
        phase = str(state.get("activity_phase", "idle"))
        wake = state.get("wakeword") or {}
        mic = state.get("mic") or {}
        tts = state.get("tts") or {}

        self._mode_badge.setText(mode.upper())
        self._mode_badge.setProperty("mode", mode)
        self._mode_badge.style().unpolish(self._mode_badge)
        self._mode_badge.style().polish(self._mode_badge)

        if mode == "standby":
            self._subtitle_lbl.setText(f"Standby · Waiting for \"{wake.get('display_name', 'aiona')}\"")
            self._toggle_mode_btn.setText("Wake Now")
            self._toggle_mode_btn.setEnabled(True)
        elif mode == "registering":
            reg_name = (state.get("registration") or {}).get("speaker_name", "")
            self._subtitle_lbl.setText(f"Registering speaker · {reg_name}")
            self._toggle_mode_btn.setText("Registering")
            self._toggle_mode_btn.setEnabled(False)
        else:
            timeout_s = max(1, int(round(float(state.get("inactivity_timeout_seconds") or 60))))
            timeout_lbl = f"{timeout_s // 60}m" if timeout_s % 60 == 0 else f"{timeout_s}s"
            self._subtitle_lbl.setText(f"Active · {phase} (auto-standby on {timeout_lbl} idle)")
            self._toggle_mode_btn.setText("Standby")
            self._toggle_mode_btn.setEnabled(True)

        rem = state.get("inactivity_remaining_seconds")
        if rem is None:
            self._timer_val.setText("--:--")
        else:
            s = max(0, int(math.ceil(float(rem))))
            self._timer_val.setText(f"{s // 60:02d}:{s % 60:02d}")

        self._mic_bar.setValue(int(round(float(mic.get("level", 0.0)) * 100)))
        self._mic_db_lbl.setText(
            f"{float(mic.get('dbfs', -120.0)):.0f} dB"
            if mic.get("available")
            else ("mic err" if mic.get("enabled") else "no-mic")
        )

        ww_models = [(m, m.replace("_", " ")) for m in (wake.get("available_models") or [])]
        self._sync_combo(self._wakeword_combo, ww_models, str(wake.get("active_model", "")))
        self._settings_wakeword_chip.setText(
            f"Wakeword: {wake.get('display_name') or wake.get('active_model') or '--'}"
        )

        # Corona visualizer
        self._corona.update_telemetry(
            level=float(tts.get("output_level", 0.0)),
            bands=list(tts.get("output_bands") or []),
            speaking=bool(tts.get("speaking")),
            mode=mode,
            phase=phase,
        )
        if tts.get("speaking"):
            self._corona_headline.setText("Speaking · Output Voice Active")
            self._corona_detail.setText("Corona flares respond live to Aiona synthesized voice frequencies.")
        elif phase == "thinking":
            self._corona_headline.setText("Thinking · Generating Ollama Reply")
            self._corona_detail.setText("Waiting for local Ollama response before TTS playback.")
        elif mode == "standby":
            self._corona_headline.setText(f"Standby · Waiting for \"{wake.get('display_name', 'aiona')}\"")
            self._corona_detail.setText("Say the wake word or click Wake Now to start conversation.")
        elif mode == "registering":
            self._corona_headline.setText(f"Enrolling · {(state.get('registration') or {}).get('speaker_name', 'Speaker')}")
            self._corona_detail.setText("Guided voice enrollment in progress.")
        else:
            self._corona_headline.setText("Active · Listening for Speech")
            self._corona_detail.setText("Continuous speaker identification and STT ready.")

        self._corona_db_chip.setText(
            f"Output: {float(tts.get('output_dbfs', -120.0)):.0f} dB"
            if tts.get("speaking")
            else "Output: idle"
        )
        voice_short = str(tts.get("voice", "--")).split("/")[-1].replace(".onnx", "")
        self._corona_voice_chip.setText(f"Voice: {voice_short}")

        self._render_speakers(state)
        self._render_chat_and_tts(state)
        self._render_logs(state)
        self._register_dialog.apply_state(state)

    def _render_speakers(self, state: dict[str, Any]) -> None:
        spk = state.get("speaker") or {}
        enrolled = spk.get("enrolled") or []
        recent = spk.get("recent") or []
        curr = spk.get("current")

        self._spk_caption.setText(
            f"Continuous identification · {spk.get('model', '')} (thr {float(spk.get('threshold', 0.55)):.2f})"
        )
        self._spk_count_chip.setText(f"{len(enrolled)} registered")

        if curr:
            matched = curr.get("name") != "Unknown"
            self._spk_panel.setProperty("matched", "true" if matched else "false")
            self._spk_avatar.setText(str(curr.get("name", "?"))[:1].upper())
            self._spk_name.setText(str(curr.get("name", "Unknown")))
            self._spk_score.setText(f"{int(round(float(curr.get('score', 0.0)) * 100))}%")
            if matched:
                self._spk_detail.setText(
                    f"{str(curr.get('stage', '')).upper()} · margin +{float(curr.get('margin', 0.0)):.3f} · {curr.get('duration_sec', 0)}s @ {curr.get('seen_at', '')}"
                )
            else:
                self._spk_detail.setText(
                    f"Closest: {curr.get('closest') or 'none'} · {curr.get('duration_sec', 0)}s @ {curr.get('seen_at', '')}"
                )
        else:
            self._spk_panel.setProperty("matched", "false")
            self._spk_avatar.setText("?")
            self._spk_name.setText("No speaker detected yet")
            self._spk_score.setText("--")
            self._spk_detail.setText("Wake Aiona or speak in active mode.")

        self._spk_panel.style().unpolish(self._spk_panel)
        self._spk_panel.style().polish(self._spk_panel)

        if recent:
            recent_text = "Recent Speakers: " + ", ".join(
                f"{r['name']} ({int(round(float(r['score']) * 100))}%, {r['age_sec']}s ago)"
                for r in recent
            )
        else:
            recent_text = "Recent Speakers: none"
        self._recent_lbl.setText(recent_text)

        enrolled_sig = "|".join(f"{p['name']}:{p['samples']}:{p['duration_sec']}" for p in enrolled)
        if enrolled_sig != self._last_enrolled_sig:
            self._last_enrolled_sig = enrolled_sig
            while self._enrolled_wrap.count():
                item = self._enrolled_wrap.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            if not enrolled:
                lbl = QtWidgets.QLabel("No profiles registered yet.")
                lbl.setObjectName("MutedLabel")
                self._enrolled_wrap.addWidget(lbl)
            else:
                for prof in enrolled:
                    name = prof["name"]
                    chip_btn = QtWidgets.QPushButton(
                        f"{name} ({prof['samples']} · {prof['duration_sec']}s)  ×"
                    )
                    chip_btn.setToolTip(f"Click to remove {name}")
                    chip_btn.clicked.connect(
                        lambda checked=False, n=name: self._confirm_remove_speaker(n)
                    )
                    self._enrolled_wrap.addWidget(chip_btn)
            self._enrolled_wrap.addStretch(1)

    def _confirm_remove_speaker(self, name: str) -> None:
        res = QtWidgets.QMessageBox.question(
            self,
            "Remove Speaker",
            f"Remove registered voice profile '{name}'?",
        )
        if res == QtWidgets.QMessageBox.StandardButton.Yes:
            self._handle_action(lambda: self._engine.remove_speaker(name))

    def _render_chat_and_tts(self, state: dict[str, Any]) -> None:
        oll = state.get("ollama") or {}
        stt_model = str((state.get("stt") or {}).get("model", "Whisper"))
        ollama_model = str(oll.get("model", "Ollama"))
        tts_info = state.get("tts") or {}
        tts_engine = (
            "Chatterbox V3"
            if str(tts_info.get("voice", "")).lower().startswith("chatterbox")
            else "Piper"
        )
        self._pipeline_sub.setText(f"STT ({stt_model}) → Ollama ({ollama_model}) → TTS ({tts_engine})")
        self._chat_model_chip.setText(ollama_model)
        self._settings_ollama_chip.setText(f"LLM: {ollama_model}")
        voice_short = str(tts_info.get("voice", "--")).split("/")[-1].replace(".onnx", "")
        speed_str = f"{float(tts_info.get('length_scale', 1.0)):.2f}×"
        auto_on = bool(tts_info.get("play_audio", True))
        self._tts_active_sub.setText(f"{voice_short} · {speed_str}")
        self._tts_autoplay_chip.setText(f"Auto-speak: {'On' if auto_on else 'Off'}")
        self._settings_tts_chip.setText(f"Voice: {voice_short} · {speed_str}")
        reachable = bool(oll.get("reachable"))
        self._ollama_dot.setStyleSheet(
            f"color: {'#67d9a6' if reachable else '#ee7d7d'}; font-size: 13px;"
        )
        models = oll.get("models") or [oll.get("model", "")]
        self._sync_combo(
            self._ollama_combo,
            [(str(m), str(m)) for m in models if m],
            str(oll.get("model", "")),
        )

        msgs = state.get("messages") or []
        chat_sig = "|".join(f"{m['time']}:{m['role']}:{len(m['text'])}" for m in msgs)
        if chat_sig != self._last_chat_sig:
            self._last_chat_sig = chat_sig
            if not msgs:
                self._chat_view.setHtml(
                    "<p style='color:#76919f; text-align:center; margin-top:32px;'>"
                    "Speak after wake word or send a message below to test Ollama + TTS."
                    "</p>"
                )
            else:
                blocks = []
                for m in msgs:
                    who = html.escape(
                        str(m.get("speaker") or ("Aiona" if m["role"] == "assistant" else "User"))
                    )
                    if m["role"] == "assistant" and m.get("model"):
                        who = f"{who} ({html.escape(str(m['model']))})"
                    lang = f" [{html.escape(str(m['language']))}]" if m.get("language") else ""
                    ts = html.escape(str(m.get("time", "")))
                    body = html.escape(str(m.get("text", ""))).replace("\n", "<br>")
                    bg = "#163033" if m["role"] == "user" else "#1b2d38"
                    blocks.append(
                        f"<div style='background:{bg}; border-radius:8px; padding:8px 10px; margin-bottom:8px;'>"
                        f"<div style='color:#9cb3bf; font-size:11px; margin-bottom:3px;'>{who}{lang} · {ts}</div>"
                        f"<div style='color:#ebf3f7; font-size:13px;'>{body}</div>"
                        f"</div>"
                    )
                self._chat_view.setHtml("".join(blocks))
                sb = self._chat_view.verticalScrollBar()
                sb.setValue(sb.maximum())

        tts = state.get("tts") or {}
        self._syncing_controls = True
        self._tts_autoplay_chk.blockSignals(True)
        self._tts_autoplay_chk.setChecked(bool(tts.get("play_audio", True)))
        self._tts_autoplay_chk.blockSignals(False)
        if not self._tts_speed_slider.isSliderDown():
            val = int(round(float(tts.get("length_scale", 1.0)) * 100))
            self._tts_speed_slider.blockSignals(True)
            self._tts_speed_slider.setValue(val)
            self._tts_speed_lbl.setText(f"{val / 100.0:.2f}×")
            self._tts_speed_slider.blockSignals(False)
        self._syncing_controls = False

        self._tts_stop_btn.setEnabled(bool(tts.get("speaking")))
        voices = [
            (str(v["id"]), f"{v['label']}{' ✓' if v.get('downloaded') else ''}")
            for v in (tts.get("voices") or [])
        ]
        self._sync_combo(self._tts_voice_combo, voices, str(tts.get("voice", "")))

        scope = str(self._cb_scope_combo.currentData() or "global")
        by_lang = tts.get("chatterbox_audio_prompts_by_language") or {}
        base_opts = [
            (str(o["id"]), str(o["label"]))
            for o in (tts.get("chatterbox_prompt_options") or [{"id": "auto", "label": "Auto (Clean Female)"}])
        ]
        scoped_opts = (
            base_opts
            if scope == "global"
            else [("inherit", "Inherit Global Setting"), *base_opts]
        )
        current_prompt = (
            str(tts.get("chatterbox_audio_prompt") or "auto")
            if scope == "global"
            else str(by_lang.get(scope) or "inherit")
        )
        self._sync_combo(self._cb_prompt_combo, scoped_opts, current_prompt)

        self._syncing_controls = True
        for slider, lbl, prefix, key, default_val in (
            (self._cb_exag_slider, self._cb_exag_lbl, "Exag", "chatterbox_exaggeration", 0.5),
            (self._cb_cfg_slider, self._cb_cfg_lbl, "CFG", "chatterbox_cfg_weight", 0.5),
            (self._cb_temp_slider, self._cb_temp_lbl, "Temp", "chatterbox_temperature", 0.8),
        ):
            if not slider.isSliderDown():
                v = int(round(float(tts.get(key, default_val)) * 100))
                slider.blockSignals(True)
                slider.setValue(v)
                lbl.setText(f"{prefix}: {v / 100.0:.2f}")
                slider.blockSignals(False)
        self._syncing_controls = False

    def _render_logs(self, state: dict[str, Any]) -> None:
        logs = state.get("logs") or []
        err_count = sum(1 for entry in logs if entry.get("level") == "error")
        latest = logs[-1] if logs else None
        summary_sig = f"{len(logs)}|{err_count}|{latest['id'] if latest else 0}"
        if summary_sig != self._last_log_summary_sig:
            self._last_log_summary_sig = summary_sig
            self._log_count_chip.setText(f"{len(logs)} event" if len(logs) == 1 else f"{len(logs)} events")
            if err_count > 0:
                self._log_err_chip.setText(f"{err_count} error" if err_count == 1 else f"{err_count} errors")
                self._log_err_chip.show()
            else:
                self._log_err_chip.hide()
            if latest:
                preview = f"[{str(latest.get('source', 'system')).upper()}] {latest.get('message', '')}"
                if len(preview) > 96:
                    preview = preview[:93] + "..."
                self._log_preview_lbl.setText(preview)
            else:
                self._log_preview_lbl.setText("No events yet")

        query = self._log_search_text.strip().lower()
        filtered = [
            entry
            for entry in logs
            if (self._active_log_source == "all" or entry.get("source") == self._active_log_source)
            and (not query or query in f"{entry.get('source', '')} {entry.get('message', '')}".lower())
        ]
        sig = f"{self._active_log_source}|{query}|{len(filtered)}|{filtered[-1]['id'] if filtered else 0}"
        if sig == self._last_log_sig:
            return
        self._last_log_sig = sig

        rows = []
        for entry in filtered:
            src = str(entry.get("source", "system"))
            lvl = str(entry.get("level", "info"))
            src_col = LOG_SOURCE_COLORS.get(src, "#a7becb")
            msg_col = "#ebf3f7"
            if lvl == "warn":
                msg_col = "#ebb35e"
            elif lvl == "error":
                msg_col = "#ee7d7d"
            elif lvl == "success":
                msg_col = "#67d9a6"
            rows.append(
                f"<div style='margin-bottom:2px;'>"
                f"<span style='color:#76919f;'>{html.escape(str(entry.get('time', '')))}</span> "
                f"<span style='color:{src_col}; font-weight:700;'>[{html.escape(src.upper())}]</span> "
                f"<span style='color:{msg_col};'>{html.escape(str(entry.get('message', '')))}</span>"
                f"</div>"
            )
        self._log_view.setHtml("".join(rows))
        if self._autoscroll_chk.isChecked():
            sb = self._log_view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._bridge.stop()
        super().closeEvent(event)


def create_qt_application() -> QtWidgets.QApplication:
    """Return the active QApplication with Aiona styling applied."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1])
    icon = _load_brand_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    app.setStyleSheet(DESKTOP_QSS)
    return app


def run_pyside6_ui(engine: AionaUiEngine) -> int:
    """Start the engine and run the PySide6 desktop testing UI event loop."""
    qt_app = create_qt_application()
    engine.start()
    window = AionaMainWindow(engine)
    window.show()
    try:
        return int(qt_app.exec())
    finally:
        engine.stop()
