"""Hollowing settings: wall thickness and drain holes."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from ...core.hollow import HollowParams
from ..i18n import i18n, t

DETAILS = ("draft", "normal", "fine")


class HollowPanel(QWidget):
    changed = Signal()
    add_drain_toggled = Signal(bool)
    remove_requested = Signal()
    clear_requested = Signal()
    look_inside_toggled = Signal(bool)
    apply_requested = Signal()

    def __init__(self, help_register, parent=None):
        super().__init__(parent)
        self._name = None
        self._busy = False
        self._info = None
        self._manual = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        self.target = QLabel()
        self.target.setObjectName("title")
        self.target.setWordWrap(True)
        lay.addWidget(self.target)
        self.hint = QLabel()
        self.hint.setObjectName("dim")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)

        d = HollowParams()
        self.wall_box = QGroupBox()
        f = QFormLayout(self.wall_box)
        self.wall = self._spin(0.4, 30, 0.25, 2, d.wall)
        self.detail = QComboBox()
        for key in DETAILS:
            self.detail.addItem("", key)
        self.detail.setCurrentIndex(1)
        self.solidify = QCheckBox()
        self.solidify.setChecked(d.solidify)
        self.wall_label, self.detail_label = QLabel(), QLabel()
        f.addRow(self.wall_label, self.wall)
        f.addRow(self.detail_label, self.detail)
        f.addRow(self.solidify)
        lay.addWidget(self.wall_box)

        self.drain_box = QGroupBox()
        f = QFormLayout(self.drain_box)
        self.auto = QComboBox()
        for n in (0, 1, 2):
            self.auto.addItem("", n)
        self.auto.setCurrentIndex(2)
        self.diameter = self._spin(1.0, 20, 0.5, 1, d.drain_diameter)
        self.auto_label, self.diameter_label = QLabel(), QLabel()
        f.addRow(self.auto_label, self.auto)
        f.addRow(self.diameter_label, self.diameter)
        row = QHBoxLayout()
        self.add_btn = QPushButton()
        self.add_btn.setCheckable(True)
        self.add_btn.toggled.connect(self.add_drain_toggled)
        self.remove_btn = QPushButton()
        self.remove_btn.clicked.connect(self.remove_requested)
        row.addWidget(self.add_btn, 1)
        row.addWidget(self.remove_btn)
        f.addRow(row)
        self.manual_info = QLabel()
        self.manual_info.setObjectName("dim")
        self.manual_info.setWordWrap(True)
        f.addRow(self.manual_info)
        lay.addWidget(self.drain_box)

        self.look = QCheckBox()
        self.look.toggled.connect(self.look_inside_toggled)
        lay.addWidget(self.look)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        lay.addStretch(1)

        self.footer = QWidget()
        foot = QVBoxLayout(self.footer)
        foot.setContentsMargins(10, 6, 10, 10)
        self.apply_btn = QPushButton()
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.apply_requested)
        foot.addWidget(self.apply_btn)

        for w in (self.wall, self.diameter):
            w.valueChanged.connect(self.changed)
        for w in (self.detail, self.auto):
            w.currentIndexChanged.connect(self.changed)
        self.solidify.toggled.connect(self.changed)
        for w, k in ((self.wall, "hollow.wall"), (self.detail, "hollow.detail"), (self.solidify, "hollow.solidify"),
                     (self.auto, "hollow.auto"), (self.diameter, "hollow.diameter"), (self.add_btn, "hollow.add"),
                     (self.remove_btn, "hollow.add"), (self.look, "hollow.look"), (self.apply_btn, "hollow.apply")):
            help_register(w, k)
        self.retranslate()
        self.set_target(None)

    @staticmethod
    def _spin(lo, hi, step, decimals, value):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(decimals)
        s.setSuffix(" mm")
        s.setKeyboardTracking(False)
        s.setAlignment(Qt.AlignRight)
        s.setValue(value)
        return s

    def params(self, drains=()) -> HollowParams:
        return HollowParams(wall=self.wall.value(), detail=self.detail.currentData(),
                            solidify=self.solidify.isChecked(), drains=[tuple(d) for d in drains],
                            auto_drains=self.auto.currentData(), drain_diameter=self.diameter.value())

    def set_target(self, name: str | None) -> None:
        self._name = name
        self.target.setText(t("hollow.target", name=name) if name else t("hollow.none"))
        for w in (self.wall_box, self.drain_box, self.look):
            w.setEnabled(name is not None)
        self._update_apply()

    def set_manual(self, count: int, selected: bool) -> None:
        self._manual = count
        self.manual_info.setText(t("hollow.manual", n=i18n().num(count)) if count else t("hollow.manual_none"))
        self.remove_btn.setEnabled(selected)

    def set_add_mode(self, on: bool) -> None:
        self.add_btn.blockSignals(True)
        self.add_btn.setChecked(on)
        self.add_btn.blockSignals(False)
        self.add_btn.setText(t("hollow.adding") if on else t("hollow.add"))

    def set_look(self, on: bool) -> None:
        self.look.blockSignals(True)
        self.look.setChecked(on)
        self.look.blockSignals(False)

    def set_info(self, info: dict | None) -> None:
        """Measured result of the last hollowing (None: nothing yet)."""
        self._info = info
        if not info:
            self.info.setText("")
            return
        n = i18n().num
        before, after = info["volume_before"] / 1000.0, info["volume_after"] / 1000.0
        lines = [t("hollow.result_wall", min=n(info["wall_min"], "{:.2f}"), max=n(info["wall_max"], "{:.2f}")),
                 t("hollow.result_volume", before=n(before, "{:.1f}"), after=n(after, "{:.1f}"),
                   saved=n(100.0 * (1.0 - after / before) if before > 0 else 0.0, "{:.0f}")),
                 t("hollow.result_cavities", n=n(info["cavities"]), drains=n(info["drains"]))]
        self.info.setText("\n".join(lines))

    def _update_apply(self):
        self.apply_btn.setEnabled(self._name is not None and not self._busy)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_apply()

    def retranslate(self):
        self.hint.setText(t("hollow.hint"))
        self.wall_box.setTitle(t("hollow.wall_box"))
        self.wall_label.setText(t("hollow.wall"))
        self.detail_label.setText(t("hollow.detail"))
        for i, key in enumerate(DETAILS):
            self.detail.setItemText(i, t("hollow.detail_" + key))
        self.solidify.setText(t("hollow.solidify"))
        self.drain_box.setTitle(t("hollow.drain_box"))
        self.auto_label.setText(t("hollow.auto"))
        for i in range(3):
            self.auto.setItemText(i, t(f"hollow.auto_{i}"))
        self.diameter_label.setText(t("hollow.diameter"))
        self.remove_btn.setText(t("hollow.remove"))
        self.set_add_mode(self.add_btn.isChecked())
        self.look.setText(t("hollow.look"))
        self.apply_btn.setText(t("hollow.apply"))
        self.target.setText(t("hollow.target", name=self._name) if self._name else t("hollow.none"))
        self.set_manual(self._manual, self.remove_btn.isEnabled())
        self.set_info(self._info)
