"""Contour settings: parallel plates with a set thickness and gap."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from ...core.contour import ContourParams
from ..i18n import i18n, t


class ContourPanel(QWidget):
    changed = Signal()  # any setting: the preview is refreshed
    apply_requested = Signal()

    def __init__(self, help_register, parent=None):
        super().__init__(parent)
        self._lock = False
        self._name = None
        self._count = None
        self._busy = False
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

        d = ContourParams()
        self.box = QGroupBox()
        f = QFormLayout(self.box)
        self.axis = QComboBox()
        for key in ("z", "x", "y"):
            self.axis.addItem("", key)
        self.thickness = self._spin(0.1, 500, 0.5, 2, d.thickness)
        self.gap = self._spin(0.0, 500, 0.5, 2, d.gap)
        self.start = self._spin(0.0, 1000, 0.5, 2, d.start)
        self.shape = QComboBox()
        for key in ("exact", "straight"):
            self.shape.addItem("", key)
        self.combine = QCheckBox()
        self.axis_label, self.thickness_label, self.gap_label = QLabel(), QLabel(), QLabel()
        self.start_label, self.shape_label = QLabel(), QLabel()
        f.addRow(self.axis_label, self.axis)
        f.addRow(self.thickness_label, self.thickness)
        f.addRow(self.gap_label, self.gap)
        f.addRow(self.start_label, self.start)
        f.addRow(self.shape_label, self.shape)
        f.addRow(self.combine)
        self.info = QLabel()
        self.info.setObjectName("dim")
        self.info.setWordWrap(True)
        f.addRow(self.info)
        lay.addWidget(self.box)
        lay.addStretch(1)

        self.footer = QWidget()
        foot = QVBoxLayout(self.footer)
        foot.setContentsMargins(10, 6, 10, 10)
        self.apply_btn = QPushButton()
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self.apply_requested)
        foot.addWidget(self.apply_btn)

        for w in (self.thickness, self.gap, self.start):
            w.valueChanged.connect(self._emit)
        for w in (self.axis, self.shape):
            w.currentIndexChanged.connect(self._emit)
        self.combine.toggled.connect(self._emit)
        for w, k in ((self.axis, "contour.axis"), (self.thickness, "contour.thickness"), (self.gap, "contour.gap"),
                     (self.start, "contour.start"), (self.shape, "contour.shape"), (self.combine, "contour.combine"),
                     (self.apply_btn, "contour.apply")):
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

    def _emit(self, *_):
        self.combine.setEnabled(self.gap.value() > 0)  # touching plates cannot share one part
        if not self._lock:
            self.changed.emit()

    def params(self) -> ContourParams:
        return ContourParams(axis=self.axis.currentData(), thickness=self.thickness.value(), gap=self.gap.value(),
                             start=self.start.value(), shape=self.shape.currentData(),
                             combine=self.combine.isChecked() and self.gap.value() > 0)

    def set_target(self, name: str | None) -> None:
        self._name = name
        self.target.setText(t("contour.target", name=name) if name else t("contour.none"))
        self.box.setEnabled(name is not None)
        if name is None:
            self.set_count(None)
        self._update_apply()

    def set_count(self, count: int | None) -> None:
        """Number of plates the current settings give (None: nothing to show)."""
        self._count = count
        if count is None:
            self.info.setText("")
        elif count == 0:
            self.info.setText(t("contour.count_none"))
        else:
            p = self.params()
            self.info.setText(t("contour.count", n=i18n().num(count),
                                pitch=i18n().num(p.thickness + p.gap, "{:.2f}")))
        self._update_apply()

    def _update_apply(self):
        self.apply_btn.setEnabled(self._name is not None and self._count != 0 and not self._busy)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_apply()

    def retranslate(self):
        self.hint.setText(t("contour.hint"))
        self.box.setTitle(t("contour.box"))
        self.axis_label.setText(t("contour.axis"))
        for i, key in enumerate(("z", "x", "y")):
            self.axis.setItemText(i, t("contour.axis_" + key))
        self.thickness_label.setText(t("contour.thickness"))
        self.gap_label.setText(t("contour.gap"))
        self.start_label.setText(t("contour.start"))
        self.shape_label.setText(t("contour.shape"))
        self.shape.setItemText(0, t("contour.shape_exact"))
        self.shape.setItemText(1, t("contour.shape_straight"))
        self.combine.setText(t("contour.combine"))
        self.apply_btn.setText(t("contour.apply"))
        self.target.setText(t("contour.target", name=self._name) if self._name else t("contour.none"))
        self.set_count(self._count)
