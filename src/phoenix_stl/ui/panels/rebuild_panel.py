"""Rebuild surface settings: detail (voxel size) and smoothing."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget

from ...core.rebuild import MAX_TRIANGLES, RebuildParams, estimate, suggest_voxel
from ..i18n import i18n, t

VOXELS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)
SMOOTH = ("none", "light", "medium", "strong")


class RebuildPanel(QWidget):
    apply_requested = Signal()

    def __init__(self, help_register, parent=None):
        super().__init__(parent)
        self._name = None
        self._busy = False
        self._area = 0.0
        self._size = (0.0, 0.0, 0.0)
        self._info = None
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

        self.box = QGroupBox()
        f = QFormLayout(self.box)
        self.voxel = QComboBox()
        for v in VOXELS:
            self.voxel.addItem("", v)
        self.voxel.setCurrentIndex(2)
        self.smooth = QComboBox()
        for key in SMOOTH:
            self.smooth.addItem("", key)
        self.voxel_label, self.smooth_label = QLabel(), QLabel()
        f.addRow(self.voxel_label, self.voxel)
        f.addRow(self.smooth_label, self.smooth)
        self.estimate = QLabel()
        self.estimate.setObjectName("dim")
        self.estimate.setWordWrap(True)
        f.addRow(self.estimate)
        lay.addWidget(self.box)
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

        self.voxel.currentIndexChanged.connect(self._update_estimate)
        self.smooth.currentIndexChanged.connect(self._update_estimate)
        for w, k in ((self.voxel, "rebuild.voxel"), (self.smooth, "rebuild.smooth"), (self.apply_btn, "rebuild.apply")):
            help_register(w, k)
        self.retranslate()
        self.set_target(None)

    def params(self) -> RebuildParams:
        return RebuildParams(voxel=self.voxel.currentData(), smooth=self.smooth.currentData())

    def set_target(self, name: str | None, area: float = 0.0, size=(0.0, 0.0, 0.0), suggest: bool = False) -> None:
        """The part to rebuild, with its surface area and size (for the estimate)."""
        self._name, self._area, self._size = name, float(area), tuple(size)
        self.target.setText(t("rebuild.target", name=name) if name else t("rebuild.none"))
        self.box.setEnabled(name is not None)
        if name is not None and suggest and area > 0:
            self.voxel.setCurrentIndex(VOXELS.index(suggest_voxel(area, choices=VOXELS)))
        self._update_estimate()

    def _too_big(self) -> bool:
        return self._area > 0 and estimate(self._area, self._size, self.voxel.currentData())["triangles"] > MAX_TRIANGLES

    def _update_estimate(self, *_):
        n = i18n().num
        if self._name is None or self._area <= 0:
            self.estimate.setText("")
        else:
            e = estimate(self._area, self._size, self.voxel.currentData())
            if self._too_big():
                self.estimate.setText(t("rebuild.too_big"))
            else:
                secs = e["seconds"]
                time_text = (t("rebuild.minutes", m=n(secs / 60.0, "{:.0f}")) if secs >= 90
                             else t("rebuild.seconds", s=n(max(5, round(secs / 5) * 5))))
                self.estimate.setText(t("rebuild.estimate", tris=n(e["triangles"] / 1e6, "{:.1f}"), time=time_text))
        self._update_apply()

    def set_info(self, info: dict | None) -> None:
        self._info = info
        if not info:
            self.info.setText("")
            return
        n = i18n().num
        before, after = info.get("volume_before", 0.0) / 1000.0, info["volume"] / 1000.0
        lines = [t("rebuild.result", tris=n(info["triangles"]), voxel=n(info["voxel"], "{:g}")),
                 t("rebuild.result_volume", before=n(before, "{:.2f}"), after=n(after, "{:.2f}"))]
        self.info.setText("\n".join(lines))

    def _update_apply(self):
        self.apply_btn.setEnabled(self._name is not None and not self._busy and not self._too_big())

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_apply()

    def retranslate(self):
        self.hint.setText(t("rebuild.hint"))
        self.box.setTitle(t("rebuild.box"))
        self.voxel_label.setText(t("rebuild.voxel"))
        for i, v in enumerate(VOXELS):
            self.voxel.setItemText(i, t("rebuild.voxel_item", v=i18n().num(v, "{:g}")))
        self.smooth_label.setText(t("rebuild.smooth"))
        for i, key in enumerate(SMOOTH):
            self.smooth.setItemText(i, t("rebuild.smooth_" + key))
        self.apply_btn.setText(t("rebuild.apply"))
        self.target.setText(t("rebuild.target", name=self._name) if self._name else t("rebuild.none"))
        self._update_estimate()
        self.set_info(self._info)
