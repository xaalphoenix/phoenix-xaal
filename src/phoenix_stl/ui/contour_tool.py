"""Contour tab logic: live outline preview of the plates, and cutting them."""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from .. import APP_NAME
from ..core.contour import preview
from . import style
from .i18n import i18n, t

OVERLAY = "contour_lines"


class ContourTool:
    def __init__(self, win):
        self.win = win
        self.panel = win.contour
        self.vp = win.viewport
        self.pid = None
        self._made = set()  # plates just made: no preview on them until a setting changes
        self._shown = False
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._draw)
        self.panel.changed.connect(self._changed)
        self.panel.apply_requested.connect(self.apply)

    def _changed(self):
        self._made.clear()
        self._timer.start()

    def active(self) -> bool:
        return self.win._tab_is(self.panel)

    def refresh(self) -> None:
        if not self.active():
            if self._shown:
                self._shown = False
                self.vp.set_overlay(OVERLAY, None)
            return
        self._shown = True
        part = self.win.parts.selected()
        self.pid = part.id if part is not None else None
        self.panel.set_target(part.name if part is not None else None)
        self._draw()

    def _draw(self):
        part = self.win.parts.parts.get(self.pid)
        if not self.active() or part is None:
            self.vp.set_overlay(OVERLAY, None)
            return
        if self.pid in self._made:
            self.vp.set_overlay(OVERLAY, None)
            self.panel.set_count(None)
            return
        try:
            segs, count = preview(part.preview, self.panel.params(), part.bounds)
        except ValueError:  # more plates than is sensible
            self.vp.set_overlay(OVERLAY, None)
            self.panel.set_count(0)
            return
        self.panel.set_count(count)
        if not len(segs):
            self.vp.set_overlay(OVERLAY, None)
            return
        pts = segs.reshape(-1, 3)
        lines = np.empty((len(segs), 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[:, 1] = np.arange(0, len(pts), 2)
        lines[:, 2] = lines[:, 1] + 1
        self.vp.set_overlay(OVERLAY, pv.PolyData(pts, lines=lines.ravel()), on_top=True, color=style.ACCENT,
                            line_width=1.5)

    def apply(self):
        part = self.win.parts.parts.get(self.pid)
        if part is None:
            return
        self.win.engine.submit("contour", tag={"pid": self.pid}, pid=self.pid, name=part.name,
                               params=self.panel.params().to_dict(), preview_faces=self.win.preview_faces(3))

    def done(self, job, r):
        parent = self.win.parts.parts.get(r["removed"][0]) if r["removed"] else None
        color = parent.color if parent is not None else None
        one = len(r["added"]) == 1
        warned = bool(r.get("warnings"))
        # plates cut from a sound model are sound; straight plates are built closed
        sound = not warned and (job.kwargs["params"]["shape"] == "straight"
                                or (parent is not None and parent.status == "printable"))
        new = self.win._apply_change(r, "action.contour", lambda i, item, old: {
            "color": color if one else None, "status": "printable" if sound else "unknown"})
        if not sound:
            for p in new:
                self.win._analyze(p)
        self._made = {p.id for p in new}
        self.refresh()
        self.win.status("contour.done", n=i18n().num(r.get("plates", len(new))))
        if "open_cut" in (r.get("warnings") or []):
            QMessageBox.information(self.win, APP_NAME, t("contour.warn_open"))
