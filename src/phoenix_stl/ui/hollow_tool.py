"""Hollow tab logic: drain markers placed by clicking, the cut-open view, hollowing."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QMessageBox

from .. import APP_NAME
from .i18n import i18n, t

DRAIN = "#4aa3ff"


class HollowTool:
    def __init__(self, win):
        self.win = win
        self.panel = win.hollow
        self.vp = win.viewport
        self.pid = None
        self.drains = []  # [(x, y, z, nx, ny, nz)] placed by hand on the current part
        self.selected = None
        self._results = {}  # pid of a hollowed part -> measured info
        self._shown = False
        self._look = False
        p = self.panel
        p.add_drain_toggled.connect(self.set_add_mode)
        p.remove_requested.connect(self.remove)
        p.look_inside_toggled.connect(self.set_look)
        p.apply_requested.connect(self.apply)

    def active(self) -> bool:
        return self.win._tab_is(self.panel)

    def refresh(self) -> None:
        if not self.active():
            if self._shown:
                self._shown = False
                self.set_add_mode(False)
                self.vp.set_clip(None)
                if self.vp._handles is not None and self.vp._handles.get("owner") == "hollow":
                    self.vp.set_handles(None)
            return
        self._shown = True
        part = self.win.parts.selected()
        pid = part.id if part is not None else None
        if pid != self.pid:
            self.pid = pid
            self.drains, self.selected = [], None
            self.set_add_mode(False)
            self.panel.set_target(part.name if part is not None else None)
            self.panel.set_info(self._results.get(pid))
        self._draw()

    # -- drains placed by hand ----------------------------------------------------------
    def set_add_mode(self, on: bool):
        on = bool(on and self.active() and self.pid is not None)
        self.panel.set_add_mode(on)
        if on:
            self.vp.pick_surface(self._picked)
        else:
            self.vp.cancel_pick()

    def _picked(self, pid, point, normal):
        if pid == self.pid:
            n = np.asarray(normal, float)
            n /= max(np.linalg.norm(n), 1e-12)
            self.drains.append(tuple(float(x) for x in (*point, *n)))
            self.selected = len(self.drains) - 1
            self._draw()
        if self.panel.add_btn.isChecked():
            self.vp.pick_surface(self._picked)  # keep adding until the button is released

    def _select(self, i):
        self.selected = i
        self._draw()

    def remove(self):
        if self.selected is not None and self.selected < len(self.drains):
            del self.drains[self.selected]
        self.selected = None
        self._draw()

    # -- view ---------------------------------------------------------------------------
    def set_look(self, on: bool):
        self._look = bool(on)
        self.panel.set_look(self._look)
        self._draw()

    def _draw(self):
        part = self.win.parts.parts.get(self.pid)
        mine = self.vp._handles is not None and self.vp._handles.get("owner") == "hollow"
        if not self.active() or part is None:
            self.vp.set_clip(None)
            if mine:
                self.vp.set_handles(None)
            return
        if self._look:
            b = np.asarray(part.bounds, float)
            self.vp.set_clip(self.pid, b.mean(0), (0.0, -1.0, 0.0))  # the front half is hidden
        else:
            self.vp.set_clip(None)
        pts = np.array([d[:3] for d in self.drains], float).reshape(-1, 3)
        if not len(pts):
            if mine:
                self.vp.set_handles(None)
        else:
            if not mine:
                self.vp.set_handles(pts, on_select=self._select)
                self.vp._handles["owner"] = "hollow"
            self.vp.update_handles(pts, self.selected, [DRAIN] * len(pts))
        self.panel.set_manual(len(self.drains), self.selected is not None)

    # -- hollowing ------------------------------------------------------------------------
    def apply(self):
        part = self.win.parts.parts.get(self.pid)
        if part is None:
            return
        self.set_add_mode(False)
        self.win.engine.submit("hollow", tag={"pid": self.pid}, pid=self.pid, name=part.name,
                               params=self.panel.params(self.drains).to_dict(),
                               preview_faces=self.win.preview_faces())

    def done(self, job, r):
        def meta(i, item, old):
            o = old[0] if old else None
            return {"color": o.color if o else None, "status": "unknown", "extra": dict(o.extra) if o else {}}
        new = self.win._apply_change(r, "action.hollow", meta=meta)
        info = r.get("info") or {}
        for p in new:
            self._results[p.id] = info
            self.win._analyze(p)
        self.refresh()
        self.panel.set_info(info)
        n = i18n().num
        self.win.status("hollow.done", min=n(info.get("wall_min", 0.0), "{:.2f}"),
                        max=n(info.get("wall_max", 0.0), "{:.2f}"))
        notes = []
        if info.get("drains_missed"):
            notes.append(t("hollow.warn_missed", n=n(info["drains_missed"])))
        if info.get("cavities", 1) > max(1, info.get("drains", 0)) or not info.get("drains"):
            notes.append(t("hollow.warn_closed", n=n(info.get("cavities", 1))))
        if notes:
            QMessageBox.information(self.win, APP_NAME, "\n\n".join(notes))
