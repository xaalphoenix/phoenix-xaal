"""Rebuild tab logic: which part, its size for the estimate, running the rebuild."""
from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from .. import APP_NAME
from .i18n import i18n, t


class RebuildTool:
    def __init__(self, win):
        self.win = win
        self.panel = win.rebuild
        self.pid = None
        self._keep_choice = False  # the selection is changing to a part we just rebuilt
        self._results = {}  # pid of a rebuilt part -> info
        self.panel.apply_requested.connect(self.apply)

    def active(self) -> bool:
        return self.win._tab_is(self.panel)

    def refresh(self) -> None:
        if not self.active():
            return
        part = self.win.parts.selected()
        pid = part.id if part is not None else None
        changed = pid != self.pid
        self.pid = pid
        if part is None:
            self.panel.set_target(None)
            self.panel.set_info(None)
            return
        area = (part.report or {}).get("area") or part.preview.area()
        b = part.bounds
        size = [b[1][k] - b[0][k] for k in range(3)]
        # a fresh model gets a detail size suggested; a rebuilt one keeps what was chosen
        self.panel.set_target(part.name, area, size,
                              suggest=changed and not self._keep_choice and pid not in self._results)
        if changed:
            self.panel.set_info(self._results.get(pid))

    def apply(self):
        part = self.win.parts.parts.get(self.pid)
        if part is None:
            return
        self.win.engine.submit("rebuild", tag={"pid": self.pid}, pid=self.pid, name=part.name,
                               params=self.panel.params().to_dict(), preview_faces=self.win.preview_faces())

    def done(self, job, r):
        def meta(i, item, old):
            o = old[0] if old else None
            return {"color": o.color if o else None, "status": "unknown", "extra": dict(o.extra) if o else {}}
        self._keep_choice = True
        new = self.win._apply_change(r, "action.rebuild", meta=meta)
        self._keep_choice = False
        info = r.get("info") or {}
        for p in new:
            self._results[p.id] = info
            self.win._analyze(p)
        self.refresh()
        self.panel.set_info(info)
        n = i18n().num
        self.win.status("rebuild.done", tris=n(info.get("triangles", 0)))
        notes = []
        crossings = max(info.get("crossings", 0), 1)
        if info.get("thin", 0) > 0.01 * crossings:
            notes.append(t("rebuild.warn_thin", v=n(info.get("voxel", 0.0), "{:g}")))
        if info.get("open_columns", 0) > 0.002 * crossings:
            notes.append(t("rebuild.warn_open"))
        if notes:
            QMessageBox.information(self.win, APP_NAME, "\n\n".join(notes))
