"""Tool pages chosen from rows of buttons (a tab bar that wraps instead of scrolling)."""
from __future__ import annotations

from PySide6.QtCore import QSize, Signal
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget

COLUMNS = 5
WIDTH = 400  # the same for every page, so the column does not jump when switching tools


class ToolTabs(QWidget):
    """The part of QTabWidget's interface the window uses, with the tabs laid out in rows."""
    currentChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.bar = QWidget()
        self.bar.setObjectName("toolBar")
        self._grid = QGridLayout(self.bar)
        self._grid.setContentsMargins(6, 6, 6, 4)
        self._grid.setSpacing(4)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self.setCurrentIndex)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        lay.addWidget(self.bar)
        lay.addWidget(self.stack, 1)

    def sizeHint(self) -> QSize:
        return QSize(WIDTH, super().sizeHint().height())

    def addTab(self, page: QWidget, text: str) -> int:
        i = self.stack.addWidget(page)
        b = QToolButton()
        b.setObjectName("toolTab")
        b.setCheckable(True)
        b.setText(text)
        b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._group.addButton(b, i)
        self._grid.addWidget(b, i // COLUMNS, i % COLUMNS)
        if i == 0:
            b.setChecked(True)
        return i

    def count(self) -> int:
        return self.stack.count()

    def currentIndex(self) -> int:
        return self.stack.currentIndex()

    def setCurrentIndex(self, i: int) -> None:
        if not 0 <= i < self.count() or i == self.stack.currentIndex():
            return
        self._group.button(i).setChecked(True)
        self.stack.setCurrentIndex(i)
        self.currentChanged.emit(i)

    def setTabText(self, i: int, text: str) -> None:
        self._group.button(i).setText(text)

    def tabText(self, i: int) -> str:
        return self._group.button(i).text()
