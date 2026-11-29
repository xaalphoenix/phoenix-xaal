"""UI smoke test (needs a display; run under xvfb-run on Linux)."""
import os
import time

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("DISPLAY") and os.name != "nt",
                                reason="needs a display (use xvfb-run)")


@pytest.fixture
def window(qtbot, tmp_path):
    from PySide6.QtCore import QCoreApplication
    QCoreApplication.setOrganizationName("PHOENIX-test")
    QCoreApplication.setApplicationName("STL Studio test")
    from phoenix_stl.ui import i18n
    i18n.init("en")
    from phoenix_stl.ui.main_window import MainWindow
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()
    yield win
    win.close()


def wait_idle(qtbot, win, timeout=60):
    end = time.time() + timeout
    qtbot.wait(200)
    while win.engine.busy and time.time() < end:
        qtbot.wait(50)
    qtbot.wait(200)


def test_load_cut_export_and_language(window, qtbot, tmp_path, torus):
    from phoenix_stl.core.analyze import analyze
    from phoenix_stl.core.io_stl import load_stl, save_stl
    from phoenix_stl.ui.i18n import i18n

    src = str(tmp_path / "ring.stl")
    save_stl(torus, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    part = window.parts.selected()
    assert part is not None and part.status == "printable"

    window.tabs.setCurrentIndex(0)
    window.cut.offset.setValue(0.5)
    qtbot.wait(100)
    assert window.viewport._section is not None  # live section preview drawn
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    names = sorted(p.name for p in window.parts.parts.values())
    assert names == ["ring_A", "ring_B"]

    window.export.folder.setText(str(tmp_path / "out"))
    window.export.check.setChecked(False)
    window.export.all_btn.click()
    wait_idle(qtbot, window)
    for n in names:
        assert analyze(load_stl(str(tmp_path / "out" / f"{n}.stl")))[0].printable

    i18n().set_language("fa")
    qtbot.wait(100)
    assert window.tabs.tabText(0) == "برش"
    window.help.current = window.cut.tilt1
    window.help._show_popup()
    assert window.help.popup.isVisible() and window.help.popup.title.text() == "چرخش (محور اول)"
    i18n().set_language("en")


def names(win):
    return sorted(p.name for p in win.parts.parts.values())


def test_undo_redo_move_merge(window, qtbot, tmp_path, sphere):
    import numpy as np
    from phoenix_stl.core.io_stl import load_stl, save_stl

    src = str(tmp_path / "ball.stl")
    save_stl(sphere, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    assert names(window) == ["ball"]

    # cut, undo, redo
    window.tabs.setCurrentIndex(0)
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    assert names(window) == ["ball_A", "ball_B"]
    window.undo()
    wait_idle(qtbot, window)
    assert names(window) == ["ball"]
    window.redo()
    wait_idle(qtbot, window)
    assert names(window) == ["ball_A", "ball_B"]

    # move the upper half up by 15 mm and put the group on the bed
    a = next(p for p in window.parts.parts.values() if p.name == "ball_A")
    window.parts.select(a.id)
    window.tabs.setCurrentIndex(window._tab_index[window.move])
    qtbot.wait(50)
    window.move.set_values(offset=[0, 0, 15])
    window._update_move_preview()
    window.move.apply_btn.click()
    wait_idle(qtbot, window)
    moved = next(p for p in window.parts.parts.values() if p.name == "ball_A")
    assert moved.id != a.id and np.isclose(moved.bounds[0][2], a.bounds[0][2] + 15, atol=1e-3)
    window.undo()
    wait_idle(qtbot, window)
    back = next(p for p in window.parts.parts.values() if p.name == "ball_A")
    assert back.id == a.id

    # merge both halves back into one printable ball
    window.tabs.setCurrentIndex(0)
    window.parts.list.selectAll()
    window.merge_selected("union")
    wait_idle(qtbot, window)
    assert len(window.parts.parts) == 1
    merged = window.parts.selected()
    assert merged.status == "printable"
    out = str(tmp_path / "merged.stl")
    window.engine.submit("export", tag={"folder": str(tmp_path)}, items=[(merged.id, out)])
    wait_idle(qtbot, window)
    assert np.isclose(load_stl(out).volume(), sphere.volume(), rtol=1e-4)

    # delete + undo, rename + undo
    window.parts.select(merged.id)
    from unittest import mock
    from PySide6.QtWidgets import QMessageBox
    with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        window.delete_selected()
    assert not window.parts.parts
    window.undo()
    wait_idle(qtbot, window)
    assert len(window.parts.parts) == 1
    item = window.parts.list.item(0)
    item.setText("trophy")
    assert names(window) == ["trophy"]
    window.undo()
    assert names(window) == [merged.name]


def test_grid_curve_freeform_modes(window, qtbot, tmp_path, sphere):
    import numpy as np
    from phoenix_stl.core.io_stl import save_stl

    src = str(tmp_path / "ball.stl")
    save_stl(sphere, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    window.tabs.setCurrentIndex(0)

    # grid: 2 x 1 x 2 pieces; the grid is not carried over to the pieces
    window.cut.mode.setCurrentIndex(1)
    window.cut.counts[0].setValue(2)
    window.cut.counts[2].setValue(2)
    assert len(window.cut.grid_planes) == 2
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    assert names(window) == ["ball_x1_z1", "ball_x1_z2", "ball_x2_z1", "ball_x2_z2"]
    assert all(p.status == "printable" for p in window.parts.parts.values())
    assert window.cut.grid_planes == [] and window.cut.counts[0].value() == 1
    window.undo()
    wait_idle(qtbot, window)

    # curve drawn with clicks in the view
    window.cut.mode.setCurrentIndex(2)
    window.viewport.view("front")
    window._curve_command("draw")
    p = window.parts.selected()
    b = np.asarray(p.bounds)
    c = b.mean(0)
    for x, z in ((b[0][0] - 2, c[2] - 3), (c[0], c[2] + 4), (b[1][0] + 2, c[2] - 3)):
        sx, sy = window.viewport.world_to_display([(x, c[1], z)])[0]
        window._curve_click(sx, sy, False)
    assert window.cut.curve_info.text() == "3 points"
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    assert names(window) == ["ball_A", "ball_B"]
    vols = [window.parts.parts[k].report for k in window.parts.parts]
    assert all(r and r["printable"] for r in vols)
    window.undo()
    wait_idle(qtbot, window)

    # free-form: raise one control point, cut with a joint gap
    window.cut.mode.setCurrentIndex(3)
    qtbot.wait(100)
    window.cut.set_free_height((1, 1), 4.0)
    window.cut.gap.setValue(0.1)
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    assert names(window) == ["ball_A", "ball_B"]
    assert all(p.status == "printable" for p in window.parts.parts.values())


def test_connect_tab(window, qtbot, tmp_path, cube):
    import numpy as np
    from PySide6.QtCore import QSettings
    from phoenix_stl.core.io_stl import save_stl

    QSettings().remove("fit_custom")
    window.conn_tool.printer_changed()

    src = str(tmp_path / "block.stl")
    save_stl(cube, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    window.tabs.setCurrentIndex(0)
    window.cut.offset.setValue(1.0)
    window.cut.apply_btn.click()
    wait_idle(qtbot, window)
    # the two halves are selected after the cut: the joint is found by itself
    window.tabs.setCurrentIndex(window._tab_index[window.conn])
    wait_idle(qtbot, window)
    tool = window.conn_tool
    assert tool.joint is not None and tool.joint["area"] > 399
    assert len(tool.placements) == 2 and all(tool.ok)
    assert window.conn.depth_gap.value() == 0.3 and window.conn.wall.value() == 1.0  # resin defaults

    # add one more by clicking on the face, drag it, then remove it
    window.conn.add_btn.setChecked(True)
    fr = tool.joint["frame"]
    window.viewport.view("top")
    sx, sy = window.viewport.world_to_display([fr.to_world(np.array([[0.0, 0.0, 0.0]]))[0]])[0]
    tool._click(sx, sy, False)
    assert len(tool.placements) == 3 and tool.selected == 2
    tool._select(2)
    tool._drag(2, 3.0 * fr.u)
    assert abs(tool.placements[2].u - 3.0) < 1e-6
    window.conn.remove_btn.click()
    assert len(tool.placements) == 2
    window.conn.add_btn.setChecked(False)

    # magnets: holes only, no pins part
    window.conn.type.setCurrentIndex(2)
    qtbot.wait(100)
    assert len(tool.placements) >= 1
    window.conn.apply_btn.click()
    wait_idle(qtbot, window)
    assert len(window.parts.parts) == 2
    assert all(p.status == "printable" for p in window.parts.parts.values())
    window.undo()
    wait_idle(qtbot, window)

    # dowels make a pins part
    window.parts.list.selectAll()
    wait_idle(qtbot, window)
    window.conn.type.setCurrentIndex(0)
    qtbot.wait(100)
    window.conn.apply_btn.click()
    wait_idle(qtbot, window)
    assert any(p.name.endswith("_pins") for p in window.parts.parts.values())
    assert all(p.status == "printable" for p in window.parts.parts.values())

    # tolerance coupon and saving the best gap
    window.conn.coupon_btn.click()
    wait_idle(qtbot, window)
    assert any(p.name.startswith("tolerance_coupon") for p in window.parts.parts.values())
    holes = window.conn._coupon
    assert len(holes) == 5 and holes[2] == pytest.approx(window.conn.clearance.value())
    window.conn.best.setValue(4)
    window.conn.use_btn.click()
    assert window.conn.clearance.value() == pytest.approx(holes[3])
    from PySide6.QtCore import QSettings
    QSettings().remove("fit_custom")


def test_mold_tab(window, qtbot, tmp_path, sphere):
    from phoenix_stl.core.io_stl import save_stl

    src = str(tmp_path / "ball.stl")
    save_stl(sphere, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    window.tabs.setCurrentIndex(window._tab_index[window.mold])
    wait_idle(qtbot, window)
    tool = window.mold_tool
    assert tool.data is not None and tool.sprue is not None
    assert "ml" in window.mold.info.text()
    # moving the pour marker sticks; changing a setting refreshes the preview
    tool._select(0)
    tool._drag(0, (2.0, 0.0, 0.0))
    assert tool.sprue_user and abs(tool.sprue[0] - tool._drag_base[0] - 2.0) < 1e-6
    before = tool.data["silicone_ml"]
    window.mold.thickness.setValue(3.0)
    qtbot.wait(700)
    wait_idle(qtbot, window)
    assert tool.data["silicone_ml"] < before
    window.mold.quality.setCurrentIndex(0)
    window.mold.build_btn.click()
    wait_idle(qtbot, window)
    names = sorted(p.name for p in window.parts.parts.values())
    assert names == ["ball", "ball_mold_A", "ball_mold_B", "ball_mold_base"]
    assert "3.00" in window.mold.info.text()  # measured thickness after building
    window.undo()
    wait_idle(qtbot, window)
    assert sorted(p.name for p in window.parts.parts.values()) == ["ball"]


def test_decal_tab(window, qtbot, tmp_path, cube):
    import numpy as np

    from phoenix_stl.core.io_stl import save_stl

    src = str(tmp_path / "box.stl")
    save_stl(cube, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    window.tabs.setCurrentIndex(window._tab_index[window.decal])
    qtbot.wait(100)
    tool, panel = window.decal_tool, window.decal
    pid = window.parts.selected_id()
    assert tool.pid == pid and not panel.apply_btn.isEnabled()
    # typed text: the frame keeps the text's proportions
    panel.text.setText("AB")
    assert tool.src is not None and tool.src.shape[1] > tool.src.shape[0]
    panel.size_w.setValue(12)
    assert panel.size_h.value() == pytest.approx(12 * tool.src.shape[0] / tool.src.shape[1], abs=0.1)
    # place it on the top face: a single slanted triangle normal does not tilt the frame
    tool._picked(pid, np.array([1.0, 2.0, 10.0]), np.array([0.1, 0.0, 0.99]))
    assert np.allclose(tool.normal, (0, 0, 1), atol=1e-6) and tool.origin[2] == pytest.approx(10.0)
    assert panel.apply_btn.isEnabled()
    qtbot.wait(100)
    assert "decal_patch" in window.viewport._overlays and "decal_frame" in window.viewport._overlays
    # drag the frame along the surface
    tool._select(0)
    tool._drag(0, (3.0, 0.0, 0.0))
    tool._drag_done()
    assert tool.origin[0] == pytest.approx(4.0) and tool.origin[2] == pytest.approx(10.0)
    panel.detail.setCurrentIndex(2)
    panel.apply_btn.click()
    wait_idle(qtbot, window)
    part = window.parts.selected()
    assert part.id != pid and part.name == "box" and part.status == "printable"
    assert part.bounds[1][2] == pytest.approx(10.8, abs=0.05)
    assert tool.origin is None and not panel.apply_btn.isEnabled()  # a new part: place again
    window.undo()
    wait_idle(qtbot, window)
    assert window.parts.selected_id() == pid and tool.origin is not None  # the frame comes back
    # an image: dark parts of a light picture are the logo
    lum = np.ones((50, 50), np.float32)
    lum[10:40, 10:40] = 0.0
    tool.set_image(lum, name="square.png")
    assert panel.use_image.isChecked() and tool.src[25, 25] == 255 and tool.src[2, 2] == 0
    assert panel.size_h.value() == pytest.approx(panel.size_w.value())


def test_contour_tab_and_tools_menu(window, qtbot, tmp_path, sphere):
    from phoenix_stl.core.io_stl import save_stl

    src = str(tmp_path / "ball.stl")
    save_stl(sphere, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    # every tool is in the Tools menu and switches to its page
    assert len(window.tool_actions) == window.tabs.count() >= 8
    window.tool_actions[window._tab_index[window.contour]].trigger()
    assert window._tab_is(window.contour)
    panel = window.contour
    panel.thickness.setValue(2.0)
    panel.gap.setValue(2.0)
    qtbot.wait(200)
    assert "contour_lines" in window.viewport._overlays and "5" in panel.info.text()
    panel.gap.setValue(0.0)
    assert not panel.combine.isEnabled()  # touching plates stay separate parts
    panel.gap.setValue(2.0)
    panel.apply_btn.click()
    wait_idle(qtbot, window)
    parts = sorted(window.parts.parts.values(), key=lambda p: p.name)
    assert [p.name for p in parts] == [f"ball_c0{i}" for i in range(1, 6)]
    assert all(p.status == "printable" for p in parts)
    assert "contour_lines" not in window.viewport._overlays  # no lines over the fresh plates
    window.undo()
    wait_idle(qtbot, window)
    assert [p.name for p in window.parts.parts.values()] == ["ball"]


def test_hollow_tab_and_repair_save(window, qtbot, tmp_path, sphere, monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from phoenix_stl.core.analyze import analyze
    from phoenix_stl.core.io_stl import load_stl, save_stl

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    src = str(tmp_path / "ball.stl")
    save_stl(sphere, src)
    window.open_files([src])
    wait_idle(qtbot, window)
    window.tabs.setCurrentIndex(window._tab_index[window.hollow])
    tool, panel = window.hollow_tool, window.hollow
    pid = window.parts.selected_id()
    assert tool.pid == pid and panel.apply_btn.isEnabled()
    panel.wall.setValue(1.5)
    panel.auto.setCurrentIndex(1)
    # one hole by hand on the side, shown as a marker that can be removed again
    tool._picked(pid, np.array([10.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    tool._picked(pid, np.array([0.0, 10.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert len(tool.drains) == 2 and panel.remove_btn.isEnabled()
    tool.remove()
    assert len(tool.drains) == 1 and window.viewport._handles["owner"] == "hollow"
    panel.apply_btn.click()
    wait_idle(qtbot, window)
    part = window.parts.selected()
    assert part.id != pid and part.status == "printable" and tool.drains == []
    assert "1.50" in panel.info.text() and "2" in panel.info.text()  # measured wall; two drain holes
    panel.look.setChecked(True)
    assert window.viewport.actors[part.id].GetMapper().GetClippingPlanes().GetNumberOfItems() == 1
    # leaving the tab ends the cut-open view; the Repair tab saves the part straight to a file
    window.tabs.setCurrentIndex(window._tab_index[window.repair])
    assert window.viewport.actors[part.id].GetMapper().GetClippingPlanes() is None or \
        window.viewport.actors[part.id].GetMapper().GetClippingPlanes().GetNumberOfItems() == 0
    out = str(tmp_path / "saved" / "hollow_ball")
    (tmp_path / "saved").mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (out, "STL (*.stl)"))
    window.repair.save_btn.click()
    wait_idle(qtbot, window)
    saved = load_stl(out + ".stl")
    assert analyze(saved)[0].printable and saved.n_faces == part.n_faces
    window.undo()
    wait_idle(qtbot, window)
    assert window.parts.selected_id() == pid


def test_rebuild_tab(window, qtbot, tmp_path, sphere, monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QMessageBox

    from phoenix_stl.core.io_stl import save_stl
    from phoenix_stl.core.mesh import Mesh

    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.Ok)
    other = Mesh(sphere.vertices + np.array([8, 0, 0], np.float32), sphere.faces)
    src = str(tmp_path / "twins.stl")
    save_stl(Mesh.concatenate([sphere, other]), src)  # two balls pushed through each other
    window.open_files([src])
    wait_idle(qtbot, window)
    pid = window.parts.selected_id()
    # the Repair tab points to the Rebuild tool
    window.tabs.setCurrentIndex(window._tab_index[window.repair])
    window.repair.rebuild_requested.emit()
    assert window._tab_is(window.rebuild)
    panel = window.rebuild
    assert panel.apply_btn.isEnabled() and "0.1" in panel.voxel.currentText()  # finest size for a small model
    assert panel.estimate.text() != ""
    panel.voxel.setCurrentIndex(4)  # 0.5 mm
    panel.smooth.setCurrentIndex(1)
    panel.apply_btn.click()
    wait_idle(qtbot, window)
    part = window.parts.selected()
    assert part.id != pid and part.status == "printable" and part.report["shells"] == 1
    assert "0.5" in panel.info.text()
    window.undo()
    wait_idle(qtbot, window)
    assert window.parts.selected_id() == pid
