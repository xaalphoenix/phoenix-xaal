import manifold3d as m3d
import numpy as np
import pytest

from conftest import from_manifold
from phoenix_stl.core import contour as C
from phoenix_stl.core.analyze import analyze
from phoenix_stl.core.boolean import to_manifold


def slab_volume(mesh, axis, a, b):
    """Volume of the mesh between two axis planes (by boolean, as a reference)."""
    size = [1000.0, 1000.0, 1000.0]
    size[axis] = b - a
    off = [-500.0, -500.0, -500.0]
    off[axis] = a
    return (to_manifold(mesh) ^ m3d.Manifold.cube(size).translate(off)).volume()


def test_plate_ranges():
    r = C.plate_ranges(0, 20, 3, 2)
    assert r == [(0, 3), (5, 8), (10, 13), (15, 18)]
    # shifted: the pattern repeats, so a plate cut by the low end shows up there
    r = C.plate_ranges(0, 20, 3, 2, start=4)
    assert r[0] == pytest.approx((0, 2)) and r[1] == pytest.approx((4, 7)) and r[-1] == pytest.approx((19, 20))
    assert C.plate_ranges(0, 10, 4, 0) == [(0, 4), (4, 8), (8, 10)]
    assert C.plate_ranges(0, 10.05, 5, 0) == [(0, 5), (5, 10)]  # a 0.05 mm sliver is left out
    with pytest.raises(ValueError):
        C.plate_ranges(0, 100, 0.01, 0.01)
    with pytest.raises(ValueError):
        C.plate_ranges(0, 10, 0, 1)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_exact_plates(torus, axis):
    k = C.AXES[axis]
    p = C.ContourParams(axis=axis, thickness=2.0, gap=1.5)
    plates, warnings = C.contour(torus, p)
    assert warnings == []
    lo, hi = torus.bounds[0][k], torus.bounds[1][k]
    ranges = C.plate_ranges(lo, hi, 2.0, 1.5)
    assert [n for n, _ in plates] == list(range(1, len(ranges) + 1))
    for (n, m), (a, b) in zip(plates, ranges):
        assert analyze(m)[0].printable
        assert m.bounds[0][k] == pytest.approx(a, abs=1e-4) and m.bounds[1][k] == pytest.approx(b, abs=1e-4)
        assert m.volume() == pytest.approx(slab_volume(torus, k, a, b), rel=1e-4)


def test_exact_plates_of_a_hollow_model_keep_the_wall(hollow_sphere):
    plates, warnings = C.contour(hollow_sphere, C.ContourParams(thickness=4, gap=0))
    assert warnings == []
    assert sum(m.volume() for _, m in plates) == pytest.approx(hollow_sphere.volume(), rel=1e-5)
    assert all(analyze(m)[0].printable for _, m in plates)


def test_straight_plates(sphere):
    plates, warnings = C.contour(sphere, C.ContourParams(thickness=2.0, gap=2.0, shape="straight"))
    assert warnings == [] and len(plates) == 5
    for n, m in plates:
        assert analyze(m)[0].printable
        z = 0.5 * (m.bounds[0][2] + m.bounds[1][2])
        r = np.sqrt(100 - z * z)  # the sphere's outline at the plate's middle
        assert m.bounds[1][2] - m.bounds[0][2] == pytest.approx(2.0, abs=1e-5)
        assert m.volume() == pytest.approx(np.pi * r * r * 2.0, rel=0.01)
        # straight edges: every vertex is on one of the two faces
        d = np.minimum(np.abs(m.vertices[:, 2] - m.bounds[0][2]), np.abs(m.vertices[:, 2] - m.bounds[1][2]))
        assert d.max() < 1e-5


def test_open_model_is_reported(sphere):
    from phoenix_stl.core.mesh import Mesh
    holed = Mesh(sphere.vertices, sphere.faces[sphere.vertices[sphere.faces][:, :, 0].min(1) < 6])  # open at +X
    _, warnings = C.contour(holed, C.ContourParams(thickness=2, gap=2, shape="straight"))
    assert warnings == ["open_cut"]
    _, warnings = C.contour(holed, C.ContourParams(thickness=2, gap=2))
    assert warnings == ["open_cut"]


def test_preview(sphere):
    segs, count = C.preview(sphere, C.ContourParams(thickness=2, gap=2))
    assert count == 5 and segs.shape[1:] == (2, 3) and len(segs) > 100
    z = np.unique(np.round(segs[:, :, 2], 2))
    assert len(z) == 10  # two faces per plate
    segs, count = C.preview(sphere, C.ContourParams(thickness=2, gap=2, shape="straight"))
    assert count == 5 and len(np.unique(np.round(segs[:, :, 2], 3))) == 10


def test_params_roundtrip():
    p = C.ContourParams(axis="x", thickness=1.5, gap=0.5, start=2, shape="straight", combine=True)
    assert C.ContourParams.from_dict(p.to_dict()) == p
