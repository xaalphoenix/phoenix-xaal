import manifold3d as m3d
import numpy as np
import pytest
from scipy.spatial import cKDTree

from conftest import from_manifold
from phoenix_stl.core import rebuild as R
from phoenix_stl.core.analyze import analyze
from phoenix_stl.core.mesh import Mesh
from phoenix_stl.core.sdf import DistanceField, surface_samples


def distance_to(mesh, pts):
    """Exact distance from points to a mesh's surface."""
    s, tid = surface_samples(mesh, 0.5)
    fld = DistanceField(None, None, None, cKDTree(s), tid, mesh.vertices.astype(np.float64)[mesh.faces])
    return fld.closest(np.asarray(pts, np.float64))[0]


@pytest.fixture
def small_tiles(monkeypatch):
    monkeypatch.setattr(R, "TILE_NODES", 150_000)  # many tiles even on small test models


def test_overlapping_shells_become_one_solid(small_tiles):
    a = m3d.Manifold.sphere(10, 96)
    b = m3d.Manifold.sphere(10, 96).translate((12, 0, 0))
    two = Mesh.concatenate([from_manifold(a), from_manifold(b)])  # pushed through each other, not joined
    assert not analyze(two)[0].printable or analyze(two)[0].shells == 2
    out, info = R.rebuild(two, R.RebuildParams(voxel=0.4))
    rep = analyze(out)[0]
    assert rep.printable and rep.shells == 1
    assert out.volume() == pytest.approx((a + b).volume(), rel=0.003)
    # the faces that were inside the other ball are gone: nothing of the new surface is in there
    v = out.vertices.astype(np.float64)
    inside_both = (np.linalg.norm(v, axis=1) < 9.5) | (np.linalg.norm(v - (12, 0, 0), axis=1) < 9.5)
    assert not inside_both.any()
    assert info["open_columns"] == 0


def test_surface_and_detail_are_kept(small_tiles, torus):
    out, info = R.rebuild(torus, R.RebuildParams(voxel=0.3))
    assert analyze(out)[0].printable
    assert distance_to(torus, out.vertices).max() < 1e-4  # new vertices lie on the original surface
    assert distance_to(out, torus.vertices).max() < 0.1  # and nothing of the original is far from the new one
    assert out.volume() == pytest.approx(torus.volume(), rel=0.002)
    assert out.n_faces == info["triangles"]
    assert 0.5 < out.n_faces / R.estimate(torus.area(), torus.size, 0.3)["triangles"] < 1.6


def test_tiles_join_without_seams(torus, monkeypatch):
    one, _ = R.rebuild(torus, R.RebuildParams(voxel=0.5))
    monkeypatch.setattr(R, "TILE_NODES", 60_000)
    many, _ = R.rebuild(torus, R.RebuildParams(voxel=0.5))
    assert analyze(many)[0].printable and many.n_faces == one.n_faces
    assert many.volume() == pytest.approx(one.volume(), rel=1e-6)


def test_hollow_and_inside_out_models(small_tiles, hollow_sphere, sphere):
    out, _ = R.rebuild(hollow_sphere, R.RebuildParams(voxel=0.4))
    rep = analyze(out)[0]
    assert rep.printable and rep.shells == 2  # the cavity is kept
    assert out.volume() == pytest.approx(hollow_sphere.volume(), rel=0.01)
    flipped = Mesh(sphere.vertices, sphere.faces[:, ::-1])
    out, _ = R.rebuild(flipped, R.RebuildParams(voxel=0.5))
    assert analyze(out)[0].printable and out.volume() == pytest.approx(sphere.volume(), rel=0.01)


def test_smoothing_rounds_a_low_poly_ball_and_keeps_its_volume():
    low = from_manifold(m3d.Manifold.sphere(20, 10))  # 72 flat faces
    spread = {}
    for mode in ("none", "strong"):
        out, info = R.rebuild(low, R.RebuildParams(voxel=0.6, smooth=mode))
        assert analyze(out)[0].printable
        assert out.volume() == pytest.approx(low.volume(), rel=0.01)
        r = np.linalg.norm(out.vertices, axis=1)
        spread[mode] = r.max() - r.min()
    assert spread["strong"] < 0.5 * spread["none"]  # corners in, flats out: closer to a ball
    assert R.smoothing_iterations(0) == 0 and R.smoothing_iterations(3) > R.smoothing_iterations(1.5) > 0


def test_limits_and_estimates():
    big = from_manifold(m3d.Manifold.cube((300, 300, 300), True))
    with pytest.raises(R.TooBig):
        R.rebuild(big, R.RebuildParams(voxel=0.1))
    assert R.suggest_voxel(1000.0) == 0.1 and R.suggest_voxel(60_000.0) == 0.2 and R.suggest_voxel(5e7) == 1.0
    e = R.estimate(60_000.0, (170, 170, 55), 0.2)
    assert 3e6 < e["triangles"] < 6e6 and e["seconds"] > 10
    p = R.RebuildParams(voxel=0.3, smooth="light")
    assert R.RebuildParams.from_dict(p.to_dict()) == p
