import manifold3d as m3d
import numpy as np
import pytest

from conftest import from_manifold
from phoenix_stl.core import hollow as H
from phoenix_stl.core.analyze import analyze
from phoenix_stl.core.sdf import DistanceField


@pytest.fixture
def ball():
    return from_manifold(m3d.Manifold.sphere(15, 96))


def test_signed_field_measures_depth_inside(ball):
    f = DistanceField.build(ball, 0.75, pad=1.5, signed=True)
    f.refine([-3.0], band=1.5)
    g = f.grid
    k = np.argwhere(np.abs(f.dist + 3.0) < 0.5)  # voxels about 3 mm below the surface
    r = np.linalg.norm(g.points(k), axis=1)
    assert len(k) > 1000
    assert np.abs((15.0 - r) + f.dist[tuple(k.T)]).max() < 0.03  # depth = 15 - radius, to mesh accuracy
    # the unsigned field keeps 0 inside (mold and connectors rely on it)
    assert DistanceField.build(ball, 1.5, pad=3).dist[f.inside.shape[0] // 4, 0, 0] >= 0


def test_hollow_keeps_the_outside_and_makes_an_exact_wall(ball):
    out, info = H.hollow(ball, H.HollowParams(wall=2.0))
    rep = analyze(out)[0]
    assert rep.printable and rep.shells == 2
    assert info["wall_min"] == pytest.approx(2.0, abs=0.005) and info["wall_max"] == pytest.approx(2.0, abs=0.005)
    assert info["cavities"] == 1 and info["drains"] == 0
    # the model's own triangles are untouched
    assert np.array_equal(out.vertices[:ball.n_vertices], ball.vertices)
    assert np.array_equal(out.faces[:ball.n_faces], ball.faces)
    inner = 4 / 3 * np.pi * 13 ** 3
    assert info["volume_after"] == pytest.approx(ball.volume() - inner, rel=0.01)


def test_automatic_drains_open_the_cavity_at_its_lowest_point(ball):
    out, info = H.hollow(ball, H.HollowParams(wall=2.0, auto_drains=2, drain_diameter=3.0))
    rep = analyze(out)[0]
    assert rep.printable and rep.shells == 1 and info["drains"] == 2  # the cavity now joins the outside
    v = out.vertices
    # a hole of 3 mm straight up at the bottom
    rim = v[(np.hypot(v[:, 0], v[:, 1]) < 2.5) & (np.linalg.norm(v, axis=1) < 14.9)
            & (np.linalg.norm(v, axis=1) > 13.1) & (v[:, 2] < 0)]
    assert len(rim) == 0  # nothing left where the hole goes through the wall
    closed, _ = H.hollow(ball, H.HollowParams(wall=2.0))
    assert 20 < closed.volume() - out.volume() < 60  # two holes of 3 mm through a 2 mm wall, a bit slanted


def test_drains_placed_by_hand(ball):
    p = H.HollowParams(wall=2.0, drains=[(15.0, 0.0, 0.0, 1.0, 0.0, 0.0)], drain_diameter=4.0)
    out, info = H.hollow(ball, p)
    assert analyze(out)[0].printable and info["drains"] == 1 and info["drains_missed"] == 0
    # over a place with no hollow behind it: left out
    rod = from_manifold(m3d.Manifold.sphere(15, 96) + m3d.Manifold.cylinder(30, 1.5, 1.5, 48).translate((0, 0, 10)))
    p = H.HollowParams(wall=2.0, drains=[(0.0, 0.0, 40.0, 0.0, 0.0, 1.0)])
    out, info = H.hollow(rod, p)
    assert info["drains"] == 0 and info["drains_missed"] == 1 and analyze(out)[0].printable


def test_already_hollow_model(hollow_sphere):
    # shells 10 and 8 mm: the old inside is dropped, the new wall is 1.2 everywhere
    out, info = H.hollow(hollow_sphere, H.HollowParams(wall=1.2))
    assert info["removed_shells"] == 1 and analyze(out)[0].printable
    assert info["wall_min"] == pytest.approx(1.2, abs=0.005) and info["wall_max"] == pytest.approx(1.2, abs=0.005)
    with pytest.raises(H.NoCavity):  # kept as it is, its 2 mm wall has no room for another hollow
        H.hollow(hollow_sphere, H.HollowParams(wall=1.2, solidify=False))


def test_solidify(hollow_sphere, sphere):
    solid, removed = H.solidify(hollow_sphere)
    assert removed == 1 and solid.volume() == pytest.approx(4 / 3 * np.pi * 1000, rel=0.01)
    assert analyze(solid)[0].shells == 1
    same, removed = H.solidify(sphere)
    assert removed == 0 and same is sphere


def test_too_thin_and_small_hollows(ball):
    with pytest.raises(H.NoCavity):
        H.hollow(from_manifold(m3d.Manifold.cube((30, 30, 3), True)), H.HollowParams(wall=2.0))
    # two balls joined by a thin bar: two separate hollows, each gets its own drains
    two = from_manifold(m3d.Manifold.sphere(10, 64) + m3d.Manifold.sphere(10, 64).translate((30, 0, 0))
                        + m3d.Manifold.cylinder(30, 1.5, 1.5, 32).rotate((0, 90, 0)))
    out, info = H.hollow(two, H.HollowParams(wall=2.0, auto_drains=1))
    assert info["cavities"] == 2 and info["drains"] == 2 and analyze(out)[0].printable


def test_voxel_size_and_params():
    b = np.array([[0, 0, 0], [100, 100, 100.0]])
    assert H.voxel_size(b, 2.0) == pytest.approx(0.5)
    assert H.voxel_size(b, 2.0, "fine") == pytest.approx(2 / 6)
    assert 0.5 < H.voxel_size(b, 2.0, budget=60_000_000) <= 1.0  # coarser when memory is short
    with pytest.raises(MemoryError):
        H.voxel_size(b, 2.0, budget=1_000_000)
    p = H.HollowParams(wall=1.5, drains=[(1.0, 2.0, 3.0, 0.0, 0.0, 1.0)], auto_drains=1)
    assert H.HollowParams.from_dict(p.to_dict()).to_dict() == p.to_dict()
