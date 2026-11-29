"""Hollowing: a wall of a set thickness, the inside empty, optional drain holes.

The model's own surface is kept as it is. The cavity is the surface at the
wall's depth below it (from a signed distance field, vertices moved to the
exact depth), turned inside out and added to the model; nothing is cut unless
drain holes are asked for.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import manifold3d as m3d
import numpy as np

from .analyze import Topology, edge_info, vertex_components
from .boolean import from_manifold, to_manifold
from .mesh import Mesh, report
from .repair import _nesting_depth
from .sdf import DistanceField, estimate_bytes, iso_surface

DETAIL = {"draft": 3.0, "normal": 4.0, "fine": 6.0}  # voxels across the wall
MIN_VOXEL = 0.1
DRAIN_OUT = 1.0  # how far a drain cylinder starts outside the surface


@dataclass
class HollowParams:
    wall: float = 2.0
    detail: str = "normal"
    solidify: bool = True  # an already hollow model: drop its old inside first
    drains: list = field(default_factory=list)  # [(x, y, z, nx, ny, nz)]: surface point, outward normal
    auto_drains: int = 0  # holes drilled up into the lowest places of every cavity
    drain_diameter: float = 3.5
    min_cavity: float = 100.0  # mm³; smaller separate hollows are left solid

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HollowParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class NoCavity(ValueError):
    """The model is nowhere thick enough for a cavity with this wall."""


def solidify(mesh: Mesh, progress=None) -> tuple[Mesh, int]:
    """The model without the shells that lie inside other shells (old cavities).

    Returns (mesh, shells removed). A cavity that is open to the outside is part
    of the outer shell and stays.
    """
    topo = Topology.of(mesh, progress)
    if topo.n_shells < 2:
        return mesh, 0
    depth = _nesting_depth(mesh, topo.face_shell, topo.n_shells, topo.shell_volumes())
    inner = depth > 0  # -1 (not determined) is kept
    if not inner.any():
        return mesh, 0
    return Mesh(mesh.vertices, mesh.faces[~inner[topo.face_shell]]).compact(), int(inner.sum())


def voxel_size(bounds, wall: float, detail: str = "normal", budget: int | None = None) -> float:
    """Voxel size for the cavity: a few voxels across the wall, coarser if memory is short."""
    h = max(wall / DETAIL.get(detail, 4.0), MIN_VOXEL)
    if budget is not None:
        while estimate_bytes(bounds, h, 2 * h) > budget:
            h *= 1.15
            if h > 0.5 * wall:
                raise MemoryError("the cavity grid does not fit in memory")
    return h


def _components(mesh: Mesh) -> list[Mesh]:
    e = edge_info(mesh)
    n, labels = vertex_components(mesh.n_vertices, e.lo, e.hi)
    if n <= 1:
        return [mesh]
    fl = labels[mesh.faces[:, 0]]
    return [Mesh(mesh.vertices, mesh.faces[fl == i]).compact() for i in np.unique(fl)]


def cavity(mesh: Mesh, wall: float, h: float, min_volume: float = 0.0, progress=None):
    """(cavities, field): closed surfaces `wall` below the model's surface, facing outward."""
    fld = DistanceField.build(mesh, h, pad=2 * h, progress=lambda f, m: report(progress, 0.8 * f, m), signed=True)
    fld.refine([-wall], band=2 * h)
    report(progress, 0.85, "Shaping the cavity")
    cav = iso_surface(fld.dist + np.float32(wall), fld.grid)
    if cav.n_faces == 0:
        return [], fld
    cav = fld.snap(cav, [wall])
    parts = [c for c in _components(cav) if c.volume() >= min_volume]
    report(progress, 1.0, "Shaping the cavity")
    return parts, fld


def _march(fld: DistanceField, point, direction, reached, reach: float) -> float | None:
    """Distance from `point` along `direction` to the first place where reached(field value) holds."""
    g = fld.grid
    step = 0.5 * g.h
    t = step * np.arange(1, int(reach / step) + 1)
    pts = np.asarray(point, float)[None, :] + t[:, None] * np.asarray(direction, float)[None, :]
    idx = np.round((pts - g.origin) / g.h).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(g.shape)), axis=1)
    d = np.full(len(t), np.inf)  # beyond the grid: outside the model
    d[ok] = fld.dist[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    hit = np.nonzero(reached(d))[0]
    return float(t[hit[0]]) if len(hit) else None


def _cylinder(start, direction, length: float, r: float) -> m3d.Manifold:
    w = np.asarray(direction, float)
    w = w / np.linalg.norm(w)
    helper = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(helper, w)
    u /= np.linalg.norm(u)
    m = np.zeros((3, 4))
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = u, np.cross(w, u), w, np.asarray(start, float)
    segs = max(24, int(math.ceil(2 * math.pi * r / 0.25)))
    return m3d.Manifold.cylinder(length, r, r, segs).transform(m)


def drain_cutters(fld: DistanceField, drains, diameter: float, wall: float):
    """(cylinders from outside into the cavity at the given surface points, drains that found no cavity)."""
    cyls, missed = [], 0
    r = 0.5 * diameter
    reach = 6 * wall + 10
    for d in drains:
        p, n = np.asarray(d[:3], float), np.asarray(d[3:6], float)
        n /= max(np.linalg.norm(n), 1e-12)
        depth = _march(fld, p, -n, lambda v: v <= -(wall + 0.75 * fld.grid.h), reach)
        if depth is None:
            missed += 1
            continue
        cyls.append(_cylinder(p + DRAIN_OUT * n, -n, DRAIN_OUT + depth + max(1.0, r), r))
    return cyls, missed


def auto_drain_cutters(fld: DistanceField, cavities, count: int, diameter: float, wall: float):
    """Cylinders drilled straight up into the lowest places of each cavity (resin runs out there).

    The second hole of a cavity, which lets air in, is put as far from the first
    as the cavity's lower part allows.
    """
    cyls = []
    if count < 1:
        return cyls
    r = 0.5 * diameter
    reach = 6 * wall + 10
    down = np.array([0.0, 0.0, -1.0])
    for cav in cavities:
        v = cav.vertices.astype(np.float64)
        z0, z1 = v[:, 2].min(), v[:, 2].max()
        picks = [v[np.argmin(v[:, 2])]]
        low = v[v[:, 2] <= z0 + 0.25 * (z1 - z0)]
        while len(picks) < count:
            far = np.min([np.linalg.norm(low[:, :2] - q[:2], axis=1) for q in picks], axis=0)
            if far.max() < 3 * diameter:
                break
            picks.append(low[np.argmax(far)])
        for q in picks:
            out = _march(fld, q, down, lambda d: d >= 0.5 * fld.grid.h, reach)
            if out is not None:
                cyls.append(_cylinder(q + np.array([0, 0, max(1.0, r)]), down, max(1.0, r) + out + DRAIN_OUT, r))
    return cyls


def hollow(mesh: Mesh, p: HollowParams, progress=None, budget: int | None = None) -> tuple[Mesh, dict]:
    """The model with an even wall and an empty inside. Returns (mesh, info)."""
    info = {"removed_shells": 0}
    if p.solidify:
        mesh, info["removed_shells"] = solidify(mesh, lambda f, m: report(progress, 0.1 * f, m))
    solid_volume = mesh.volume()
    h = voxel_size(mesh.bounds, p.wall, p.detail, budget)
    cavs, fld = cavity(mesh, p.wall, h, p.min_cavity, lambda f, m: report(progress, 0.1 + 0.6 * f, m))
    if not cavs:
        raise NoCavity("no cavity")
    report(progress, 0.72, "Shaping the cavity")
    inner = Mesh.concatenate(cavs)
    depth = fld.exact(inner.vertices)
    out = Mesh.concatenate([mesh, Mesh(inner.vertices, inner.faces[:, ::-1])])
    info.update(voxel=h, cavities=len(cavs), wall_min=float(depth.min()), wall_max=float(depth.max()),
                volume_before=solid_volume, volume_after=out.volume(), drains=0, drains_missed=0)
    if p.drains or p.auto_drains:
        report(progress, 0.75, "Drilling drain holes")
        cyls, info["drains_missed"] = drain_cutters(fld, p.drains, p.drain_diameter, p.wall)
        cyls += auto_drain_cutters(fld, cavs, p.auto_drains, p.drain_diameter, p.wall)
        if cyls:
            out = from_manifold(to_manifold(out) - m3d.Manifold.batch_boolean(cyls, m3d.OpType.Add))
            info["drains"] = len(cyls)
            info["volume_after"] = out.volume()
    report(progress, 1.0, "Drilling drain holes")
    return out, info
