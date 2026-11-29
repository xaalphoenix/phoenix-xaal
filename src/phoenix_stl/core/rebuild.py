"""Rebuild a model's surface from scratch (voxel remesh).

For models that ordinary repair cannot make printable (shells pushed through
each other, faces hidden inside, bad triangles) and for coarse models that
should look smooth. The model is sampled on a fine grid and a new, closed,
evenly triangulated surface is drawn around everything that is inside:

* inside/outside comes from counting, along vertical rays, how often the
  surface is entered and left (so overlapping shells simply merge);
* next to the surface the exact distance to the original triangles is used,
  and the new vertices are moved onto the original surface, so detail down to
  the voxel size is kept;
* the grid is worked through in tiles: only the tile in hand is in memory.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .mesh import Mesh, report
from .sdf import _SHIFT, DistanceField, surface_samples

MAX_TRIANGLES = 40_000_000
SMOOTH = {"none": 0.0, "light": 1.5, "medium": 3.0, "strong": 6.0}  # smoothing radius in voxels
TILE_NODES = 20_000_000


@dataclass
class RebuildParams:
    voxel: float = 0.2  # mm: detail smaller than this is lost
    smooth: str = "none"
    snap: bool = True  # move new vertices onto the original surface

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RebuildParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class TooBig(ValueError):
    """The result would have more triangles than is sensible; use a coarser voxel."""


def estimate(area: float, size, voxel: float) -> dict:
    """Rough triangle count, seconds and bytes of a rebuild (for the panel, before starting)."""
    tris = 3.0 * area / voxel ** 2
    nodes = float(np.prod(np.asarray(size, float) / voxel + 5))
    return {"triangles": int(tris), "seconds": 5.0 + tris / 110_000 + nodes / 40e6,
            "bytes": int(tris * 150 + 600e6)}


def suggest_voxel(area: float, target_triangles: float = 6e6, choices=(0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)) -> float:
    """The finest of `choices` that keeps the result near the target size."""
    for v in choices:
        if 3.0 * area / v ** 2 <= target_triangles:
            return v
    return choices[-1]


# -- inside / outside, one tile ------------------------------------------------------------

def _tile_winding(tri, i0, i1, j0, j1, win, origin, h: float, nz: int, max_pairs: int = 3_000_000):
    """Inside mask of the nodes in a tile, and how many places thinner than a voxel were lost.

    win = (ia, ib, ja, jb): node columns ia..ib by ja..jb (inclusive). Every
    upward ray through a column adds +1 where it enters the surface and -1 where
    it leaves; a node is inside while the count is not zero. A column whose
    count does not return to zero (the mesh is open there) is trusted only where
    the counts from below and from above agree.
    """
    ia, ib, ja, jb = win
    ox, oy, oz = origin
    sx, sy = _SHIFT[0] * h, _SHIFT[1] * h
    acc = np.zeros((ib - ia + 1, jb - ja + 1, nz + 1), dtype=np.int8)
    cnt = np.zeros(acc.shape, dtype=np.uint8)
    a0, a1 = np.maximum(i0, ia), np.minimum(i1, ib)
    b0, b1 = np.maximum(j0, ja), np.minimum(j1, jb)
    ni = np.clip(a1 - a0 + 1, 0, None).astype(np.int64)
    nj = np.clip(b1 - b0 + 1, 0, None).astype(np.int64)
    count = ni * nj
    keep = np.nonzero(count)[0]
    csum = np.cumsum(count[keep])
    start = 0
    while start < len(keep):
        base = csum[start - 1] if start else 0
        end = max(int(np.searchsorted(csum, base + max_pairs, side="right")), start + 1)
        t_idx = keep[start:end]
        c = count[t_idx]
        rep = np.repeat(np.arange(len(t_idx)), c)
        local = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        nj_r = nj[t_idx][rep]
        ii = a0[t_idx][rep].astype(np.int64) + local // nj_r
        jj = b0[t_idx][rep].astype(np.int64) + local % nj_r
        px = ox + ii * h + sx
        py = oy + jj * h + sy
        T = tri[t_idx][rep]
        ax, ay = T[:, 0, 0], T[:, 0, 1]
        e0x, e0y = T[:, 1, 0] - ax, T[:, 1, 1] - ay
        e1x, e1y = T[:, 2, 0] - ax, T[:, 2, 1] - ay
        qx, qy = px - ax, py - ay
        den = e0x * e1y - e1x * e0y  # z of the normal: > 0 faces up, the ray leaves the solid
        ok = np.abs(den) > 1e-300
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = (qx * e1y - e1x * qy) / den
            l2 = (e0x * qy - qx * e0y) / den
            l0 = 1.0 - l1 - l2
            hit = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            z = l0 * T[:, 0, 2] + l1 * T[:, 1, 2] + l2 * T[:, 2, 2]
        ii, jj, z, den = ii[hit], jj[hit], z[hit], den[hit]
        iz = np.clip(np.ceil((z - oz) / h).astype(np.int64), 0, nz)
        np.add.at(acc, (ii - ia, jj - ja, iz), np.where(den > 0, -1, 1).astype(np.int8))
        np.add.at(cnt, (ii - ia, jj - ja, iz), 1)
        start = end
    w = np.cumsum(acc, axis=2, dtype=np.int8)
    total = w[:, :, nz:nz + 1]
    inside = (w[:, :, :nz] != 0) & ((w[:, :, :nz] - total) != 0)
    thin = int(np.count_nonzero((cnt[:, :, :nz] >= 2) & (acc[:, :, :nz] == 0) & (w[:, :, :nz] == 0)))
    return inside, thin, int(np.count_nonzero(total)), int(cnt.sum())


def _band(inside: np.ndarray):
    """(cells the surface passes through, nodes at their corners)."""
    a = inside[:-1] | inside[1:]
    b = inside[:-1] & inside[1:]
    a, b = a[:, :-1] | a[:, 1:], b[:, :-1] & b[:, 1:]
    mixed = (a[:, :, :-1] | a[:, :, 1:]) & ~(b[:, :, :-1] & b[:, :, 1:])
    X, Y, Z = inside.shape
    nodes = np.zeros(inside.shape, dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                nodes[dx:X - 1 + dx, dy:Y - 1 + dy, dz:Z - 1 + dz] |= mixed
    return mixed, nodes


# -- smoothing ---------------------------------------------------------------------------------

def smooth_mesh(mesh: Mesh, iterations: int, lam: float = 0.5, progress=None) -> Mesh:
    """Laplacian smoothing that keeps the volume: every vertex moves towards the middle of
    its neighbours, then the whole surface is moved out along its normals by the little
    that the smoothing shrank it."""
    if iterations < 1 or mesh.n_faces == 0:
        return mesh
    n = mesh.n_vertices
    f = mesh.faces.astype(np.int64)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
    A.data[:] = 1.0  # an edge shared by two faces was added twice
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    W = sparse.diags((lam / deg).astype(np.float32)) @ A
    v0 = mesh.vertices.astype(np.float64)
    v = v0.astype(np.float32)
    volume0 = mesh.volume()
    for i in range(iterations):
        v = (1.0 - lam) * v + W @ v
        if i % 10 == 0:
            report(progress, i / iterations, "Smoothing")
    out = Mesh(v, mesh.faces)
    # give back the lost volume: offset along vertex normals by (V0 - V1) / area
    tri = out.vertices.astype(np.float64)[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * float(np.linalg.norm(fn, axis=1).sum())
    vn = np.zeros((n, 3))
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    shift = (volume0 - out.volume()) / max(area, 1e-30)
    return Mesh(out.vertices.astype(np.float64) + shift * vn, mesh.faces)


def smoothing_iterations(radius_voxels: float, lam: float = 0.5) -> int:
    """Iterations that blur the surface over about `radius_voxels` (new edges are ~0.8 voxel long)."""
    return int(math.ceil(2.0 * (radius_voxels / 0.8) ** 2 / lam)) if radius_voxels > 0 else 0


# -- the rebuild ---------------------------------------------------------------------------------

def rebuild(mesh: Mesh, p: RebuildParams, progress=None) -> tuple[Mesh, dict]:
    """A new closed surface around everything inside the mesh. Returns (mesh, info)."""
    from skimage.measure._marching_cubes_lewiner import marching_cubes

    h = float(p.voxel)
    if mesh.n_faces == 0:
        raise ValueError("empty mesh")
    b = mesh.bounds
    area = mesh.area()
    if 3.0 * area / h ** 2 > MAX_TRIANGLES:
        raise TooBig("too many triangles")
    pad = 2.0 * h
    origin = b[0] - pad - h * np.array([0.3719, 0.6137, 0.2531])
    NX, NY, NZ = (int(k) for k in np.ceil((b[1] + pad - origin) / h).astype(int) + 1)

    report(progress, 0.02, "Measuring the model")
    tri = mesh.vertices.astype(np.float64)[mesh.faces]
    sx, sy = _SHIFT[0] * h, _SHIFT[1] * h
    i0 = np.ceil((tri[:, :, 0].min(1) - origin[0] - sx) / h).astype(np.int32)
    i1 = np.floor((tri[:, :, 0].max(1) - origin[0] - sx) / h).astype(np.int32)
    j0 = np.ceil((tri[:, :, 1].min(1) - origin[1] - sy) / h).astype(np.int32)
    j1 = np.floor((tri[:, :, 1].max(1) - origin[1] - sy) / h).astype(np.int32)
    pts, tri_id = surface_samples(mesh, 1.5 * h, limit=12_000_000)
    fld = DistanceField(None, None, None, cKDTree(pts), tri_id, tri)
    del pts
    report(progress, 0.1, "Rebuilding the surface")

    T = int(np.clip(math.sqrt(TILE_NODES / NZ), 24, 256))
    xs = list(range(0, NX - 1, T))
    ys = list(range(0, NY - 1, T))
    keys, verts, faces = [], [], []
    n_verts = 0
    thin = open_columns = crossings = 0
    done = 0
    for ia in xs:
        ib = min(ia + T, NX - 1)
        strip = np.nonzero((i1 >= ia) & (i0 <= ib))[0]
        s_tri, s_i0, s_i1, s_j0, s_j1 = tri[strip], i0[strip], i1[strip], j0[strip], j1[strip]
        for ja in ys:
            jb = min(ja + T, NY - 1)
            done += 1
            sel = np.nonzero((s_j1 >= ja) & (s_j0 <= jb))[0]
            if not len(sel):
                continue
            inside, t_thin, t_open, t_cross = _tile_winding(s_tri[sel], s_i0[sel], s_i1[sel], s_j0[sel], s_j1[sel],
                                                            (ia, ib, ja, jb), origin, h, NZ)
            thin, open_columns, crossings = thin + t_thin, open_columns + t_open, crossings + t_cross
            mixed, nodes = _band(inside)
            if not mixed.any():
                continue
            kk = np.nonzero(nodes.any(axis=(0, 1)))[0]
            k0, k1 = int(kk[0]), int(kk[-1])
            inside, nodes = inside[:, :, k0:k1 + 1], nodes[:, :, k0:k1 + 1]
            idx = np.argwhere(nodes)
            d, _ = fld.closest(origin + h * (idx + np.array([ia, ja, k0])), bound=4.0 * h)
            d = np.clip(np.where(np.isfinite(d), d, 2.0 * h), 0.02 * h, 2.0 * h)
            vals = np.where(inside, np.float32(-2.0), np.float32(2.0)) * np.float32(h)
            ii = tuple(idx.T)
            vals[ii] = np.where(inside[ii], -d, d)
            v, f, _, _ = marching_cubes(vals, level=0.0, gradient_direction="ascent", allow_degenerate=True)
            # every vertex lies on one grid edge: name it by that edge, so tiles share vertices exactly
            g = v.astype(np.float64)
            near = np.rint(g)
            axis = np.argmax(np.abs(g - near), axis=1)
            rows = np.arange(len(g))
            base = near.astype(np.int64)
            base[rows, axis] = np.floor(g[rows, axis]).astype(np.int64)
            t = g[rows, axis] - base[rows, axis]
            base += np.array([ia, ja, k0])
            keys.append(((base[:, 0] * NY + base[:, 1]) * NZ + base[:, 2]) * 3 + axis)
            pos = base.astype(np.float64)
            pos[rows, axis] += t
            verts.append((origin + h * pos).astype(np.float32))
            faces.append(f.astype(np.int64) + n_verts)
            n_verts += len(v)
            report(progress, 0.1 + 0.6 * done / (len(xs) * len(ys)), "Rebuilding the surface")
    del tri, i0, i1, j0, j1
    if not verts:
        raise ValueError("nothing inside the model")

    report(progress, 0.72, "Joining the surface")
    keys = np.concatenate(keys)
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    del keys
    V = np.concatenate(verts)[first]
    del verts
    F = inv.ravel()[np.concatenate(faces)]
    del faces, inv
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    out = Mesh(V, F)
    if out.volume() < 0:
        out = Mesh(out.vertices, out.faces[:, ::-1])

    info = {"voxel": h, "thin": thin, "open_columns": open_columns, "crossings": crossings}
    if p.snap:
        report(progress, 0.78, "Fitting to the model")
        v = out.vertices.astype(np.float64)
        d, q = fld.closest(v, bound=3.0 * h)
        ok = np.isfinite(d) & (d <= 0.75 * h)
        v[ok] = q[ok]
        out = Mesh(v, out.faces)
    del fld
    n_iter = smoothing_iterations(SMOOTH.get(p.smooth, 0.0))
    if n_iter:
        out = smooth_mesh(out, n_iter, progress=lambda f, m: report(progress, 0.82 + 0.15 * f, m))
    from .boolean import _separate_collapsed
    out = Mesh(_separate_collapsed(out.vertices, out.faces), out.faces)
    info.update(triangles=out.n_faces, volume=out.volume(), smoothing_iterations=n_iter)
    report(progress, 1.0, "Joining the surface")
    return out, info
