"""Contour: a model as parallel plates of a set thickness with gaps between them.

Horizontal plates stack along Z, vertical ones stand along X or Y. A plate is
either the model's real shape between its two faces ("exact") or the outline
at its middle with straight edges ("straight", for laser or CNC cutting).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .boolean import from_manifold
from .cut import _plane_epsilon, plane_cut
from .mesh import CHUNK, Mesh, report
from .section import section_stack, to_cross_section
from .surface_cut import Frame

AXES = {"x": 0, "y": 1, "z": 2}
MAX_PLATES = 2000
SIMPLIFY = 1e-3


@dataclass
class ContourParams:
    axis: str = "z"  # "z": horizontal plates; "x" or "y": vertical plates
    thickness: float = 3.0
    gap: float = 3.0
    start: float = 0.0  # where the first plate begins, from the model's low end
    shape: str = "exact"  # "exact" or "straight"
    combine: bool = False  # one part holding every plate, or one part per plate

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ContourParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def plate_ranges(lo: float, hi: float, thickness: float, gap: float, start: float = 0.0) -> list[tuple[float, float]]:
    """(a, b) of each plate between lo and hi; plates are `thickness` thick, `gap` apart.

    The pattern begins `start` above lo (it repeats, so any start works). Plates
    cut short by the model's ends are kept unless they are mere slivers.
    """
    if thickness <= 0 or gap < 0:
        raise ValueError("thickness must be positive and the gap not negative")
    pitch = thickness + gap
    if (hi - lo) / pitch > MAX_PLATES:
        raise ValueError("too many plates")
    sliver = min(0.2, 0.25 * thickness)
    first = lo + (start % pitch) - pitch
    out = []
    i = 0
    while True:
        a = first + i * pitch
        if a >= hi:
            break
        a, b = max(a, lo), min(a + thickness, hi)
        if b - a >= sliver:
            out.append((a, b))
        i += 1
    return out


def frame_for(axis: str, at: float = 0.0) -> Frame:
    """Right-handed frame whose w is the plate normal, at height `at` along it."""
    k = AXES[axis]
    e = np.eye(3)
    origin = np.zeros(3)
    origin[k] = at
    return Frame(origin, e[(k + 1) % 3], e[(k + 2) % 3], e[k])


def exact_plates(mesh: Mesh, axis: str, ranges, progress=None) -> tuple[list[Mesh], list[str]]:
    """The model between the two faces of each plate. Returns (plates, warnings).

    Each plate only looks at the triangles in its own range, so many plates
    cost little more than passing over the model once.
    """
    k = AXES[axis]
    n = np.eye(3)[k]
    d = np.ascontiguousarray(mesh.vertices[:, k], dtype=np.float64)
    fmin = np.empty(mesh.n_faces)
    fmax = np.empty(mesh.n_faces)
    for s0 in range(0, mesh.n_faces, CHUNK):
        df = d[mesh.faces[s0:s0 + CHUNK]]
        fmin[s0:s0 + CHUNK] = df.min(1)
        fmax[s0:s0 + CHUNK] = df.max(1)
    pad = 4 * _plane_epsilon(mesh)
    plates, warnings = [], set()
    for i, (a, b) in enumerate(ranges):
        sel = (fmax >= a - pad) & (fmin <= b + pad)
        part = Mesh(mesh.vertices, mesh.faces[sel]).compact()
        # the piece is open where its neighbours were left out, beyond both planes;
        # each cut throws that side away
        for pos, keep in ((a, "positive"), (b, "negative")):
            if not part.n_faces:
                break
            res = plane_cut(part, n, pos * n)
            warnings.update(res.warnings)
            part = getattr(res, keep)
        plates.append(part)
        report(progress, (i + 1) / len(ranges), "Cutting plates")
    return plates, sorted(warnings)


def straight_plates(mesh: Mesh, axis: str, ranges, progress=None) -> tuple[list[Mesh], list[str]]:
    """The outline at the middle of each plate, extruded to the plate's thickness."""
    fr = frame_for(axis)
    dropped: list = []
    mids = [0.5 * (a + b) for a, b in ranges]
    stack = section_stack(mesh, fr.w, fr.origin, mids, dropped)
    report(progress, 0.5, "Cutting plates")
    world = fr.matrix()[:3, :]
    plates = []
    for i, ((a, b), loops) in enumerate(zip(ranges, stack)):
        cs = to_cross_section(loops, fr, SIMPLIFY)
        if cs.is_empty():
            plates.append(Mesh(np.zeros((0, 3)), np.zeros((0, 3))))
        else:
            plates.append(from_manifold(cs.extrude(b - a).translate((0, 0, a)).transform(world)))
        report(progress, 0.5 + 0.5 * (i + 1) / len(ranges), "Cutting plates")
    return plates, (["open_cut"] if any(dropped) else [])


def contour(mesh: Mesh, p: ContourParams, progress=None) -> tuple[list[tuple[int, Mesh]], list[str]]:
    """[(plate number from 1, Mesh)] for every plate that holds material, and warnings."""
    k = AXES[p.axis]
    b = mesh.bounds
    ranges = plate_ranges(float(b[0][k]), float(b[1][k]), p.thickness, p.gap, p.start)
    make = straight_plates if p.shape == "straight" else exact_plates
    plates, warnings = make(mesh, p.axis, ranges, progress)
    return [(i + 1, m) for i, m in enumerate(plates) if m.n_faces], warnings


def preview(mesh: Mesh, p: ContourParams, bounds=None) -> tuple[np.ndarray, int]:
    """Outline segments ((k, 2, 3) float32) of every plate's two faces, and the plate count.

    Meant for the light display mesh: quick enough to follow the settings live.
    `bounds` are the full model's, so the plates sit where the real cut puts them.
    """
    k = AXES[p.axis]
    b = mesh.bounds if bounds is None else np.asarray(bounds, float)
    ranges = plate_ranges(float(b[0][k]), float(b[1][k]), p.thickness, p.gap, p.start)
    if not ranges:
        return np.zeros((0, 2, 3), np.float32), 0
    fr = frame_for(p.axis)
    span = float(b[1][k] - b[0][k]) or 1.0
    nudge = 1e-4 * span  # a face right at the model's end would show nothing
    if p.shape == "straight":
        levels = [0.5 * (a + c) for a, c in ranges]
        heights = [(a, c) for a, c in ranges]
    else:
        levels = [x for a, c in ranges for x in (a + nudge, c - nudge)]
        heights = None
    stack = section_stack(mesh, fr.w, fr.origin, levels)
    segs = []
    for i, loops in enumerate(stack):
        for loop in loops:
            ring = np.vstack([loop, loop[:1]])
            if heights is None:
                segs.append(np.stack([ring[:-1], ring[1:]], 1))
            else:  # the same outline on both faces of the plate
                for z in heights[i]:
                    r = ring.copy()
                    r[:, k] = z
                    segs.append(np.stack([r[:-1], r[1:]], 1))
    out = np.concatenate(segs).astype(np.float32) if segs else np.zeros((0, 2, 3), np.float32)
    return out, len(ranges)
