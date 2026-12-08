"""Read Scanco GOBJ files: the contours drawn on HR-pQCT slices (the
periosteal contour, the cortical and trabecular compartments, ...), as
point lists or as masks on an AIM's grid.

Needs only numpy. The format was worked out from files written by Scanco's
software (XtremeCT II) and checked voxel by voxel against the masks the
same software wrote as AIMs; Scanco does not publish it. See README.md.

Usage:

    from gobj import read_gobj, contours

    # every contour: (slice, (n, 2) array of (x, y) points) in the scanner's voxel grid
    for z, pts in contours("SCAN_CORT_MASK.GOBJ"):
        ...

    # a mask on a grid of shape (z, y, x) whose voxel (0, 0, 0) is at
    # `position` in the scanner's grid (an AIM's position, e.g. the image's)
    mask = read_gobj("SCAN_CORT_MASK.GOBJ", shape, position)

From the command line, a summary of each file:

    python gobj.py FILE.GOBJ [...]
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

HEADER_SIZE = 512
MAGIC = b"CTDATA-HEADER_V1"
CONTOUR = 3
# the step of each 3-bit Freeman code, as (x, y) in voxels (y increases down the image rows)
STEPS = np.array([(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)])


def header(path):
    """The header fields this module knows: a size in voxels (x, y, z) and
    the same in µm (about the contours' extent, not the image's: for the
    files this was checked on, the largest contour x and y plus one, or a
    little more), and the 512 header bytes. The reader does not need it."""
    data = Path(path).read_bytes()[:HEADER_SIZE]
    if not data.startswith(MAGIC):
        raise ValueError(f"{Path(path).name}: not a GOBJ file (no {MAGIC.decode()} header)")
    words = struct.unpack("<128i", data)
    return dict(size_voxels=tuple(words[11:14]), size_um=tuple(words[14:17]), raw=data)


def contours(path):
    """Every contour of the file, in file order: ``(z, points)``, ``z`` the
    slice and ``points`` an (n, 2) integer array of (x, y) in the scanner's
    voxel grid, a closed chain of 8-connected voxels (the start not
    repeated at the end)."""
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC):
        raise ValueError(f"{Path(path).name}: not a GOBJ file")
    out = []
    i = HEADER_SIZE
    while i + 36 <= len(data):
        # record header: type, box centre (x, y), slice, box size (x, y), 2 words, payload length
        kind, cx, cy, z, _, _, _, _, length = struct.unpack_from("<9i", data, i)
        i += 36
        if kind != CONTOUR:
            i += length
            continue
        # contour payload: 4 words (VAX floats: box size, scales), start offset
        # from the box centre, number of points, chain-code bytes
        dx, dy, n, size = struct.unpack_from("<4i", data, i + 16)
        i += length
        bits = np.unpackbits(np.frombuffer(data, np.uint8, size, i), bitorder="little")
        steps = min(n - 1, bits.size // 3)
        codes = bits[: 3 * steps].reshape(steps, 3) @ np.array([1, 2, 4])
        start = np.array([cx + dx, cy + dy])
        out.append((z, start + np.vstack([[0, 0], np.cumsum(STEPS[codes], axis=0)])))
        i += size
    return out


def interior(points, shape):
    """The voxels of a 2D grid of ``shape`` (rows y, columns x) whose
    centres lie strictly inside a closed contour (its own voxels not
    included)."""
    out = np.zeros(shape, bool)
    p = np.asarray(points, float)
    q = np.roll(p, -1, axis=0)
    y0, y1 = p[:, 1], q[:, 1]
    crossing = y0 != y1
    # each non-horizontal edge crosses the rows between its ends (half-open)
    lo = np.minimum(y0, y1)[crossing]
    hi = np.maximum(y0, y1)[crossing]
    xa, ya, xb, yb = p[crossing, 0], y0[crossing], q[crossing, 0], y1[crossing]
    rows, xs = [], []
    for k in range(int(np.max(hi - lo)) if lo.size else 0):
        y = lo + k
        ok = y < hi
        rows.append(y[ok])
        xs.append((xa + (y - ya) * (xb - xa) / (yb - ya))[ok])
    if rows:
        rows, xs = np.concatenate(rows), np.concatenate(xs)
        order = np.lexsort((xs, rows))
        rows, xs = rows[order].astype(int), xs[order]
        # even–odd: pairs of crossings along each row
        start = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        idx = np.arange(rows.size) - np.repeat(start, np.diff(np.r_[start, rows.size]))
        a, b = idx % 2 == 0, idx % 2 == 1
        r, x0, x1 = rows[a][: b.sum()], np.ceil(xs[a][: b.sum()]).astype(int), np.floor(xs[b]).astype(int)
        for row, u, v in zip(r, x0, x1):
            if 0 <= row < shape[0]:
                out[row, max(u, 0):max(min(v + 1, shape[1]), 0)] = True
    out[trace(points, shape)] = False
    return out


def trace(points, shape):
    """The voxels a contour traces, on a 2D grid of ``shape``."""
    out = np.zeros(shape, bool)
    pts = np.asarray(points, int)
    on = (pts[:, 0] >= 0) & (pts[:, 0] < shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < shape[0])
    out[pts[on, 1], pts[on, 0]] = True
    return out


def read_gobj(path, shape, position=(0, 0, 0)):
    """The file's contours as a mask of ``shape`` (z, y, x) whose voxel
    (0, 0, 0) is at ``position`` (z, y, x) in the scanner's voxel grid.

    Within a slice, the contours' interiors combine by the even–odd rule (a
    cortical compartment's outer and inner contours give its ring), and
    every contour's own voxels are in the mask: an inner contour traces the
    cortex's inner boundary, so a hole is only what lies strictly inside
    it. This reproduces Scanco's own masks voxel for voxel (README.md)."""
    mask = np.zeros(shape, bool)
    edges = np.zeros(shape, bool)
    pz, py, px = position
    for z, pts in contours(path):
        k = z - pz
        if 0 <= k < shape[0]:
            local = pts - [px, py]
            mask[k] ^= interior(local, shape[1:])
            edges[k] |= trace(local, shape[1:])
    return mask | edges


def main(paths):
    for path in paths:
        h = header(path)
        cs = contours(path)
        zs = np.array([z for z, _ in cs])
        per = np.bincount(zs - zs.min()) if cs else np.array([])
        xy = np.vstack([p for _, p in cs]) if cs else np.zeros((0, 2))
        print(f"{Path(path).name}: header size {h['size_voxels']} voxels ({h['size_um']} µm); {len(cs)} contours on "
              f"slices {zs.min()}–{zs.max()}, {per.min()}–{per.max()} per slice; x {xy[:, 0].min()}–{xy[:, 0].max()}, "
              f"y {xy[:, 1].min()}–{xy[:, 1].max()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
