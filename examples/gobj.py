"""Read Scanco GOBJ files: the objects drawn on HR-pQCT slices (the
periosteal contour, the cortical and trabecular compartments, ...), as
point lists or as masks on an AIM's grid.

Needs only numpy. The format was worked out from files written by Scanco's
software (XtremeCT II) and checked voxel by voxel against the masks the
same software wrote as AIMs (11 files: radius and tibia compartments, and
two drawn by hand); Scanco does not publish it. A file holds, for each
slice, a slice record and its objects: closed contours (3-bit chain codes)
and filled ellipses. ``gobj_write.py`` writes them from masks.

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
CONTOUR, ELLIPSE = 3, 6
# the step of each 3-bit Freeman code, as (x, y) in voxels (y increases down the image rows)
STEPS = np.array([(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)])


def header(path):
    """The header fields this module knows: a size in voxels (x, y, z) and
    the same in µm (the scan's grid in some files; in others about the
    contours' extent, the largest contour x and y plus one or a little
    more), and the 512 header bytes. The reader does not need it."""
    data = Path(path).read_bytes()[:HEADER_SIZE]
    if not data.startswith(MAGIC):
        raise ValueError(f"{Path(path).name}: not a GOBJ file (no {MAGIC.decode()} header)")
    words = struct.unpack("<128i", data)
    return dict(size_voxels=tuple(words[11:14]), size_um=tuple(words[14:17]), raw=data)


def objects(path):
    """Every object of the file, in file order: ``("contour", z, points)``,
    ``points`` an (n, 2) integer array of (x, y) in the scanner's voxel
    grid, a closed chain of 8-connected voxels (the start not repeated at
    the end); or ``("ellipse", z, (x0, y0, nx, ny))``, a filled ellipse
    whose bounding box starts at voxel (x0, y0) and is nx by ny voxels."""
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC):
        raise ValueError(f"{Path(path).name}: not a GOBJ file")
    out = []
    i = HEADER_SIZE
    while i + 36 <= len(data):
        # record header: type, box centre (x, y), slice, box size (x, y), 2 words, payload length
        kind, cx, cy, z, sx, sy, _, _, length = struct.unpack_from("<9i", data, i)
        i += 36
        if kind == ELLIPSE:
            # no payload: the box is the ellipse's; its centre voxel rounds up for an even size
            out.append(("ellipse", z, (cx - sx // 2, cy - sy // 2, sx, sy)))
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
        out.append(("contour", z, start + np.vstack([[0, 0], np.cumsum(STEPS[codes], axis=0)])))
        i += size
    return out


def contours(path):
    """The file's contours, in file order: ``(z, points)`` as in
    :func:`objects`."""
    return [(z, p) for kind, z, p in objects(path) if kind == "contour"]


def ellipse(box, shape):
    """The voxels of a 2D grid of ``shape`` (rows y, columns x) in the
    filled ellipse inscribed in ``box`` = (x0, y0, nx, ny): those whose
    centres lie in the ellipse through the box's edge voxels' centres
    widened by half a voxel (semi-axes nx/2 and ny/2)."""
    x0, y0, nx, ny = box
    y, x = np.ogrid[: shape[0], : shape[1]]
    return ((x - x0 - (nx - 1) / 2) / (nx / 2)) ** 2 + ((y - y0 - (ny - 1) / 2) / (ny / 2)) ** 2 <= 1


# eight points around a voxel centre, one in each 45° sector between the
# horizontal, vertical and diagonal lines through it (the only directions of
# a chain step, so up to eight rays of the contour meet there); no chain edge
# that misses the centre passes between them and the centre
SAMPLES = ((0.3, 0.12), (0.12, 0.3), (-0.12, 0.3), (-0.3, 0.12), (-0.3, -0.12), (-0.12, -0.3), (0.12, -0.3), (0.3, -0.12))


def region(points, shape):
    """A closed contour's region on a 2D grid of ``shape`` (rows y,
    columns x), by the nonzero winding rule (where the contour curls round
    twice, the curl is inside once more, not out again): ``(corner,
    inside, boundary)``, the voxels of the box at ``corner`` (y, x) whose
    centres lie strictly inside it, and those whose centres lie on its
    edge (with the outside on one side).

    The winding number is taken at eight points around each voxel centre
    (``SAMPLES``): the centre is strictly inside if all eight are inside,
    on the edge if some are. The eight agree except at the contour's own
    voxels, so the whole box takes one of them and only those voxels take
    all eight."""
    p = np.asarray(points, np.int64)
    lo = np.maximum(p.min(axis=0), 0)
    hi = np.minimum(p.max(axis=0) + 1, [shape[1], shape[0]])
    if np.any(hi <= lo):
        return (0, 0), np.zeros((0, 0), bool), np.zeros((0, 0), bool)
    nx, ny = hi - lo
    p = p - lo
    q = np.roll(p, -1, axis=0)
    step = q[:, 1] - p[:, 1]
    moving = step != 0  # a horizontal step crosses no sample row
    a, b, step = p[moving], q[moving], step[moving]
    on = (p[:, 0] < nx) & (p[:, 1] < ny) & (p >= 0).all(axis=1)
    tx, ty = np.unique(p[on], axis=0).T  # the contour's own voxels in the box
    inside = None
    votes = np.zeros(tx.size, np.int64)
    for k, (dx, dy) in enumerate(SAMPLES):
        # a step of one row crosses one sample row: y + dy, y the row it leaves or enters
        row = np.minimum(a[:, 1], b[:, 1]) + (dy < 0)
        x = a[:, 0] + (row + dy - a[:, 1]) * (b[:, 0] - a[:, 0]) / step
        # the crossing counts for the voxels whose sample point lies right of it
        col = np.clip(np.floor(x - dx).astype(np.int64) + 1, 0, nx)
        ok = (row >= 0) & (row < ny)
        row, col, s = row[ok], col[ok], step[ok]
        if inside is None:
            count = np.zeros((ny, nx + 1), np.int32)
            np.add.at(count, (row, col), s)
            inside = np.cumsum(count, axis=1)[:, :nx] != 0
        # the winding number at the contour's voxels: the steps of the crossings
        # before them in row-major order (each row's crossings sum to zero)
        key = row * (nx + 1) + col
        order = np.argsort(key, kind="stable")
        total = np.r_[0, np.cumsum(s[order])]
        votes += total[np.searchsorted(key[order], ty * (nx + 1) + tx, side="right")] != 0
    strict = inside.copy()
    strict[ty, tx] = votes == len(SAMPLES)
    boundary = np.zeros_like(inside)
    boundary[ty, tx] = (votes > 0) & (votes < len(SAMPLES))
    return (lo[1], lo[0]), strict, boundary


def read_gobj(path, shape, position=(0, 0, 0)):
    """The file's objects as a mask of ``shape`` (z, y, x) whose voxel
    (0, 0, 0) is at ``position`` (z, y, x) in the scanner's voxel grid.

    Within a slice, the objects' interiors combine by the even–odd rule (a
    cortical compartment's outer and inner contours give its ring; a
    contour drawn inside an ellipse cuts a hole in it), and every contour's
    boundary voxels are in the mask: an inner contour traces the cortex's
    inner boundary, so a hole is only what lies strictly inside it. Within
    one contour the nonzero winding rule decides what is inside
    (:func:`region`). This reproduces Scanco's own masks voxel for voxel."""
    mask = np.zeros(shape, bool)
    edges = np.zeros(shape, bool)
    pz, py, px = position
    for kind, z, obj in objects(path):
        k = z - pz
        if not 0 <= k < shape[0]:
            continue
        if kind == "ellipse":
            x0, y0, nx, ny = obj
            mask[k] ^= ellipse((x0 - px, y0 - py, nx, ny), shape[1:])
        else:
            (y0, x0), inside, boundary = region(obj - [px, py], shape[1:])
            box = (k, slice(y0, y0 + inside.shape[0]), slice(x0, x0 + inside.shape[1]))
            mask[box] ^= inside
            edges[box] |= boundary
    return mask | edges


def main(paths):
    for path in paths:
        h = header(path)
        cs = contours(path)
        n_ellipses = sum(kind == "ellipse" for kind, _, _ in objects(path))
        zs = np.array([z for z, _ in cs])
        per = np.bincount(zs - zs.min()) if cs else np.array([])
        xy = np.vstack([p for _, p in cs]) if cs else np.zeros((0, 2))
        print(f"{Path(path).name}: header size {h['size_voxels']} voxels ({h['size_um']} µm); {len(cs)} contours on "
              f"slices {zs.min()}–{zs.max()}, {per.min()}–{per.max()} per slice; x {xy[:, 0].min()}–{xy[:, 0].max()}, "
              f"y {xy[:, 1].min()}–{xy[:, 1].max()}; {n_ellipses} ellipses")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
