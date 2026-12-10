"""Write Scanco GOBJ files from binary masks: each slice's mask becomes
the closed contours that Scanco's software draws and reads back, so that
reading the file (``gobj.read_gobj``, or Scanco's own GOBJ-to-AIM) gives
the mask again.

Needs numpy and scipy (``ndimage.label``). The file layout is the one
``gobj.py`` reads, worked out from files Scanco's software (XtremeCT II)
wrote.

    from gobj_write import write_gobj

    # mask (z, y, x) whose voxel (0, 0, 0) is at `position` (z, y, x) in the scanner's grid
    report = write_gobj("SCAN_MASK.GOBJ", mask, position, voxel_um=60.7, grid=(1008, 2304, 2304))

Each 8-connected component of a slice becomes an outer contour, traced
anticlockwise on the image (rows down) from its top-left voxel through its
boundary voxels; each hole (a 4-connected background component that does
not reach the slice's edge) becomes an inner contour, traced clockwise
through the voxels around it. Reading these back (the objects combined by
the even–odd rule, each contour's own voxels in the mask) gives the mask
exactly, except where a component is one voxel wide: a single voxel, or a
spur or bridge one voxel across, encloses no area, and the files Scanco's
software wrote have no such contours to show how it reads them. Those
voxels are counted in the returned report (``unrepresented``); remove them first
(e.g. a binary opening) if the file must read back exactly.
"""

from __future__ import annotations

import datetime as dt
import struct

import numpy as np
from scipy import ndimage

from gobj import CONTOUR, HEADER_SIZE, MAGIC, STEPS, region

SLICE = 1
COLOUR = 3  # the colour word of the contours Scanco's automatic contouring writes
EIGHT = np.ones((3, 3), bool)
VMS_EPOCH = dt.datetime(1858, 11, 17)
CODE = {tuple(s): k for k, s in enumerate(STEPS)}


def vax_float(value):
    """A VAX F-float's four bytes (an IEEE single of 4·value with its
    16-bit halves swapped), as the GOBJ records store sizes and scales."""
    bits = struct.unpack(">I", struct.pack(">f", 4.0 * value))[0]
    return struct.pack("<2H", bits >> 16, bits & 0xFFFF)


def vms_time(when):
    """An OpenVMS time: 100 ns ticks since 17 November 1858."""
    return int((when - VMS_EPOCH) / dt.timedelta(microseconds=1)) * 10


def trace(obj, start, back):
    """The boundary of the 8-connected object ``obj`` (2D bool, padded so
    that the trace never reaches its edge) through ``start``, by Moore
    neighbour tracing: from each voxel, the neighbours are tried in
    increasing chain-code order (anticlockwise on the image) from the one
    after ``back``, a direction known to lead out of the object, so the
    object stays on the left. Ends on coming back to the start about to
    make the first step again (Jacob's criterion). Returns an (n, 2) array
    of (x, y), the start not repeated."""
    x, y = start
    if not any(obj[y + STEPS[k][1], x + STEPS[k][0]] for k in range(8)):
        return np.array([start])
    points = [start]
    first = None
    while True:
        for i in range(1, 9):
            k = (back + i) % 8
            nx, ny = x + STEPS[k][0], y + STEPS[k][1]
            if obj[ny, nx]:
                break
        if first is None:
            first = k
        elif (x, y) == start and k == first:
            return np.array(points[:-1])
        # the last direction tried before k led out; seen from the new voxel it is:
        prev = (k - 1) % 8
        out = (STEPS[prev][0] - STEPS[k][0], STEPS[prev][1] - STEPS[k][1])
        back = CODE[out]
        x, y = nx, ny
        points.append((x, y))


def slice_contours(mask):
    """The contours of one slice's mask (2D bool), outer ones first, each
    an (n, 2) array of (x, y) voxel coordinates."""
    pad = np.pad(mask, 2)
    out = []
    fg, nfg = ndimage.label(pad, EIGHT)
    for k, sl in enumerate(ndimage.find_objects(fg), 1):
        # the top-left voxel: its west neighbour (direction 4) is outside
        ys, xs = np.nonzero(fg[sl] == k)
        y0, x0 = ys[0] + sl[0].start, xs[0] + sl[1].start
        box = (slice(sl[0].start - 1, sl[0].stop + 1), slice(sl[1].start - 1, sl[1].stop + 1))
        local = fg[box] == k
        p = trace(local, (x0 - box[1].start, y0 - box[0].start), 4)
        out.append(p + [box[1].start - 2, box[0].start - 2])
    bg, nbg = ndimage.label(~pad)  # 4-connected
    edge = bg[0, 0]  # the padding is all one component, the outside
    for k, sl in enumerate(ndimage.find_objects(bg), 1):
        if k == edge or sl is None:
            continue
        # trace the voxels around the hole: the object is everything but the
        # hole, entered from the hole's top-left voxel's north neighbour
        ys, xs = np.nonzero(bg[sl] == k)
        y0, x0 = ys[0] + sl[0].start, xs[0] + sl[1].start
        box = (slice(sl[0].start - 2, sl[0].stop + 2), slice(sl[1].start - 2, sl[1].stop + 2))
        local = bg[box] != k
        local[[0, -1], :] = False
        local[:, [0, -1]] = False
        p = trace(local, (x0 - box[1].start, y0 - 1 - box[0].start), 6)
        out.append(p + [box[1].start - 2, box[0].start - 2])
    return out


def box(points):
    """A record's box: its centre (the midpoint, rounded down) and size."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    return (lo + hi) // 2, hi - lo + 1


def contour_record(z, points, colour=COLOUR):
    centre, size = box(points)
    codes = np.array([CODE[tuple(s)] for s in np.diff(points, axis=0)], np.uint8)
    bits = ((codes[:, None] >> np.arange(3)) & 1).astype(np.uint8).ravel()
    chain = np.packbits(bits, bitorder="little").tobytes()
    dx, dy = points[0] - centre
    payload = (vax_float(size[0]) + vax_float(size[1]) + vax_float(1.0) + vax_float(1.0)
               + struct.pack("<4i", dx, dy, len(points), len(chain)))
    head = struct.pack("<9i", CONTOUR, *centre, z, *size, 0, colour, len(payload))
    return head + payload + chain


def slice_record(z, contours, colour=COLOUR):
    if contours:
        centre, size = box(np.vstack(contours))
    else:
        centre, size = (0, 0), (0, 0)
    payload = struct.pack("<2i", 0, 0) + vax_float(1.0) + vax_float(1.0) + struct.pack("<i", len(contours))
    return struct.pack("<9i", SLICE, *centre, z, *size, 0, colour, len(payload)) + payload


def file_header(size, grid, voxel_um, slice_um, z_um, index, scanner, name, original, when):
    nz, ny, nx = grid
    words = [size, -(-size // 512), index, scanner]
    head = MAGIC + struct.pack("<i", 6) + struct.pack("<4i", *words) + struct.pack("<q", vms_time(when))
    head += struct.pack("<3i", nx, ny, nz)
    head += struct.pack("<3i", int(nx * voxel_um), int(ny * voxel_um), int(nz * slice_um))  # truncated, as Scanco does
    head += struct.pack("<3i", round(slice_um), round(z_um), nz)
    head += original.encode("latin1")[:8].ljust(8, b"\0") + name.encode("latin1")[:40].ljust(40, b" ")
    return head.ljust(HEADER_SIZE, b"\0")


def write_gobj(path, mask, position=(0, 0, 0), voxel_um=60.7, slice_um=None, grid=None, z_um=0,
               index=0, scanner=0, name="", original="", colour=COLOUR):
    """Write ``mask`` (z, y, x), whose voxel (0, 0, 0) is at ``position``
    (z, y, x) in the scanner's voxel grid, as a GOBJ file of that grid.

    ``grid`` is the grid's size (z, y, x), by default just big enough for
    the mask; the file has a slice record for each of its slices. The
    other arguments fill the file header: voxel and slice size in µm, the
    z position of the first slice in µm, the measurement's patient index
    and scanner, a name (up to 40 characters) and original file name (8).

    Returns a report: the contours written, and the number of voxels
    whose reading back differs from the mask (``unrepresented``): those
    of parts one voxel wide, which enclose no area (module docstring)."""
    mask = np.asarray(mask, bool)
    position = np.asarray(position)
    if grid is None:
        grid = tuple(position + mask.shape)
    slice_um = voxel_um if slice_um is None else slice_um
    body = []
    n_contours = 0
    lost = 0
    for z in range(grid[0]):
        k = z - position[0]
        cs = slice_contours(mask[k]) if 0 <= k < mask.shape[0] else []
        if cs:
            lost += int(np.sum(mask[k] != rasterise(cs, mask.shape[1:])))
        cs = [c + position[[2, 1]] for c in cs]
        body.append(slice_record(z, cs, colour))
        for c in cs:
            body.append(contour_record(z, c, colour))
        n_contours += len(cs)
    body = b"".join(body)
    size = HEADER_SIZE + len(body)
    head = file_header(size, grid, voxel_um, slice_um, z_um, index, scanner, name, original, dt.datetime.now())
    data = head + body
    data += b"\0" * (-len(data) % 512)
    with open(path, "wb") as f:
        f.write(data)
    return dict(contours=n_contours, unrepresented=lost)


def rasterise(contours, shape):
    """The mask that reading ``contours`` back gives (``gobj.read_gobj``'s
    rule), on a 2D grid of ``shape``."""
    mask = np.zeros(shape, bool)
    edges = np.zeros(shape, bool)
    for c in contours:
        (y0, x0), inside, boundary = region(c, shape)
        box = (slice(y0, y0 + inside.shape[0]), slice(x0, x0 + inside.shape[1]))
        mask[box] ^= inside
        edges[box] |= boundary
    return mask | edges
