"""Figures for spectral_texture_profile.md: what HR-pQCT profiles look like in
intensity and in frequency, under an articular surface and through a
metaphyseal wall.

Two patches of the provided bone mask's surface (cortex + trabecular masks)
of an XtremeCT II proximal tibia: the medial plateau inside the periarticular
analysis regions (a thin subchondral plate) and the anterior wall 12 mm above
the scan's bottom (a thicker cortex). At every surface node of a patch the
image and the provided labels are sampled along the inward normal, at the
voxel spacing, from 2 mm outside to 6 mm inside. A 3D render shows the
bone's surface with a subset of the sampled profiles. Per site:

1. a few profiles, the provided cortex and trabecular zones shaded;
2. power spectra (periodograms with a Hann taper, linear trend removed,
   averaged over the profiles) of the soft-tissue, cortical (where at least
   1 mm long) and trabecular segments, with the AR(2) spectrum fitted to the
   trabecular segments (Yule–Walker on their mean autocovariance);
2b. the cortical and trabecular spectra over the soft tissue's (the scanner
   noise, itself correlated);
3. a spectrogram along the normal: the mean power spectrum of a 1 mm window
   sliding down the profile, with the median provided periosteal and
   endosteal depths; and below it the local variance (linear trend removed,
   0.4 mm windows) over the soft tissue's, against depth.

    python extension_ideas/spectral_texture_profile.py /path/to/TRIKNEE TRIKNEE_22_TR_1
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))
from aim import read_aim  # noqa: E402

import cortical_bone_mapping_rs as cbm  # noqa: E402

OUT, IN = 2.0, 6.0  # mm outside and inside the surface
PATCH_MM = 8.0  # side of each patch, in-plane (plateau) or along the wall
TRAB_FROM, TRAB_LEN = 0.3, 3.5  # trabecular segment: mm beyond the endosteal edge, length
WINDOW_MM = 1.0  # spectrogram window
VAR_WINDOW_MM = 0.4  # local-variance window
IMAGES = HERE / "images"


def read(folder, name):
    base = str(Path(folder) / name)
    raw, _, sp, (a, b) = read_aim(base + ".AIM")
    cort = read_aim(base + "_CORT_MASK.AIM")[0] > 0
    trab = read_aim(base + "_TRAB_MASK.AIM")[0] > 0
    roi = np.zeros(cort.shape, bool)
    for f in sorted(Path(folder).glob(name + "_ROI3?_MASK.AIM")):
        roi |= read_aim(str(f))[0] > 0
    return raw, (a, b), cort, trab, roi, tuple(float(s) for s in sp)


def boxes(cort, trab, roi, sp):
    """The two patches' boxes (voxel slices), each with room for the profiles."""
    bone = cort | trab
    pad = [int(np.ceil((max(OUT, IN) + 1.0) / s)) for s in sp]
    half = [int(round(PATCH_MM / 2 / s)) for s in sp]
    # plateau: the centre of the high-x (medial) regions, from the bone's top down
    medial = roi.copy()
    medial[:, :, : roi.shape[2] // 2] = False
    z, y, x = np.nonzero(medial)
    cy, cx = int(np.median(y)), int(np.median(x))
    col = bone[:, cy, cx]
    top = int(np.flatnonzero(col).max())
    plateau = (slice(top - pad[0], top + pad[0]), slice(cy - half[1] - pad[1], cy + half[1] + pad[1]),
               slice(cx - half[2] - pad[2], cx + half[2] + pad[2]))
    # wall: the anterior-most bone (lowest y) 12 mm above the scan's bottom
    z0 = int(np.flatnonzero(bone.any((1, 2))).min() + 12.0 / sp[0])
    ys, xs = np.nonzero(bone[z0])
    k = int(np.argmin(ys))
    wy, wx = int(ys[k]), int(xs[k])
    wall = (slice(z0 - half[0] - pad[0], z0 + half[0] + pad[0]), slice(max(wy - pad[1], 0), wy + pad[1]),
            slice(wx - half[2] - pad[2], wx + half[2] + pad[2]))
    def clip(box):
        return tuple(slice(max(b.start, 0), min(b.stop, n)) for b, n in zip(box, bone.shape))

    return {"plateau (medial)": (clip(plateau), 0), "anterior wall": (clip(wall), 1)}


def profiles(img, lab, sp, axis):
    """Image and label profiles along the inward normals of the bone mask's
    surface nodes in the patch's centre whose normal is within 30° of
    `axis` (0: the plateau faces up the tibia; 1: the anterior wall)."""
    bone = lab > 0
    options = cbm.Options.preset("knee", voxel=sp[1], spacing=sp)
    v, f, border = cbm.mask_surface(bone, sp, options=options)
    if len(v) == 0:
        raise SystemExit("no bone surface in the patch")
    border = border.astype(bool)
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(3):
        np.add.at(n, f[:, c], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # inward: the mask is inside a little along it for most nodes
    probe = np.round((v + 0.3 * n) / sp).astype(int)
    ok = np.all((probe >= 0) & (probe < bone.shape), axis=1)
    if bone[tuple(probe[ok].T)].mean() < 0.5:
        n = -n
    centre = np.array(bone.shape) * np.array(sp) / 2
    inner = np.abs(v - centre) <= PATCH_MM / 2
    inner[:, axis] = True
    keep = (np.abs(n[:, axis]) > np.cos(np.radians(30))) & inner.all(1) & ~border
    d = np.arange(-OUT, IN + 1e-9, sp[1])
    pts = v[keep, None, :] + d[None, :, None] * n[keep, None, :]
    idx = (pts / np.array(sp)).reshape(-1, 3).T
    y = ndimage.map_coordinates(img, idx, order=1, mode="nearest").reshape(len(pts), len(d))
    lp = ndimage.map_coordinates(lab, idx, order=0, mode="nearest").reshape(len(pts), len(d))
    return d, y, lp, v[keep], n[keep]


def edges(d, lp):
    """Per profile: the provided periosteal depth (first bone sample) and
    endosteal depth (first trabecular sample after the cortex)."""
    peri, endo = [], []
    for row in lp:
        b = np.flatnonzero(row > 0)
        t = np.flatnonzero(row == 2)
        peri.append(d[b[0]] if len(b) else np.nan)
        endo.append(d[t[0]] if len(t) else np.nan)
    return np.array(peri), np.array(endo)


def spectrum(segments, fs):
    """Mean one-sided periodogram (Hann taper, linear trend removed)."""
    ps = [signal.periodogram(s, fs=fs, window="hann", detrend="linear", scaling="density") for s in segments]
    return ps[0][0], np.mean([p for _, p in ps], axis=0)


def ar2(segments, fs):
    """AR(2) by Yule–Walker on the segments' mean autocovariance (linear trend
    removed): (a1, a2, s2), the one-sided spectral density, and the period
    (mm) and pole radius of its resonance."""
    acov = np.zeros(3)
    for s in segments:
        r = signal.detrend(s)
        acov += [np.mean(r * r), np.mean(r[1:] * r[:-1]), np.mean(r[2:] * r[:-2])]
    acov /= len(segments)
    a1, a2 = np.linalg.solve([[acov[0], acov[1]], [acov[1], acov[0]]], acov[1:])
    s2 = acov[0] - a1 * acov[1] - a2 * acov[2]
    f = np.linspace(0, fs / 2, 400)
    z = np.exp(-2j * np.pi * f / fs)
    dens = 2 * s2 / fs / np.abs(1 - a1 * z - a2 * z * z) ** 2
    poles = np.roots([1, -a1, -a2])
    radius = float(np.abs(poles).max())
    omega = float(np.abs(np.angle(poles)).max())
    period = 2 * np.pi / omega / fs if omega > 0 else np.inf
    return (a1, a2, s2), f, dens, period, radius


def coarse_surface(bone, sp, k):
    """The bone mask's surface from every `k`-th voxel (for display)."""
    sub = np.ascontiguousarray(bone[::k, ::k, ::k])
    spk = tuple(s * k for s in sp)
    options = cbm.Options.preset("knee", voxel=spk[1], spacing=spk)
    v, f, _ = cbm.mask_surface(sub, spk, options=options)
    return v, f


SITE_COLOURS = ("#e8434f", "#2a7de1")


def render_context(bone_surface, sites, every=120):
    """The bone's surface, translucent, with every `every`-th sampled profile
    of each site as a line from its outer to its inner end."""
    import pyvista as pv

    from _common import plotter, pv_mesh, screenshot

    p = plotter((1000, 850))
    p.add_mesh(pv_mesh(*bone_surface), color="#d9c7a3", smooth_shading=True, ambient=0.3, diffuse=0.7,
               specular=0.1, opacity=0.35)
    for (name, s), colour in zip(sites.items(), SITE_COLOURS):
        a = s["start"][::every] - OUT * s["normal"][::every]
        b = s["start"][::every] + IN * s["normal"][::every]
        pts = np.empty((2 * len(a), 3))
        pts[0::2], pts[1::2] = a, b
        lines = np.hstack([np.full((len(a), 1), 2), np.arange(2 * len(a)).reshape(-1, 2)]).ravel()
        p.add_mesh(pv.PolyData(pts[:, ::-1], lines=lines), color=colour, line_width=2)
        # the label 5 mm outside the patch, clear of its profiles
        outward = -s["normal"].mean(0)
        at = s["start"].mean(0) + 5.0 * outward / np.linalg.norm(outward)
        p.add_point_labels(pv.PolyData(np.array([at[::-1]])), [name], font_size=20, text_color=colour,
                           shape_color="white", shape_opacity=0.7, show_points=False, always_visible=True)
    p.view_vector((0.35, -1.0, 0.55), viewup=(0, 0, 1))
    p.camera.zoom(1.25)
    return screenshot(p)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raw, (a, b), cort, trab, roi, sp = read(*sys.argv[1:])
    sites = {}
    for name, (box, axis) in boxes(cort, trab, roi, sp).items():
        img = raw[box].astype(np.float32) * np.float32(a) + np.float32(b)
        lab = np.where(cort[box], 1, np.where(trab[box], 2, 0)).astype(np.uint8)
        d, y, lp, start, normal = profiles(img, lab, sp, axis)
        peri, endo = edges(d, lp)
        print(f"{name}: {len(y)} profiles, provided cortex {np.nanmedian(endo - peri):.2f} mm (median)", flush=True)
        origin = np.array([s.start for s in box]) * np.array(sp)
        sites[name] = dict(d=d, y=y, lp=lp, peri=peri, endo=endo, start=start + origin, normal=normal)
    # the whole bone's surface for the context render, on every 4th voxel
    bone_surface = coarse_surface(cort | trab, sp, 4)
    del raw, cort, trab, roi
    fs = 1.0 / sp[1]  # samples per mm
    IMAGES.mkdir(exist_ok=True)

    # 0. where the profiles come from
    fig, ax = plt.subplots(figsize=(10, 8.5), layout="constrained")
    ax.imshow(render_context(bone_surface, sites))
    ax.set_title("the provided bone surface and every 120th sampled profile (2 mm outside to 6 mm inside)")
    ax.axis("off")
    fig.savefig(IMAGES / "spectral_context.png", dpi=110)
    plt.close(fig)

    # 1. profiles
    fig, axes = plt.subplots(1, len(sites), figsize=(13, 4.2), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, (name, s) in zip(axes, sites.items()):
        for i in rng.choice(len(s["y"]), 3, replace=False):
            ax.plot(s["d"], s["y"][i], lw=1)
        p, e = np.nanmedian(s["peri"]), np.nanmedian(s["endo"])
        ax.axvspan(p, e, color="tab:green", alpha=0.15, label="provided cortex (median)")
        ax.axvspan(e, IN, color="tab:blue", alpha=0.08, label="provided trabecular")
        ax.set_title(f"{name}: {len(s['y'])} profiles, 3 shown")
        ax.set_xlabel("depth below the surface (mm)")
    axes[0].set_ylabel("mg HA/cm³")
    axes[0].legend(loc="lower right")
    fig.savefig(IMAGES / "spectral_profiles.png", dpi=110)
    plt.close(fig)

    # 2. segment spectra, with the AR(2) fit to the trabecular segments
    fig, grid = plt.subplots(2, len(sites), figsize=(13, 7.6), layout="constrained", sharey="row", sharex=True,
                             height_ratios=(3, 2))
    for c, (name, s) in enumerate(sites.items()):
        ax, ex = grid[0, c], grid[1, c]
        d = s["d"]
        soft = [r[(d >= -OUT) & (d <= p - 0.3)] for r, p in zip(s["y"], s["peri"]) if p - 0.3 + OUT >= 1.0]
        cortex = [r[(d >= p + 0.1) & (d <= e - 0.1)] for r, p, e in zip(s["y"], s["peri"], s["endo"])
                  if e - p - 0.2 >= 1.0]
        trabec = [r[(d >= e + TRAB_FROM) & (d < e + TRAB_FROM + TRAB_LEN)] for r, e in zip(s["y"], s["endo"])
                  if np.isfinite(e) and e + TRAB_FROM + TRAB_LEN <= IN]
        n_seg = min(len(x) for x in trabec)
        trabec = [x[:n_seg] for x in trabec]
        n_cmp = min(len(x) for x in soft + trabec)  # one length, for the ratio
        _, p_soft = spectrum([x[:n_cmp] for x in soft], fs)
        for segs, colour, label in ((soft, "0.5", "soft tissue"), (cortex, "tab:green", "cortex"),
                                    (trabec, "tab:blue", "trabecular")):
            if len(segs) < 5:
                continue
            n_min = min(len(x) for x in segs)
            f, p = spectrum([x[:n_min] for x in segs], fs)
            ax.semilogy(f[1:], p[1:], color=colour, lw=1.6, label=f"{label} ({len(segs)} segments, {n_min / fs:.1f} mm)")
            if label != "soft tissue" and n_min >= n_cmp:
                f2, p2 = spectrum([x[:n_cmp] for x in segs], fs)
                ex.semilogy(f2[1:], p2[1:] / p_soft[1:], color=colour, lw=1.6, label=label)
        ex.axhline(1.0, color="0.5", lw=1)
        ex.set_xlabel("spatial frequency along the normal (cycles/mm)")
        ex.legend(fontsize=9)
        (a1, a2, s2), f, dens, period, radius = ar2(trabec, fs)
        ax.semilogy(f[1:], dens[1:], "k--", lw=1.2,
                    label=f"AR(2) fit: period {period:.2f} mm, pole radius {radius:.2f}")
        ax.set_title(name)
        ax.legend(fontsize=9)
        s["ar2"] = dict(a1=a1, a2=a2, s2=s2, period_mm=period, radius=radius)
        print(name, "AR(2)", s["ar2"], flush=True)
    grid[0, 0].set_ylabel("power density ((mg HA/cm³)² mm)")
    grid[1, 0].set_ylabel(f"over soft tissue ({n_cmp / fs:.1f} mm segments)")
    fig.savefig(IMAGES / "spectral_segments.png", dpi=110)
    plt.close(fig)

    # 3. spectrograms along the normal
    fig, grid = plt.subplots(2, len(sites), figsize=(13, 8.0), layout="constrained", sharey="row", sharex=True)
    axes = grid[0]
    w = int(round(WINDOW_MM * fs))
    wv = int(round(VAR_WINDOW_MM * fs))
    for c, (ax, (name, s)) in enumerate(zip(axes, sites.items())):
        d, y = s["d"], s["y"]
        centres, rows = [], []
        for i0 in range(0, len(d) - w, max(w // 4, 1)):
            f, p = spectrum(list(y[:, i0:i0 + w]), fs)
            centres.append(d[i0 + w // 2])
            rows.append(p)
        P = np.log10(np.array(rows).T[1:] + 1e-12)
        im = ax.pcolormesh(centres, f[1:], P, shading="nearest", cmap="magma")
        for depth, style, label in ((np.nanmedian(s["peri"]), "w-", "provided periosteal"),
                                    (np.nanmedian(s["endo"]), "c--", "provided endosteal")):
            ax.axvline(depth, color=style[0], ls=style[1:], lw=1.4, label=label)
        ax.set_title(f"{name}: {WINDOW_MM:.0f} mm windows")
        ax.legend(loc="upper right", fontsize=9)
        # the local variance (linear trend removed) in short windows, over the
        # soft tissue's: the zeroth-order texture measure
        var = np.array([np.mean(np.var(signal.detrend(y[:, i0:i0 + wv], axis=1), axis=1))
                        for i0 in range(len(d) - wv)])
        depth = d[wv // 2:wv // 2 + len(var)]
        noise = var[depth <= np.nanmedian(s["peri"]) - 0.5].mean()
        vx = grid[1, c]
        vx.plot(depth, var / noise, color="k", lw=1.6)
        vx.axhline(1.0, color="0.5", lw=1)
        for dd, ls in ((np.nanmedian(s["peri"]), "-"), (np.nanmedian(s["endo"]), "--")):
            vx.axvline(dd, color="tab:cyan" if ls == "--" else "0.3", ls=ls, lw=1.4)
        vx.set_xlabel("depth below the surface (mm)")
    axes[0].set_ylabel("spatial frequency (cycles/mm)")
    grid[1, 0].set_ylabel(f"local variance / soft tissue's ({VAR_WINDOW_MM:.1f} mm windows)")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("log₁₀ power density")
    fig.savefig(IMAGES / "spectral_spectrogram.png", dpi=110)
    plt.close(fig)
    print("wrote", IMAGES)


if __name__ == "__main__":
    main()
