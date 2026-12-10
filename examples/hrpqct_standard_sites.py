"""HR-pQCT standard sites: the ultradistal radius and tibia, refined from our
own start with the 1D global regularised method, with the step and the
spectral profile model (without and with cortical pores), and compared with
the scans' provided compartments (the periosteal, cortical and trabecular
masks of the standard analysis) and bone segmentations (see
``docs/examples.md``, "HR-pQCT radius and tibia").

The scans (XtremeCT II, 60.7 µm voxels, 168 slices; one participant's left
radius at time point 0 and left tibia at time points 0 and 1) are not part
of the repository. They are found in FOLDER by their names' endings
(``*_RL_00.AIM``: left radius, time point 0; ``*_TL_01.AIM``: left tibia,
time point 1) and called only by site and time point (``radius_t0``), so
nothing here identifies the study or the participant.

Pipeline, per scan:

1. our start: bones labelled at 320 mg HA/cm³ (``cbm.label_bones``), the
   radius or tibia the largest, ``cbm.bone_hulls`` with a 4 mm closing;
2. ``cbm.refine_bones`` on that bone (the ulna or fibula excluded) with the
   library's radius/tibia presets (``cbm.Options.preset`` and
   ``cbm.RefineOptions.preset``);
3. outputs: convergence, the spectral model's estimates, the fitted
   thickness per node, and Ct.Th, the mean local thickness
   (local-thickness-rs) of the refined cortical mask, refined and provided;
   against the provided compartments (``*_MASK.AIM``, ``*_CORT_MASK.AIM``,
   ``*_TRAB_MASK.AIM``): Dice of bone, cortex and trabecular region, and the
   distances between the refined and provided periosteal and endosteal
   surfaces (mean, 95th percentile, maximum: the Hausdorff distance); and
   the containment of the provided bone segmentations (``*_CORT_SEG.AIM``,
   ``*_TRAB_SEG.AIM``): the share of the provided cortical bone in the
   refined cortex and in the refined trabecular region, of the provided
   trabecular bone in the refined trabecular region and in the refined
   cortex, and of the provided bone outside the refined bone. All leave out
   ``MARGIN_MM`` at each end of the stack, where the bone is cut. And the
   large pores of the provided cortex (dark components of at least
   ``PORE_VOXELS`` voxels, darker than halfway from the cortex's median to
   soft tissue, not touching the trabecular region, and at least 3 voxels
   from both provided surfaces): the share of their voxels in the refined
   cortex, trabecular region and background.

Writes to the repository a summary only: the statistics per scan and
method (``results/hrpqct_standard_sites.json``, without the per-fit
histories) and two axial slices per scan, predicted, provided and their
errors (``images/hrpqct_standard_sites.png``). Writes the full review set
to OUT, a folder outside the repository: hrpqct_standard_sites.json with
every fit's history, and per scan sections with the provided bone
segmentations and the refined masks, with the provided bone they misplace
and the provided compartments' outlines; comparisons on slices along the
shaft and on the best and worst slices; the fitted thickness unrolled
around the shaft and on the 3D surface; each refinement's convergence.

    python examples/hrpqct_standard_sites.py /path/to/scans OUT
    python examples/hrpqct_standard_sites.py ... OUT --redraw   # from the last run, if the code is unchanged
"""

import re
import sys
import time
from pathlib import Path

import numpy as np

import cortical_bone_mapping_rs as cbm
from _common import RESULTS, load_run, plotter, provenance, pv_mesh, save, save_run, screenshot, style, write_json
from aim import read_aim
from hrpqct_periarticular import labels_of, mean_thickness
from phantoms import unrolled

VOXEL = 0.0607  # mm
SCANS = ("radius_t0", "tibia_t0", "tibia_t1")  # site and time point; files found by find_scans
BONE_THRESHOLD = 320.0  # mg HA/cm³
CLOSING_MM = 4.0
METHODS = ("regularized", "spectral", "spectral_pores")
PRESET = "radius_tibia"  # cbm.Options.preset and cbm.RefineOptions.preset
SETTINGS = dict(progress_every=0)  # beside the preset
METHOD_SETTINGS = {"regularized": {}, "spectral": dict(profile_model="spectral"),
                   "spectral_pores": dict(profile_model="spectral", spectral_pores=True)}
PORE_VOXELS = 30
MARGIN_MM = 0.5  # left out of Ct.Th at each end of the stack
INPUTS = dict(voxel=VOXEL, scans=SCANS, threshold=BONE_THRESHOLD, closing=CLOSING_MM, preset=PRESET,
              settings=SETTINGS, methods=METHOD_SETTINGS, margin=MARGIN_MM, pore_voxels=PORE_VOXELS)


SITE_CODES = {"RL": "radius", "TL": "tibia"}


def find_scans(folder):
    """{scan id (site and time point, as in ``SCANS``): the file name stem}
    for the scans in ``folder`` (``*_RL_00.AIM``: radius, time point 0)."""
    found = {}
    for f in sorted(Path(folder).glob("*.AIM")):
        m = re.fullmatch(r".+_(RL|TL)_(\d\d)", f.stem)
        if m:
            found[f"{SITE_CODES[m[1]]}_t{int(m[2])}"] = f.stem
    missing = [s for s in SCANS if s not in found]
    if missing:
        raise SystemExit(f"no scan for {missing} in {folder}")
    return found


def read_scan(folder, scan):
    """The image in mg HA/cm³, the provided masks on the image's grid (the
    compartments as labels: 0 background, 1 cortex, 2 trabecular; the
    cortical and trabecular bone segmentations), and the spacing; the
    provided masks are used only for comparison. ``scan`` is an id of
    ``SCANS``."""
    stem = find_scans(folder)[scan]
    raw, pos0, sp, (a, b) = read_aim(Path(folder) / f"{stem}.AIM")

    def placed(kind):
        m, pos, _, _ = read_aim(Path(folder) / f"{stem}_{kind}.AIM")
        full = np.zeros(raw.shape, bool)
        off = [p - q for p, q in zip(pos, pos0)]
        dst = tuple(slice(max(o, 0), min(o + n, N)) for o, n, N in zip(off, m.shape, raw.shape))
        src = tuple(slice(d.start - o, d.stop - o) for d, o in zip(dst, off))
        full[dst] = m[src] > 0
        return full

    img = raw.astype(np.float32) * np.float32(a) + np.float32(b)
    ref = labels_of(placed("CORT_MASK"), placed("MASK") | placed("TRAB_MASK"))
    return img, ref, placed("CORT_SEG"), placed("TRAB_SEG"), tuple(float(s) for s in sp)


def surface_distances(a, b, keep, sp):
    """Distances (mm) from each boundary voxel of mask ``a`` to the boundary
    of ``b`` and back, over the slices ``keep``: mean, 95th percentile and
    maximum (the Hausdorff distance), symmetric. Boundaries are in-plane
    (each slice's mask edge), as the cut ends are not surfaces."""
    from scipy import ndimage

    st = np.zeros((3, 3, 3), bool)
    st[1] = ndimage.generate_binary_structure(2, 1)
    edge = lambda m: m & ~ndimage.binary_erosion(m, st, border_value=1)
    ea, eb = edge(a) & keep, edge(b) & keep
    da = ndimage.distance_transform_edt(~edge(b), sampling=sp)[ea]
    db = ndimage.distance_transform_edt(~edge(a), sampling=sp)[eb]
    d = np.concatenate([da, db])
    return dict(mean=float(d.mean()), p95=float(np.percentile(d, 95)), max=float(d.max()))


def compare(lab, ref, keep, sp):
    """Dice of bone, cortex and trabecular region, and the periosteal and
    endosteal surface distances, against the provided compartments."""
    dice = lambda u, v: float(2 * (u & v & keep).sum() / max(((u & keep).sum() + (v & keep).sum()), 1))
    return dict(dice_bone=dice(lab > 0, ref > 0), dice_cortex=dice(lab == 1, ref == 1),
                dice_trabecular=dice(lab == 2, ref == 2),
                periosteal=surface_distances(lab > 0, ref > 0, keep, sp),
                endosteal=surface_distances(lab == 2, ref == 2, keep, sp))


def containment(lab, cort, trab, keep):
    """Shares of the provided bone segmentations in the refined labels
    (module documentation), over the slices `keep`."""
    c, t = cort & keep, trab & keep
    share = lambda m, inside: float((m & inside).sum() / max(m.sum(), 1))
    return dict(cort_in_cortex=share(c, lab == 1), cort_in_trabecular=share(c, lab == 2),
                trab_in_trabecular=share(t, lab == 2), trab_in_cortex=share(t, lab == 1),
                bone_outside=share(c | t, lab == 0))


def large_pores(img, ref, keep):
    """The provided cortex's large pores (module documentation)."""
    from scipy import ndimage

    c = ref == 1
    soft = np.median(img[ndimage.binary_dilation(ref > 0, iterations=12)
                         & ~ndimage.binary_dilation(ref > 0, iterations=4)])
    dark = c & (img < 0.5 * (np.median(img[ndimage.binary_erosion(c, iterations=2)]) + soft))
    lab, n = ndimage.label(dark)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    touch = np.bincount(lab[ndimage.binary_dilation(ref == 2, iterations=2)].ravel(), minlength=n + 1)
    big = (size >= PORE_VOXELS) & (touch == 0)
    big[0] = False
    inner = (ndimage.distance_transform_edt(ref > 0) >= 3) & (ndimage.distance_transform_edt(ref != 2) >= 3)
    return big[lab] & inner & keep


def pores_labelled(lab, pores):
    """Shares of the pores' voxels in the refined cortex, trabecular region
    and background."""
    v = lab[pores]
    return dict(voxels=int(pores.sum()), cortex=float(np.mean(v == 1)), trabecular=float(np.mean(v == 2)),
                background=float(np.mean(v == 0)))


def start(img, sp):
    """Our start: bone labels, the largest bone's label, the starting masks."""
    labels, _ = cbm.label_bones(img, BONE_THRESHOLD, min_size=100000)
    starts = cbm.bone_hulls(labels, sp, closing_radius=CLOSING_MM)
    return labels, 1, starts


def run_method(method, img, starts, bone, sp, ref, cort, trab, pores):
    t0 = time.perf_counter()
    options = cbm.Options.preset(PRESET, voxel=VOXEL, spacing=sp, **SETTINGS, **METHOD_SETTINGS[method])
    rr = cbm.refine_bones(img, starts, sp, bones=[bone], options=options, refine=cbm.RefineOptions.preset(PRESET),
                          verbose=False, masks=True)[bone]
    elapsed = time.perf_counter() - t0
    lab = labels_of(rr.cortical_mask, rr.periosteal_mask)
    keep = np.zeros(img.shape, bool)
    m = int(np.ceil(MARGIN_MM / sp[0]))
    keep[m:img.shape[0] - m] = True
    r = rr.result
    t = r.params[:, 1]
    row = dict(time_s=round(elapsed, 1), moves=len(rr.history) - 1, converged=bool(rr.converged), nodes=int(r.n),
               rho_c=float(r.rho_c), thickness_median_mm=float(np.median(t)),
               thickness_p5_mm=float(np.percentile(t, 5)), thickness_p95_mm=float(np.percentile(t, 95)),
               ct_th_mm=mean_thickness(lab == 1, keep, sp),
               cortex_mm3=float((lab == 1).sum() * np.prod(sp)), bone_mm3=float((lab > 0).sum() * np.prod(sp)),
               reference=compare(lab, ref, keep, sp), containment=containment(lab, cort, trab, keep),
               large_pores=pores_labelled(lab, pores))
    if "spectral" in r.info:
        row["spectral"] = r.info["spectral"]
    print(method, row, flush=True)
    row["history"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()} for h in rr.history]
    nodes = (r.points, r.faces)
    return dict(row=row, labels=lab, nodes=nodes, thickness=t)


def run_scan(folder, name):
    img, ref, cort, trab, sp = read_scan(folder, name)
    labels, bone, starts = start(img, sp)
    del labels
    keep = np.zeros(img.shape, bool)
    m = int(np.ceil(MARGIN_MM / sp[0]))
    keep[m:img.shape[0] - m] = True
    provided = dict(ct_th_mm=mean_thickness(ref == 1, keep, sp), cortex_mm3=float((ref == 1).sum() * np.prod(sp)),
                    bone_mm3=float((ref > 0).sum() * np.prod(sp)))
    pores = large_pores(img, ref, keep)
    runs = {m: run_method(m, img, starts, bone, sp, ref, cort, trab, pores) for m in METHODS}
    del pores
    # what the figures need, on the bone's box padded by 1 mm
    lab = runs[METHODS[0]]["labels"] > 0
    idx = [np.flatnonzero(lab.any(tuple(j for j in range(3) if j != i))) for i in range(3)]
    pad = [int(np.ceil(1.0 / s)) for s in sp]
    box = tuple(slice(max(int(i.min()) - p, 0), min(int(i.max()) + p + 1, n))
                for i, p, n in zip(idx, pad, img.shape))
    shift = np.array([s.start for s in box]) * np.array(sp)
    figs = dict(img=img[box], spacing=sp, cort=cort[box], trab=trab[box], ref=ref[box],
                runs={m: dict(labels=v["labels"][box], nodes=(v["nodes"][0] - shift, v["nodes"][1]),
                              thickness=v["thickness"], history=v["row"]["history"]) for m, v in runs.items()})
    return dict(provided=provided, **{m: v["row"] for m, v in runs.items()}), figs


# ------------------------------------------------------------------ figures

CORTEX, TRAB, MISS = (0.1, 0.85, 0.2), (0.15, 0.45, 1.0), (1.0, 0.1, 0.1)
METHOD_LABELS = {"regularized": "1D regularised, step", "spectral": "1D regularised, spectral",
                 "spectral_pores": "1D regularised, spectral with pores"}
CLIM = (-200.0, 1400.0)  # mg HA/cm³
def title(scan):
    site, tp = scan.split("_")
    return f"{site}, time point {tp[1:]}"


def fig_sections(name, d, plt):
    """Three axial sections (a tenth, half and nine tenths up the stack) and
    a coronal one through the middle, with each method's refined masks."""
    img, sp = d["img"], d["spacing"]
    nz = img.shape[0]
    planes = [("axial", int(nz * f)) for f in (0.1, 0.5, 0.9)] + [("coronal", img.shape[1] // 2)]
    fig, axes = plt.subplots(len(METHODS) + 1, len(planes), figsize=(5.2 * len(planes), 5.0 * (len(METHODS) + 1)),
                             layout="constrained")
    prov_c, prov_t = d["cort"], d["trab"]
    for c, (plane, k) in enumerate(planes):
        cut = (lambda a: a[k]) if plane == "axial" else (lambda a: a[:, k])
        aspect = 1.0 if plane == "axial" else sp[0] / sp[2]
        origin = "upper" if plane == "axial" else "lower"
        for r in range(len(METHODS) + 1):
            ax = axes[r, c]
            ax.imshow(cut(img), cmap="gray", vmin=CLIM[0], vmax=CLIM[1], aspect=aspect, origin=origin)
            if r == 0:
                over = np.zeros(cut(prov_c).shape + (4,))
                over[cut(prov_c)] = (*CORTEX, 0.45)
                over[cut(prov_t)] = (*TRAB, 0.45)
                ax.imshow(over, aspect=aspect, origin=origin)
            else:
                lab = cut(d["runs"][METHODS[r - 1]]["labels"])
                over = np.zeros(lab.shape + (4,))
                over[lab == 1] = (*CORTEX, 0.45)
                over[lab == 2] = (*TRAB, 0.25)
                # provided bone the refined labels put elsewhere
                miss = (cut(prov_c) & (lab != 1)) | (cut(prov_t) & (lab != 2))
                over[miss] = (*MISS, 0.9)
                ax.imshow(over, aspect=aspect, origin=origin)
            # the provided compartments' outlines (periosteal and endosteal)
            refc = cut(d["ref"])
            ax.contour(refc > 0, [0.5], colors="yellow", linewidths=0.9, linestyles="--")
            ax.contour(refc == 2, [0.5], colors="yellow", linewidths=0.9, linestyles="--")
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{plane} {k}")
            if c == 0:
                ax.set_ylabel("provided bone segmentations" if r == 0 else METHOD_LABELS[METHODS[r - 1]], fontsize=13)
    fig.suptitle(f"{title(name)}: provided cortical and trabecular bone (top), refined masks (cortex green, "
                 f"trabecular blue) with the provided bone they misplace (red); provided compartments' "
                 f"outlines dashed yellow", fontsize=13)
    save_figure(fig, f"hrpqct_standard_sites_{name}_sections.png")


def fig_thickness(data, plt):
    """The fitted thickness per node: unrolled around the shaft (angle by
    height), and on the 3D surface."""
    from matplotlib import cm, colors

    tmax = float(np.nanpercentile(np.concatenate([r["thickness"] for d in data.values() for r in d["runs"].values()]),
                                  98))
    fig, axes = plt.subplots(len(data), 2 * len(METHODS), figsize=(5.0 * 2 * len(METHODS), 4.6 * len(data)),
                             layout="constrained")
    for r, (name, d) in enumerate(data.items()):
        for c, method in enumerate(METHODS):
            run = d["runs"][method]
            ax = axes[r, c]
            unrolled(ax, run, "thickness", "viridis", 0.0, tmax, d["spacing"])
            ax.set_title(f"{title(name)}\n{METHOD_LABELS[method]}", fontsize=11)
            ax.set_xlabel("angle around the shaft (°)")
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_ylabel("height (mm)")
            p = plotter((640, 640))
            p.add_mesh(pv_mesh(*run["nodes"], run["thickness"], "t"), scalars="t", cmap="viridis", clim=(0.0, tmax),
                       show_scalar_bar=False, smooth_shading=True, ambient=0.35, diffuse=0.7, specular=0.0)
            p.view_vector((1.0, -0.6, -0.8), viewup=(1, 0, 0))
            p.camera.zoom(1.25)
            ax3 = axes[r, len(METHODS) + c]
            ax3.imshow(screenshot(p))
            ax3.set_axis_off()
            ax3.set_title(f"{METHOD_LABELS[method]}, 3D", fontsize=11)
    sm = cm.ScalarMappable(norm=colors.Normalize(0.0, tmax), cmap="viridis")
    fig.colorbar(sm, ax=axes, shrink=0.5, pad=0.01).set_label("fitted cortical thickness (mm)")
    save_figure(fig, "hrpqct_standard_sites_thickness.png")


def fig_convergence(data, plt):
    """Per scan and method, fit by fit: the vertices still moving one way
    (converged at none) and the mask's change in the move that followed."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")
    for name, d in data.items():
        for method, ls in zip(METHODS, ("--", "-", ":")):
            h = d["runs"][method]["history"]
            k = np.arange(len(h))
            line, = axes[0].plot(k, [max(e["still_moving"], 0.5) for e in h], "o" + ls, ms=4,
                                 label=f"{title(name)}, {METHOD_LABELS[method]}")
            axes[1].plot(k[:-1], [e["mask_change"] for e in h[:-1]], "o" + ls, ms=4, color=line.get_color())
    axes[0].set(yscale="log", xlabel="fit", ylabel="vertices (0 drawn at 0.5)",
                title="vertices in regions still moving one way")
    axes[1].set(yscale="log", xlabel="move after fit", ylabel="mask change (voxels)",
                title="voxels that changed side, as a mean depth over the surface")
    axes[0].legend(fontsize=8)
    save_figure(fig, "hrpqct_standard_sites_convergence.png")


def slice_dice(pred, ref):
    """Cortical Dice per axial slice (NaN where neither has cortex)."""
    p, r = pred == 1, ref == 1
    inter = (p & r).sum((1, 2))
    total = p.sum((1, 2)) + r.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, 2 * inter / total, np.nan)


def overlay_labels(ax, img, lab, alpha=0.5):
    ax.imshow(img, cmap="gray", vmin=CLIM[0], vmax=CLIM[1])
    over = np.zeros(lab.shape + (4,))
    over[lab == 1] = (*CORTEX, alpha)
    over[lab == 2] = (*TRAB, alpha * 0.6)
    ax.imshow(over)


def overlay_errors(ax, img, pred, ref):
    """Where the labels differ: cortex predicted, not in the reference (red);
    reference cortex not predicted (magenta); bone/background disagreement
    (yellow)."""
    ax.imshow(img, cmap="gray", vmin=CLIM[0], vmax=CLIM[1])
    over = np.zeros(pred.shape + (4,))
    over[(pred > 0) != (ref > 0)] = (1.0, 0.85, 0.1, 0.9)
    over[(pred == 1) & (ref == 2)] = (1.0, 0.1, 0.1, 0.9)
    over[(pred == 2) & (ref == 1)] = (0.85, 0.1, 0.85, 0.9)
    ax.imshow(over)


def slice_render(run, sp, slices, size=(1600, 1100)):
    """The refined surface with each of ``slices`` as a red ring; the render
    (its white margins cropped) and, per slice, the pixel (x, y) of the
    ring's right-most point in it."""
    mesh = pv_mesh(*run["nodes"])
    p = plotter(size)
    p.add_mesh(mesh, color="lightgrey", smooth_shading=True, ambient=0.3, diffuse=0.7, specular=0.0)
    rings = []
    for k in slices:
        ring = mesh.slice(normal="z", origin=(0.0, 0.0, k * sp[0]))
        rings.append(ring)
        if ring.n_points:
            p.add_mesh(ring.tube(radius=0.12), color="red")
    p.view_vector((1.0, -0.8, 0.5), viewup=(0, 0, 1))
    p.camera.zoom(1.0)
    p.render()
    ren, h = p.renderer, p.window_size[1]
    anchors = []
    for ring in rings:
        best = None
        for q in ring.points[:: max(1, ring.n_points // 400)]:
            ren.SetWorldPoint(*q, 1.0)
            ren.WorldToDisplay()
            x, y, _ = ren.GetDisplayPoint()
            if best is None or x > best[0]:
                best = (x, h - y)
        anchors.append(best)
    shot = screenshot(p)
    ink = np.argwhere((shot[..., :3] < 250).any(-1))
    (y0, x0), (y1, x1) = ink.min(0) - 10, ink.max(0) + 10
    y0, x0 = max(y0, 0), max(x0, 0)
    return shot[y0:y1, x0:x1], [None if a is None else (a[0] - x0, a[1] - y0) for a in anchors]


def fig_compare(name, d, method, plt):
    """Predicted masks, reference masks and their errors on axial slices,
    in two figures: three slices spaced along the shaft, and the two best
    and the two worst by cortical Dice (the cut ends left out)."""
    img, ref = d["img"], d["ref"]
    pred = d["runs"][method]["labels"]
    nz = img.shape[0]
    m = int(np.ceil(MARGIN_MM / d["spacing"][0]))
    dice = slice_dice(pred, ref)
    dice[:m] = dice[nz - m:] = np.nan
    order = [k for k in np.argsort(dice) if np.isfinite(dice[k])]
    shaft = {int(nz * f): "shaft" for f in (0.2, 0.5, 0.8)}
    extremes = {int(k): "best" for k in order[::-1][:2]}
    extremes.update({int(k): "worst" for k in order[:2]})
    compare_figure(name, d, method, plt, shaft, dice, "shaft")
    compare_figure(name, d, method, plt, extremes, dice, "best_worst")


def compare_figure(name, d, method, plt, why, dice, tag, height=10.0):
    """One comparison figure: a row per slice of ``why`` ({slice: reason}),
    from the top of the stack down, as predicted, reference and errors; the
    refined surface on the left with each slice as a red ring labelled with
    its row's letter. Sized to one screen's height, the panels as wide as
    the slices and the render about a third of the width."""
    from matplotlib.patches import Patch

    img, ref, sp = d["img"], d["ref"], d["spacing"]
    run = d["runs"][method]
    pred = run["labels"]
    rows = sorted(why, reverse=True)  # the top of the stack first, as in the render
    render, anchors = slice_render(run, sp, rows)
    head = 0.9  # inches for the titles
    row_h = (height - head) / len(rows)
    img_w = row_h * img.shape[2] / img.shape[1]
    label_w, render_w = 1.25, 1.5 * img_w
    fig = plt.figure(figsize=(render_w + label_w + 3 * img_w, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0)
    gs = fig.add_gridspec(len(rows), 5, width_ratios=[render_w, label_w, img_w, img_w, img_w])
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.imshow(render)
    ax0.set_axis_off()
    ax0.set_title("refined surface; the slices in red", fontsize=13)
    for r, k in enumerate(rows):
        letter = "ABCDEFGHIJ"[r]
        lab = fig.add_subplot(gs[r, 1])
        lab.set_axis_off()
        text = f"{letter}\nslice {k}\n{why[k]}" + (f"\nDice {dice[k]:.3f}" if np.isfinite(dice[k]) else "")
        lab.text(0.95, 0.5, text, ha="right", va="center", fontsize=13, transform=lab.transAxes)
        axes = [fig.add_subplot(gs[r, c]) for c in range(2, 5)]
        overlay_labels(axes[0], img[k], pred[k])
        overlay_labels(axes[1], img[k], ref[k])
        overlay_errors(axes[2], img[k], pred[k], ref[k])
        for ax in axes:
            ax.set_axis_off()
        if r == 0:
            for ax, t in zip(axes, ("predicted", "reference", "errors")):
                ax.set_title(t, fontsize=14)
        if anchors[r] is not None:
            # each letter its own distance from the ring's end: adjacent slices' rings coincide
            ax0.annotate(letter, anchors[r], xytext=(6 + 15 * r, 0), textcoords="offset points",
                         va="center", fontsize=14, fontweight="bold", color="red")
    handles = [Patch(color=CORTEX, label="cortex"), Patch(color=TRAB, label="trabecular"),
               Patch(color=(1.0, 0.1, 0.1), label="cortex, not in reference"),
               Patch(color=(0.85, 0.1, 0.85), label="reference cortex, missed"),
               Patch(color=(1.0, 0.85, 0.1), label="bone / background")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.01), fontsize=12, frameon=False)
    fig.suptitle(f"{title(name)}: {METHOD_LABELS[method]}", fontsize=16)
    save_figure(fig, f"hrpqct_standard_sites_{name}_{method}_compare_{tag}.png")


OUT = None  # the output folder (main)


def save_figure(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print("wrote", OUT / name)


DOCS_METHOD = "regularized"


def fig_docs(data, plt):
    """The repository's summary figure: per scan, two axial slices (a third
    and two thirds up the stack) as predicted, provided and their errors."""
    from matplotlib.patches import Patch

    rows = [(scan, int(d["img"].shape[0] * f)) for scan, d in data.items() for f in (1 / 3, 2 / 3)]
    widths = [d["img"].shape[2] / d["img"].shape[1] for d in data.values()]
    fig = plt.figure(figsize=(3 * 2.6 * max(widths) + 1.4, 2.6 * len(rows) + 1.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0)
    gs = fig.add_gridspec(len(rows), 4, width_ratios=[0.5, 1, 1, 1])
    for r, (scan, k) in enumerate(rows):
        d = data[scan]
        img, ref, pred = d["img"][k], d["ref"][k], d["runs"][DOCS_METHOD]["labels"][k]
        lab = fig.add_subplot(gs[r, 0])
        lab.set_axis_off()
        lab.text(0.95, 0.5, f"{title(scan).replace(', ', chr(10))}\nslice {k}", ha="right", va="center",
                 fontsize=12, transform=lab.transAxes)
        axes = [fig.add_subplot(gs[r, c]) for c in (1, 2, 3)]
        overlay_labels(axes[0], img, pred)
        overlay_labels(axes[1], img, ref)
        overlay_errors(axes[2], img, pred, ref)
        for ax in axes:
            ax.set_axis_off()
        if r == 0:
            for ax, t in zip(axes, ("refined", "provided", "differences")):
                ax.set_title(t, fontsize=14)
    handles = [Patch(color=CORTEX, label="cortex"), Patch(color=TRAB, label="trabecular"),
               Patch(color=(1.0, 0.1, 0.1), label="refined cortex, provided trabecular"),
               Patch(color=(0.85, 0.1, 0.85), label="provided cortex, refined trabecular"),
               Patch(color=(1.0, 0.85, 0.1), label="bone / background")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=11, frameon=False)
    save(fig, "hrpqct_standard_sites.png")


def docs_summary(rows):
    """The statistics per scan and method, without the per-fit histories."""
    return {scan: {k: ({kk: vv for kk, vv in v.items() if kk != "history"} if isinstance(v, dict) else v)
                   for k, v in row.items()} for scan, row in rows.items()}


def draw(data):
    plt = style()
    for name, d in data.items():
        fig_sections(name, d, plt)
        for method in METHODS:
            fig_compare(name, d, method, plt)
    fig_thickness(data, plt)
    fig_convergence(data, plt)
    fig_docs(data, plt)


def main():
    """``hrpqct_standard_sites.py FOLDER [--redraw]``"""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    global OUT
    OUT = Path(args[1])
    saved = load_run("hrpqct_standard_sites", __file__, INPUTS) if "--redraw" in sys.argv else None
    if saved is None:
        prov = provenance(__file__, INPUTS)
        rows, data = {}, {}
        for name in SCANS:
            print(name, flush=True)
            rows[name], data[name] = run_scan(args[0], name)
        write_json(OUT / "hrpqct_standard_sites.json", prov, dict(scans=rows))
        write_json(RESULTS / "hrpqct_standard_sites.json", prov, dict(scans=docs_summary(rows)))
        save_run("hrpqct_standard_sites", prov, data)
    else:
        data = saved["data"]
    draw(data)


if __name__ == "__main__":
    main()
