"""Figures for the spectral profile model's explanation (docs/spectral.md),
on profiles sampled from an HR-pQCT scan of a proximal tibia.

The profiles are those of ``extension_ideas/spectral_texture_profile.py``:
two patches of the provided bone mask's surface, the medial plateau inside
the periarticular regions (a thin subchondral plate) and the anterior wall
(a thinner cortex), sampled along the inward normals at the voxel spacing,
2 mm outside to 6 mm inside. The provided cortical and trabecular masks give
a reference thickness per profile; they are not ground truth.

The model is re-implemented here in a few lines of NumPy for illustration:
the dense Gaussian likelihood, the Kalman filter that evaluates it, and the
estimation of the noise and texture as the library does it (AR(2)s fitted
over a window of lags, the cortex's amplitude from its variogram, the
identifiability and Bhatia–Davis rules), per site. The library's
implementation (Rust) is tested to equal the dense likelihood; this script
does not use it to fit. Figures 2 and 3 also show generic processes.

    python examples/spectral_illustrations.py /path/to/TRIKNEE TRIKNEE_22_TR_1
"""

import json
import sys

import numpy as np
from scipy import optimize
from scipy.special import erf, ndtr

from _common import RESULTS, ROOT, save, style

sys.path.insert(0, str(ROOT / "extension_ideas"))
import spectral_texture_profile as stp  # noqa: E402  (the scan's sampling)

PER_SITE = 200   # profiles fitted per site
SEED = 0
# the library's estimation constants (crates/.../fit/spectral/estimate.rs)
MAX_LAG = 32
MIN_LAGS = 3
MAX_MEAN_SHARE = 0.25
CORTEX_LAGS = 4
ROUNDS = 6


def rho_c():
    """The scan's cortical density, as the library estimated it."""
    d = json.loads((RESULTS / "hrpqct_periarticular.json").read_text(encoding="utf-8"))
    return float(d["methods"]["regularized"]["rho_c"])


# ------------------------------------------------------------------ the step model

def step(x, p, rc):
    """Blurred soft tissue / cortex / trabecular step; p = (m, t, sigma, rho_s, rho_b)."""
    m, t, s, rs, rb = p
    a = 0.5 * (1 + erf((x - m + t / 2) / (s * np.sqrt(2))))
    b = 0.5 * (1 + erf((x - m - t / 2) / (s * np.sqrt(2))))
    return rs + (rc - rs) * a + (rb - rc) * b


def fit_step(x, y, p0, rc):
    r = optimize.least_squares(lambda p: step(x, p, rc) - y, p0, x_scale=(0.1, 0.1, 0.02, 50, 50),
                               bounds=([-2, 0.05, 0.01, -1000, -1000], [6, 5, 0.5, 2000, 2000]))
    return r.x


def edges(p):
    return p[0] - p[1] / 2, p[0] + p[1] / 2


# ------------------------------------------------------------------ the processes

def ar2_spectrum(a1, a2, s2, f):
    """Power spectral density of an AR(2) at f cycles per sample."""
    z = np.exp(-2j * np.pi * f)
    return s2 / np.abs(1 - a1 * z - a2 * z ** 2) ** 2


def ar1_spectrum(var, phi, f):
    z = np.exp(-2j * np.pi * f)
    return var * (1 - phi ** 2) / np.abs(1 - phi * z) ** 2


def ar2_stationary(a1, a2, s2):
    g0 = s2 * (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
    return g0, a1 * g0 / (1 - a2)


def ar2_acf(a1, a2, n):
    r = [1.0, a1 / (1 - a2)]
    for _ in range(2, n):
        r.append(a1 * r[-1] + a2 * r[-2])
    return np.array(r[:n])


def ar2_acov(ar, n):
    """Autocovariances at lags 0..n-1 of the AR(2) ar = (a1, a2, s2)."""
    if ar[2] <= 0:
        return np.zeros(n)
    return ar2_acf(ar[0], ar[1], n) * ar2_stationary(*ar)[0]


def ar2_long_run(ar):
    return ar[2] / (1 - ar[0] - ar[1]) ** 2 if ar[2] > 0 else 0.0


def with_variance(a1, a2, var):
    """The AR(2) (a1, a2, s2) of stationary variance var."""
    return a1, a2, var * (1 + a2) * ((1 - a2) ** 2 - a1 ** 2) / (1 - a2)


def correlation_length(ar, h):
    """Half the long-run variance over the variance, in mm (samples h apart)."""
    return 0.5 * ar2_long_run(ar) / ar2_stationary(*ar)[0] * h if ar[2] > 0 else 0.0


OFF = (0.0, 0.0, 0.0)


def polar(r, w, g0):
    """AR(2) coefficients (a1, a2, s2) of poles r e^{±iw} and variance g0."""
    a1, a2 = 2 * r * np.cos(w), -r * r
    return a1, a2, g0 / ar2_stationary(a1, a2, 1.0)[0]


def poles(tex):
    return np.roots([1, -tex[0], -tex[1]])


def simulate_ar2(a1, a2, s2, n, rng):
    g0, g1 = ar2_stationary(a1, a2, s2)
    c = np.linalg.cholesky([[g0, g1], [g1, g0]])
    e = list(c @ rng.standard_normal(2))[::-1]
    for _ in range(n - 2):
        e.append(a1 * e[-1] + a2 * e[-2] + np.sqrt(s2) * rng.standard_normal())
    return np.array(e[:n])


def simulate_ar1(var, phi, n, rng):
    v = [np.sqrt(var) * rng.standard_normal()]
    for _ in range(n - 1):
        v.append(phi * v[-1] + np.sqrt(var * (1 - phi ** 2)) * rng.standard_normal())
    return np.array(v)



def gate(x, p, kappa):
    m, t, s = p[0], p[1], abs(p[2])
    return kappa * ndtr((x - m + t / 2) / s) + (1 - kappa) * ndtr((x - m - t / 2) / s)


# ------------------------------------------------------------------ the likelihood

def kalman(r, g, tex, noise, trace=False):
    """Negative log-likelihood of residuals r (rows: profiles) with texture
    gate g, by the Kalman filter with state (eps_j, eps_j-1, nu_j, nu_j-1)
    (texture and noise both AR(2): (a1, a2, s2)), in least-squares units
    (times the noise's long-run variance); with trace=True also the
    predictions, innovations and their variances."""
    a1, a2, s2 = tex
    b1, b2, sn2 = noise
    r = np.atleast_2d(r)
    g = np.broadcast_to(np.atleast_2d(g), r.shape)
    b, n = r.shape
    F = np.array([[a1, a2, 0, 0], [1, 0, 0, 0], [0, 0, b1, b2], [0, 0, 1, 0]], dtype=float)
    Q = np.diag([s2, 0.0, sn2, 0.0])
    t0, t1 = ar2_stationary(*tex) if s2 > 0 else (0.0, 0.0)
    n0, n1 = ar2_stationary(*noise)
    P0 = np.array([[t0, t1, 0, 0], [t1, t0, 0, 0], [0, 0, n0, n1], [0, 0, n1, n0]])
    P = np.broadcast_to(P0, (b, 4, 4)).copy()
    s = np.zeros((b, 4))
    # the noise alone (observed exactly): its innovation variances
    Fn, Pn = F[2:, 2:], P0[2:, 2:].copy()
    base = np.zeros(n)
    for j in range(n):
        if j > 0:
            Pn = Fn @ Pn @ Fn.T + np.diag([sn2, 0.0])
        base[j] = Pn[0, 0]
        Pn = Pn - np.outer(Pn[:, 0], Pn[0, :]) / Pn[0, 0]
    cost = np.zeros(b)
    pred, innov, svar = (np.zeros((b, n)) for _ in range(3))
    for j in range(n):
        if j > 0:
            s = s @ F.T
            P = F @ P @ F.T + Q
        h = np.stack([g[:, j], np.zeros(b), np.ones(b), np.zeros(b)], axis=1)
        ph = np.einsum("bij,bj->bi", P, h)
        S = np.einsum("bi,bi->b", h, ph)
        yhat = np.einsum("bi,bi->b", h, s)
        v = r[:, j] - yhat
        k = ph / S[:, None]
        s = s + k * v[:, None]
        P = P - np.einsum("bi,bj->bij", k, ph)
        cost += 0.5 * v ** 2 / S + 0.5 * np.log(S / base[j])
        pred[:, j], innov[:, j], svar[:, j] = yhat, v, S
    out = ar2_long_run(noise) * cost
    return (out, pred, innov, svar) if trace else out


def dense_cost(r, g, tex, noise):
    """The same cost from the dense covariance (checks the filter)."""
    n = len(r)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cn = ar2_acov(noise, n)[lag]
    cov = np.outer(g, g) * ar2_acov(tex, n)[lag] + cn
    _, ld = np.linalg.slogdet(cov)
    _, ld0 = np.linalg.slogdet(cn)
    return ar2_long_run(noise) * (0.5 * r @ np.linalg.solve(cov, r) + 0.5 * (ld - ld0))


def spectral_cost(x, y, p, model, rc):
    return kalman(y - step(x, p, rc), gate(x, p, model["kappa"]), model["tex"], model["noise"])[0]


def fit_spectral(x, y, p0, model, rc):
    scale = np.array([0.1, 0.1, 0.02, 50, 50])
    f = lambda z: spectral_cost(x, y, p0 + scale * z, model, rc)
    z = optimize.minimize(f, np.zeros(5), method="Powell", options=dict(xtol=1e-3, ftol=1e-6)).x
    return p0 + scale * z


# ------------------------------------------------------------------ the estimation

def segments(x, r, p):
    """Soft tissue, cortex and trabecular masks of a profile (from its fit)."""
    m, t, s = p[0], p[1], abs(p[2])
    pe, en = m - t / 2, m + t / 2
    return [x < pe - 3 * s, (x > pe + 2 * s) & (x < en - 2 * s), x > en + 3 * s]


def residual_segments(x, ys, fits, rc):
    soft, cort, trab = [], [], []
    for y, p in zip(ys, fits):
        r = y - step(x, p, rc)
        for lst, mask in zip((soft, cort, trab), segments(x, r, p)):
            if mask.sum() >= 3:
                lst.append(r[mask])
    return soft, cort, trab


def acov(segs, n):
    """Pooled autocovariances at lags 0..n-1 of mean-removed segments, the
    products per lag, and the per-lag sum of count/length over the counts
    (the mean removal's bias factor)."""
    sums, counts, inv = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in segs:
        d = s - s.mean()
        for k in range(min(n, len(d))):
            sums[k] += d[k:] @ d[:len(d) - k]
            counts[k] += len(d) - k
            inv[k] += (len(d) - k) / len(d)
    c = np.maximum(counts, 1)
    return sums / c, counts, inv / c


def window(counts):
    """The lags with at least half lag 0's products (the library's window)."""
    k = int(np.sum(np.cumprod(counts >= 0.5 * counts[0])))
    return k if k >= MIN_LAGS else None


def fit_ar2(g, counts):
    """Least-squares Yule-Walker over the window, weighted by the products
    per lag, with the measured variance; None unless stationary."""
    if g[0] <= 0:
        return None
    k = np.arange(1, len(g))
    u, v, w = g[k - 1], g[np.abs(k - 2)], counts[k]
    A = np.array([[w @ (u * u), w @ (u * v)], [w @ (u * v), w @ (v * v)]])
    a1, a2 = np.linalg.solve(A, [w @ (u * g[k]), w @ (v * g[k])])
    ar = with_variance(a1, a2, g[0])
    stationary = a2 > -1 and a2 + a1 < 1 and a2 - a1 < 1
    return ar if stationary and ar[2] > 0 else None


def variogram(segs):
    """Pooled half mean squared differences at lags 1..CORTEX_LAGS, and counts."""
    sums, counts = np.zeros(CORTEX_LAGS), np.zeros(CORTEX_LAGS)
    for s in segs:
        for k in range(1, min(CORTEX_LAGS, len(s) - 1) + 1):
            dd = s[k:] - s[:-k]
            sums[k - 1] += dd @ dd
            counts[k - 1] += len(dd)
    return 0.5 * sums / np.maximum(counts, 1), counts


def kappa_of(cort, noise, tex):
    """The cortex's texture amplitude from its variogram (least squares)."""
    if not cort or tex[2] <= 0:
        return 0.0
    vc, c = variogram(cort)
    gt, gn = ar2_acov(tex, CORTEX_LAGS + 1), ar2_acov(noise, CORTEX_LAGS + 1)
    vt, vn = gt[0] - gt[1:], gn[0] - gn[1:]
    ok = c >= 20
    den = (c * vt * vt)[ok].sum()
    return float(min(1.0, np.sqrt(max((c * (vc - vn) * vt)[ok].sum() / den, 0.0)))) if den > 0 else 0.0


def estimate(segs, max_var):
    """As the library does (per site here): the noise an AR(2) fitted to the
    soft tissue's autocovariances over the window, the texture an AR(2)
    fitted to the trabecular ones less the noise's, each with the mean
    removal's bias corrected over a few rounds; then the rules. Also an
    AR(1) through lags 0-1 of the soft tissue, for comparison."""
    soft, cort, trab = segs
    noise = None
    for _ in range(ROUNDS):
        g, c, inv = acov(soft, MAX_LAG + 1)
        k = window(c)
        g = (g + (ar2_long_run(noise) if noise else 0.0) * inv)[:k]
        noise = fit_ar2(g, c[:k]) or with_variance(float(np.clip(g[1] / g[0], 0, 0.95)), 0.0, g[0])
    g, c, _ = acov(soft, 2)
    ar1 = (g[0], g[1] / g[0])
    tex, why = OFF, ""
    for _ in range(ROUNDS):
        g, c, inv = acov(trab, MAX_LAG + 1)
        k = window(c)
        g = (g + (ar2_long_run(noise) + ar2_long_run(tex)) * inv)[:k] - ar2_acov(noise, k)
        t = fit_ar2(g, c[:k])
        if t is None:
            tex, why = OFF, "no stationary AR(2) above the noise"
            break
        tex = t
    raw = tex
    if tex[2] > 0:
        g0 = ar2_stationary(*tex)[0]
        _, c, inv = acov(trab, 1)
        share = ar2_long_run(tex) * inv[0] / g0
        if g0 > max_var:
            tex, why = OFF, f"variance above the Bhatia-Davis bound ({np.sqrt(g0):.0f} > {np.sqrt(max_var):.0f} SD)"
        elif share > MAX_MEAN_SHARE:
            tex, why = OFF, f"{share:.0%} of its variance lost to the segment mean"
    return dict(noise=noise, tex=tex, raw=raw, why=why, ar1=ar1, kappa=kappa_of(cort, noise, tex), window=k)


def period_mm(tex, step):
    z = poles(tex)
    w = np.abs(np.angle(z)).max()
    return 2 * np.pi / w * step if w > 1e-9 else np.inf


# ------------------------------------------------------------------ run

def site_fits(s, rc, rng):
    ok = np.flatnonzero(np.isfinite(s["peri"]) & np.isfinite(s["endo"]))
    idx = np.sort(rng.choice(ok, min(PER_SITE, len(ok)), replace=False))
    x, ys = s["d"], s["y"][idx].astype(float)
    peri, endo = s["peri"][idx], s["endo"][idx]
    fits = []
    for y, p_, e_ in zip(ys, peri, endo):
        p0 = np.array([(p_ + e_) / 2, e_ - p_, 0.08, np.median(y[x < p_ - 0.3]), np.median(y[x > e_ + 0.3])])
        fits.append(fit_step(x, y, p0, rc))
    return dict(x=x, ys=ys, peri=peri, endo=endo, idx=idx, step=np.array(fits))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    rc = rho_c()
    raw, (a, b), cort, trab, roi, sp = stp.read(*sys.argv[1:])
    sites, scans = {}, {}
    for name, (box, axis) in stp.boxes(cort, trab, roi, sp).items():
        img = raw[box].astype(np.float32) * np.float32(a) + np.float32(b)
        lab = np.where(cort[box], 1, np.where(trab[box], 2, 0)).astype(np.uint8)
        d, y, lp, start, normal = stp.profiles(img, lab, sp, axis)
        peri, endo = stp.edges(d, lp)
        origin = np.array([s.start for s in box]) * np.array(sp)
        sites[name] = dict(d=d, y=y, peri=peri, endo=endo, start=start, normal=normal, origin=origin)
        scans[name] = dict(img=img, lab=lab, sp=sp)
        print(f"{name}: {len(y)} profiles, provided cortex {np.nanmedian(endo - peri):.2f} mm (median)", flush=True)
    del raw, cort, trab, roi
    step_mm = sp[1]
    rng = np.random.default_rng(SEED)
    for name, s in sites.items():
        f = site_fits(s, rc, rng)
        segs = residual_segments(f["x"], f["ys"], f["step"], rc)
        max_var = 0.25 * np.median(rc - f["step"][:, 3]) ** 2
        model = estimate(segs, max_var)
        nz, tz = model["noise"], model["raw"]
        print(f"{name}: noise sd {np.sqrt(ar2_stationary(*nz)[0]):.0f}, lag-one correlation "
              f"{ar2_acf(nz[0], nz[1], 2)[1]:.3f}, length {correlation_length(nz, step_mm):.3f} mm "
              f"(AR(1) through lag 1: {model['ar1'][1]:.3f}); window {model['window']} lags", flush=True)
        if tz[2] > 0:
            print(f"{name}: texture poles {np.round(poles(tz), 3)}, period {period_mm(tz, step_mm):.2f} mm, "
                  f"length {correlation_length(tz, step_mm):.3f} mm, sd {np.sqrt(ar2_stationary(*tz)[0]):.0f}, "
                  f"kappa {model['kappa']:.2f}; {'on' if model['tex'][2] > 0 else 'off: ' + model['why']}", flush=True)
        else:
            print(f"{name}: texture off: {model['why']}", flush=True)
        f["spec"] = np.array([fit_spectral(f["x"], y, p, model, rc) for y, p in zip(f["ys"], f["step"])])
        t_ref = f["endo"] - f["peri"]
        for label, fits in (("step", f["step"]), ("spectral", f["spec"])):
            dt = fits[:, 1] - t_ref
            print(f"  {label}: thickness median {np.median(fits[:, 1]):.2f} mm (provided {np.median(t_ref):.2f}); "
                  f"difference from provided: median {np.median(dt):+.2f}, MAD {np.median(np.abs(dt)):.2f} mm", flush=True)
        far = (f["spec"][:, 1] > 2.5) & (f["step"][:, 1] < 2.5)
        print(f"  spectral fits over 2.5 mm where the step fit is not: {far.sum()} of {len(far)}", flush=True)
        r0 = f["ys"][0] - step(f["x"], f["step"][0], rc)
        g0 = gate(f["x"], f["step"][0], model["kappa"])
        print(f"  filter {kalman(r0, g0, model['tex'], model['noise'])[0]:.6f}, "
              f"dense {dense_cost(r0, g0, model['tex'], model['noise']):.6f}", flush=True)
        s.update(fit=f, segs=segs, model=model)
    draw(dict(sites=sites, scans=scans, rc=rc, step=step_mm))


# ------------------------------------------------------------------ figures

C_STEP, C_SPEC, C_REF = "#d6604d", "#2166ac", "0.2"
SITE = "plateau (medial)"


def case(s, rc):
    """Among the site's profiles with a provided cortex under 1.5 mm and both
    fits under 2.5 mm, the one whose step fit exceeds the provided cortex
    most."""
    f = s["fit"]
    t_ref = f["endo"] - f["peri"]
    ok = (t_ref < 1.5) & (f["step"][:, 1] < 2.5) & (f["spec"][:, 1] < 2.5)
    return int(np.flatnonzero(ok)[np.argmax((f["step"][:, 1] - t_ref)[ok])])


def fig_problem(d, plt):
    s, sc, rc = d["sites"][SITE], d["scans"][SITE], d["rc"]
    f = s["fit"]
    i = case(s, rc)
    k = f["idx"][i]
    x, y = f["x"], f["ys"][i]
    fig = plt.figure(figsize=(16, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    sp = sc["sp"]
    v, n = s["start"][k], s["normal"][k]
    vox = np.round(v / np.array(sp)).astype(int)
    img = sc["img"][:, :, vox[2]]
    lab = sc["lab"][:, :, vox[2]]
    a_, b_ = -2.0 * n, 6.0 * n  # the profile's ends, relative to its surface node
    half = int(4.0 / sp[1])
    lo, hi = min(a_[0], b_[0]) - 0.5, max(a_[0], b_[0]) + 0.5
    z0, z1 = max(vox[0] + int(lo / sp[0]), 0), min(vox[0] + int(hi / sp[0]), img.shape[0])
    y0, y1 = max(vox[1] - half, 0), min(vox[1] + half, img.shape[1])
    ext = ((y0 - vox[1]) * sp[1], (y1 - vox[1]) * sp[1], (z0 - vox[0]) * sp[0], (z1 - vox[0]) * sp[0])
    ax.imshow(img[z0:z1, y0:y1], cmap="gray", origin="lower", extent=ext, vmin=-200, vmax=1200, aspect="equal")
    ax.contour(np.arange(y0, y1) * sp[1] - vox[1] * sp[1], np.arange(z0, z1) * sp[0] - vox[0] * sp[0],
               lab[z0:z1, y0:y1] == 1, [0.5], colors="#7fd3ff", linewidths=1.0)
    ax.plot([a_[1], b_[1]], [a_[0], b_[0]], color="#ff7f0e", lw=2.2, label="the profile (2 mm out, 6 mm in)")
    ax.plot([], [], color="#7fd3ff", lw=1.2, label="provided cortex")
    ax.set_xlabel("anterior–posterior (mm)")
    ax.set_ylabel("superior (mm)")
    ax.set_title("(a) TR_1, medial plateau: a sagittal section")
    ax.legend(loc="lower left", fontsize=10, framealpha=0.85)
    a = fig.add_subplot(gs[0, 1])
    a.plot(x, y, color="0.45", lw=1.2, label="profile (one sample per 61 µm voxel)")
    a.plot(x, step(x, f["step"][i], rc), color=C_STEP, lw=2.2, label="step model, least squares")
    a.plot(x, step(x, f["spec"][i], rc), color=C_SPEC, lw=2.2, label="spectral model (its mean)")
    a.axvspan(f["peri"][i], f["endo"][i], color="#7fd3ff", alpha=0.25, label="provided cortex")
    for v_ in edges(f["step"][i]):
        a.axvline(v_, color=C_STEP, ls="--", lw=1.5)
    for v_ in edges(f["spec"][i]):
        a.axvline(v_, color=C_SPEC, ls="--", lw=1.5)
    a.set_ylabel("mg HA/cm³")
    a.set_title(f"(b) the profile: provided cortex {f['endo'][i] - f['peri'][i]:.2f} mm, step {f['step'][i][1]:.2f} mm, "
                f"spectral {f['spec'][i][1]:.2f} mm", loc="left")
    a.legend(loc="upper right", fontsize=10)
    b = fig.add_subplot(gs[1, 1], sharex=a)
    res = y - step(x, f["step"][i], rc)
    b.plot(x, res, color=C_STEP, lw=1.3)
    b.axhline(0, color="0.5", lw=0.8)
    b.axvspan(f["peri"][i], f["endo"][i], color="#7fd3ff", alpha=0.25)
    b.set_xlabel("depth along the inward normal (mm)")
    b.set_ylabel("residual (mg HA/cm³)")
    b.set_title("(c) residuals of the step fit: correlated, not white noise", loc="left")
    save(fig, "spectral_problem.png")


def measured(segs, n, long_run=0.0):
    """Pooled autocovariances, the mean removal's bias corrected for a
    process of long-run variance long_run (as the library does)."""
    g, _, inv = acov(segs, n)
    return g + long_run * inv


def periodogram(segs, win):
    acc, m = np.zeros(win // 2 + 1), 0
    taper = np.hanning(win)
    for s in segs:
        if len(s) >= win:
            w = s[:win] - s[:win].mean()
            acc += np.abs(np.fft.rfft(w * taper)) ** 2 / (taper ** 2).sum()
            m += 1
    return acc / max(m, 1)


def fig_processes(d, plt):
    rng = np.random.default_rng(1)
    h = d["step"]
    n = int(6.0 / h)
    xs = h * np.arange(n)
    a1, a2 = 2 * 0.75 * np.cos(2 * np.pi * h / 0.8), -0.75 ** 2
    g0 = ar2_stationary(a1, a2, 1.0)[0]
    lags = np.arange(int(2.0 / h))
    f = np.linspace(0, 0.5, 400)
    procs = [
        ("white noise", rng.standard_normal(n), np.ones_like(f), (lags == 0) * 1.0),
        ("AR(1): correlated noise, $\\varphi = 0.6$", simulate_ar1(1.0, 0.6, n, rng), ar1_spectrum(1.0, 0.6, f),
         0.6 ** lags),
        ("AR(2): a resonance, period 0.8 mm, $r = 0.75$", simulate_ar2(a1, a2, 1 / g0, n, rng),
         ar2_spectrum(a1, a2, 1 / g0, f), ar2_acf(a1, a2, len(lags))),
    ]
    s = d["sites"][SITE]
    soft, _, trab = s["segs"]
    fig, axes = plt.subplots(3, 4, figsize=(19, 10), layout="constrained")
    for c, (title, path, spec, acf) in enumerate(procs):
        axes[0, c].plot(xs, path, color="#4d4d4d", lw=1)
        axes[0, c].set_title(title)
        axes[0, c].set_xlabel("position (mm)")
        axes[1, c].stem(lags * h, acf, basefmt=" ", linefmt="C0-", markerfmt="C0.")
        axes[2, c].semilogy(f / h, spec, color="C0", lw=2)
    # the scan: a soft-tissue and a trabecular residual segment, and the pooled statistics
    i = case(s, d["rc"])
    f_ = s["fit"]
    r = f_["ys"][i] - step(f_["x"], f_["step"][i], d["rc"])
    ms, _, mt = segments(f_["x"], r, f_["step"][i])
    ax = axes[0, 3]
    ax.plot(f_["x"][ms], r[ms], color="#8c510a", lw=1.2, label="soft tissue")
    ax.plot(f_["x"][mt], r[mt], color="#762a83", lw=1.2, label="trabecular")
    ax.set_title("TR_1 plateau: step-fit residuals")
    ax.set_xlabel("depth (mm)")
    ax.legend(fontsize=9)
    gs_, gt_ = measured(soft, len(lags)), measured(trab, len(lags))
    axes[1, 3].plot(lags * h, gs_ / gs_[0], "o-", color="#8c510a", ms=3, label="soft tissue")
    axes[1, 3].plot(lags * h, gt_ / gt_[0], "o-", color="#762a83", ms=3, label="trabecular")
    axes[1, 3].legend(fontsize=9)
    win = int(1.5 / h)
    ff = np.fft.rfftfreq(win)
    axes[2, 3].semilogy(ff[1:] / h, periodogram(soft, win)[1:], "o-", color="#8c510a", ms=3, label="soft tissue")
    axes[2, 3].semilogy(ff[1:] / h, periodogram(trab, win)[1:], "o-", color="#762a83", ms=3, label="trabecular")
    axes[2, 3].legend(fontsize=9)
    axes[2, 3].set_title(f"pooled over {len(trab)} profiles, 1.5 mm windows", fontsize=11)
    for c in range(4):
        axes[1, c].axhline(0, color="0.5", lw=0.8)
        axes[1, c].set_xlabel("lag (mm)")
        axes[1, c].set_ylim(-1, 1.05)
        axes[2, c].set_xlabel("frequency (cycles/mm)")
    for c in range(3):
        axes[2, c].set_ylim(1e-2, 1e2)
    axes[0, 0].set_ylabel("a sample path")
    axes[1, 0].set_ylabel("autocorrelation $\\gamma_k / \\gamma_0$")
    axes[2, 0].set_ylabel("power spectrum")
    save(fig, "spectral_processes.png")


def fig_poles(d, plt):
    h = d["step"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.5]))
    th = np.linspace(0, 2 * np.pi, 300)
    a.plot(np.cos(th), np.sin(th), color="0.5", lw=1)
    a.axhline(0, color="0.85", lw=0.8)
    a.axvline(0, color="0.85", lw=0.8)
    f = np.linspace(0, 0.5, 600)
    w0 = 2 * np.pi * h / 0.8
    for r, w, c in ((0.5, w0, "#9ecae1"), (0.75, w0, "#4292c6"), (0.95, w0, "#08519c")):
        tex = polar(r, w, 1.0)
        a.plot([r * np.cos(w)] * 2, [r * np.sin(w), -r * np.sin(w)], "x", color=c, ms=9, mew=2)
        b.semilogy(f / h, ar2_spectrum(*tex, f), color=c, lw=1.6, label=f"generic: $r = {r}$, period 0.8 mm")
    r1, r2 = 0.97, 0.5
    a.plot([r1, r2], [0, 0], "o", color="0.4", ms=8, mfc="none", mew=2)
    b.semilogy(f / h, ar2_spectrum(r1 + r2, -r1 * r2, 1 / ar2_stationary(r1 + r2, -r1 * r2, 1.0)[0], f),
               color="0.4", lw=1.6, ls=":", label="generic: real poles, a drift")
    marks = {"plateau (medial)": "#e8434f", "anterior wall": "#2a7de1"}
    for name, s in d["sites"].items():
        c = marks[name]
        tex = s["model"]["raw"]
        if tex[2] <= 0:
            continue
        zt = poles(tex)
        a.plot(zt.real, zt.imag, "D", color=c, ms=8, mew=2)
        g0 = ar2_stationary(*tex)[0]
        per = period_mm(tex, h)
        kind = f"period {per:.2f} mm" if np.isfinite(per) else "real poles"
        b.semilogy(f / h, ar2_spectrum(*tex, f) / g0, color=c, lw=2.4,
                   label=f"TR_1 {name.split()[0]}: {kind}, $r$ = {np.abs(zt).max():.2f}, "
                         f"length {correlation_length(tex, h):.2f} mm")
    a.plot([], [], "D", color="0.3", mew=2, label="TR_1, the library's estimate")
    a.legend(fontsize=9, loc="lower left")
    a.set_aspect("equal")
    lim = 1.3
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_title("(a) poles; the circle is $|z| = 1$")
    a.set_xlabel("real part")
    a.set_ylabel("imaginary part")
    b.set_xlabel("frequency (cycles/mm)")
    b.set_ylabel("power spectrum (unit variance)")
    b.set_ylim(1e-3, 1e2)
    b.legend(fontsize=9, loc="upper right")
    b.set_title("(b) spectra: $r$ sets the peak's sharpness, the angle its frequency")
    save(fig, "spectral_poles.png")


def fig_model(d, plt):
    s, rc = d["sites"][SITE], d["rc"]
    f, m = s["fit"], s["model"]
    i = case(s, rc)
    x, p = f["x"], f["spec"][i]
    rng = np.random.default_rng(7)
    mean = step(x, p, rc)
    g = gate(x, p, m["kappa"])
    eps = simulate_ar2(*m["tex"], len(x), rng) if m["tex"][2] > 0 else np.zeros(len(x))
    nu = simulate_ar2(*m["noise"], len(x), rng)
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True, layout="constrained")
    rows = [(mean, "mean $\\hat f(x)$: the step model", "#4d4d4d"),
            (g, f"texture gate $g(x)$: 0, then $\\kappa = {m['kappa']:.2f}$ in the cortex, then 1", "#1b7837"),
            (g * eps, "gated texture $g(x)\\varepsilon(x)$: AR(2), a random draw", "#762a83"),
            (nu, "noise $\\nu(x)$: AR(2), a random draw", "#8c510a")]
    pe, en = edges(p)
    for ax, (v, title, c) in zip(axes, rows):
        ax.plot(x, v, color=c, lw=1.6)
        ax.set_title(title, loc="left")
    axes[4].plot(x, mean + g * eps + nu, color=C_SPEC, lw=1.3, label="a draw from the fitted model")
    axes[4].plot(x, f["ys"][i], color="0.45", lw=1.1, label="the measured profile")
    axes[4].set_title("their sum $y = \\hat f + g\\varepsilon + \\nu$, next to the data", loc="left")
    axes[4].legend(loc="upper right", fontsize=10)
    for ax in axes:
        for e in (pe, en):
            ax.axvline(e, color="0.6", ls=":", lw=1.2)
    axes[4].set_xlabel("depth along the inward normal (mm)")
    save(fig, "spectral_model.png")


def fig_kalman(d, plt):
    s, rc = d["sites"][SITE], d["rc"]
    f, m = s["fit"], s["model"]
    i = case(s, rc)
    x, p = f["x"], f["spec"][i]
    r = f["ys"][i] - step(x, p, rc)
    _, pred, innov, svar = kalman(r, gate(x, p, m["kappa"]), m["tex"], m["noise"], trace=True)
    pred, innov, svar = pred[0], innov[0], svar[0]
    fig = plt.figure(figsize=(16, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    a = fig.add_subplot(gs[0, :])
    a.plot(x, r, color="0.45", lw=1.2, label="residual $y_j - \\hat f_j$")
    a.plot(x, pred, color=C_SPEC, lw=1.8, label="one-step prediction from $y_1 \\ldots y_{j-1}$")
    a.fill_between(x, pred - 2 * np.sqrt(svar), pred + 2 * np.sqrt(svar), color=C_SPEC, alpha=0.15,
                   label="$\\pm 2\\sqrt{S_j}$, the innovation's spread")
    for e in edges(p):
        a.axvline(e, color="0.6", ls=":", lw=1.2)
    a.set_xlabel("depth along the inward normal (mm)")
    a.set_title("(a) the filter predicts each sample from the ones before it", loc="left")
    a.legend(loc="upper left", fontsize=10, ncol=3)
    b = fig.add_subplot(gs[1, :2])
    b.plot(x, innov / np.sqrt(svar), color=C_SPEC, lw=1.2)
    b.axhline(0, color="0.5", lw=0.8)
    b.set_xlim(a.get_xlim())
    b.set_xlabel("depth along the inward normal (mm)")
    b.set_title("(b) standardised innovations $v_j / \\sqrt{S_j}$: what the model could not predict", loc="left")
    c = fig.add_subplot(gs[1, 2])
    lags = np.arange(25)
    raw, std = np.zeros(len(lags)), np.zeros(len(lags))
    nr = 0
    for y, q in zip(f["ys"], f["spec"]):
        rr = y - step(x, q, rc)
        _, _, v, sv = kalman(rr, gate(x, q, m["kappa"]), m["tex"], m["noise"], trace=True)
        sel = x > q[0] + q[1] / 2 + 3 * q[2]
        if sel.sum() <= 30:
            continue
        u, w = rr[sel] - rr[sel].mean(), (v[0] / np.sqrt(sv[0]))[sel]
        w = w - w.mean()
        raw += [u[k:] @ u[:len(u) - k] for k in lags]
        std += [w[k:] @ w[:len(w) - k] for k in lags]
        nr += 1
    h = d["step"]
    c.plot(lags * h, raw / raw[0], "o-", color="0.45", ms=4, label="residuals")
    c.plot(lags * h, std / std[0], "o-", color=C_SPEC, ms=4, label="standardised innovations")
    c.axhline(0, color="0.5", lw=0.8)
    c.set_xlabel("lag (mm)")
    c.set_ylabel("autocorrelation")
    c.set_title(f"(c) trabecular zones, {nr} profiles", loc="left")
    c.legend(fontsize=10)
    save(fig, "spectral_kalman.png")
    return float(raw[1] / raw[0]), float(std[1] / std[0])


def fig_estimation(d, plt):
    h = d["step"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), layout="constrained")
    lags = np.arange(MAX_LAG + 1)
    for row, (name, s) in enumerate(d["sites"].items()):
        soft, cort, trab = s["segs"]
        m = s["model"]
        noise, tex = m["noise"], m["raw"]
        var, phi = m["ar1"]
        ax = axes[row, 0]
        gs_ = measured(soft, len(lags), ar2_long_run(noise))
        gt_ = measured(trab, len(lags), ar2_long_run(noise) + ar2_long_run(tex))
        gn = ar2_acov(noise, len(lags))
        ax.plot(lags * h, gs_, "o", color="#8c510a", ms=4, label="soft tissue (measured)")
        ax.plot(lags * h, var * phi ** lags, color="#8c510a", lw=1.5, ls="--", label="AR(1) through lag 1")
        ax.plot(lags * h, gn, color="#8c510a", lw=2, label="AR(2) noise (library)")
        ax.plot(lags * h, gt_, "o", color="#762a83", ms=4, label="trabecular (measured)")
        ax.plot(lags * h, ar2_acov(tex, len(lags)) + gn, color="#762a83", lw=2, label="AR(2) texture + noise (library)")
        ax.axvline((m["window"] - 0.5) * h, color="0.6", ls=":", lw=1)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("lag (mm)")
        ax.set_ylabel("autocovariance ((mg HA/cm³)²)")
        ax.set_title(f"(a) TR_1 {name}: autocovariances, {len(trab)} profiles" if row == 0
                     else f"(c) TR_1 {name}", loc="left")
        ax.legend(fontsize=8.5, loc="upper right")
        bx = axes[row, 1]
        win = int(1.5 / h)
        ff = np.fft.rfftfreq(win)
        fq = np.linspace(0, 0.5, 400)
        bx.semilogy(ff[1:] / h, periodogram(soft, win)[1:], "o", color="#8c510a", ms=4, label="soft tissue (measured)")
        bx.semilogy(fq / h, ar1_spectrum(var, phi, fq), color="#8c510a", lw=1.5, ls="--", label="AR(1) through lag 1")
        bx.semilogy(fq / h, ar2_spectrum(*noise, fq), color="#8c510a", lw=2, label="AR(2) noise")
        bx.semilogy(ff[1:] / h, periodogram(trab, win)[1:], "o", color="#762a83", ms=4, label="trabecular (measured)")
        tex_spec = ar2_spectrum(*tex, fq) if tex[2] > 0 else 0.0
        bx.semilogy(fq / h, tex_spec + ar2_spectrum(*noise, fq), color="#762a83", lw=2,
                    label="AR(2) texture + noise")
        bx.set_xlabel("frequency (cycles/mm)")
        bx.set_ylabel("power spectrum")
        bx.set_title(("(b) " if row == 0 else "(d) ") + "spectra, 1.5 mm windows", loc="left")
        bx.legend(fontsize=8.5, loc="upper right")
    save(fig, "spectral_estimation.png")


def fig_edge(d, plt):
    s, rc = d["sites"][SITE], d["rc"]
    f, m = s["fit"], s["model"]
    i = case(s, rc)
    x, y = f["x"], f["ys"][i]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), layout="constrained")
    a = axes[0]
    t_ref = f["endo"][i] - f["peri"][i]
    ts = np.linspace(0.1, max(f["step"][i][1], f["spec"][i][1], t_ref) + 0.8, 120)
    for fit, c, label, cost in ((f["step"][i], C_STEP, "step model (least squares)",
                                 lambda P: 0.5 * np.array([((y - step(x, q, rc)) ** 2).sum() for q in P])),
                                (f["spec"][i], C_SPEC, "spectral model",
                                 lambda P: np.array([spectral_cost(x, y, q, m, rc) for q in P]))):
        pe = fit[0] - fit[1] / 2
        v = cost(np.array([[pe + t / 2, t, *fit[2:]] for t in ts]))
        v = v - v.min()
        a.plot(ts, v / v.max(), color=c, lw=2.2, label=label)
        a.plot(ts[np.argmin(v)], 0, "v", color=c, ms=11)
    a.axvline(t_ref, color=C_REF, ls=":", lw=1.8, label="provided cortex")
    a.set_xlabel("cortical thickness $t$ (mm), periosteal edge held")
    a.set_ylabel("cost above its minimum (scaled)")
    a.set_ylim(0, None)
    a.set_title("(a) figure 1's profile: cost against thickness", loc="left")
    a.legend(fontsize=10)
    for ax, (name, s_) in zip(axes[1:], d["sites"].items()):
        f_ = s_["fit"]
        t = f_["endo"] - f_["peri"]
        hi = np.nanpercentile(np.concatenate([t, f_["step"][:, 1], f_["spec"][:, 1]]), 99)
        bins = np.linspace(0, hi, 40)
        ax.hist(t, bins, histtype="step", color=C_REF, lw=2, label=f"provided: median {np.median(t):.2f} mm")
        ax.hist(f_["step"][:, 1], bins, color=C_STEP, alpha=0.5, label=f"step: median {np.median(f_['step'][:, 1]):.2f} mm")
        ax.hist(f_["spec"][:, 1], bins, color=C_SPEC, alpha=0.5,
                label=f"spectral: median {np.median(f_['spec'][:, 1]):.2f} mm")
        ax.set_xlabel("cortical thickness (mm)")
        ax.set_ylabel("profiles")
        ax.set_title(f"({'b' if ax is axes[1] else 'c'}) TR_1 {name}: {len(t)} profiles, each fitted alone",
                     loc="left")
        ax.legend(fontsize=10)
    save(fig, "spectral_edge.png")


def fig_noise(d, plt):
    h = d["step"]
    lags = np.arange(14)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", sharey=True)
    for ax, (name, s) in zip(axes, d["sites"].items()):
        noise = s["model"]["noise"]
        var = ar2_stationary(*noise)[0]
        _, phi = s["model"]["ar1"]
        g = measured(s["segs"][0], len(lags), ar2_long_run(noise)) / var
        ax.plot(lags * h, g, "o", color="#8c510a", ms=7, label="soft tissue (measured)")
        ax.plot(lags * h, phi ** lags, color="#8c510a", lw=1.5, ls="--",
                label=f"AR(1) through lag 1, $\\varphi$ = {phi:.2f}")
        ax.plot(lags * h, ar2_acf(noise[0], noise[1], len(lags)), color="#8c510a", lw=2,
                label=f"AR(2) over {s['model']['window']} lags (library)")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("lag (mm)")
        ax.set_title(f"TR_1 {name}", loc="left")
        ax.legend(fontsize=10)
    axes[0].set_ylabel("autocorrelation")
    save(fig, "spectral_noise.png")


def draw(d):
    plt = style()
    s = d["sites"][SITE]
    i = case(s, d["rc"])
    f = s["fit"]
    print(f"figure 1's profile: provided {f['endo'][i] - f['peri'][i]:.2f} mm, step {f['step'][i][1]:.2f} mm, "
          f"spectral {f['spec'][i][1]:.2f} mm")
    fig_problem(d, plt)
    fig_processes(d, plt)
    fig_poles(d, plt)
    fig_model(d, plt)
    lag1 = fig_kalman(d, plt)
    print(f"trabecular lag-one autocorrelation: residuals {lag1[0]:.2f}, standardised innovations {lag1[1]:.2f}")
    fig_estimation(d, plt)
    fig_edge(d, plt)
    fig_noise(d, plt)


if __name__ == "__main__":
    main()
