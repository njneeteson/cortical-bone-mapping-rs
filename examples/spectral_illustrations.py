"""Figures for the spectral profile model's explanation (docs/spectral.md).

A synthetic 2D section, a cortex of varying thickness over a trabecular
network, blurred by a point spread function and with noise correlated by a
reconstruction kernel, is sampled along its normals (the image columns).
The profiles come from geometry, not from the spectral model, so fitting the
model to them is a fair test of its assumptions. The step model and the
spectral model are then fitted to the same profiles.

The model is re-implemented here in a few lines of NumPy for illustration:
the dense Gaussian likelihood, the Kalman filter that evaluates it, and the
estimation of the noise and texture. The library's implementation (Rust) is
tested to equal the dense likelihood; this script does not use it.

    python examples/spectral_illustrations.py      # examples/images/spectral_*.png
"""

import numpy as np
from scipy import ndimage, optimize
from scipy.special import erf, ndtr

from _common import save, style

# ------------------------------------------------------------------ the section

PIXEL = 0.0607 / 4     # mm, the fine grid of the section
STEP = 0.0607          # mm, the profiles' sampling step: one HR-pQCT voxel (the library's default)
DEPTH = (-1.5, 5.0)    # mm along the normal, periosteal surface near 0
WIDTH = 60.0           # mm along the surface
RHO_C, RHO_T = 1000.0, 900.0   # cortex, trabecular tissue (marrow and soft tissue 0)
PSF = 0.08             # mm, the scanner's blur
KERNEL = 0.04          # mm, a Gaussian reconstruction kernel (the limitation's figure)
CORR_LENGTH = 0.085    # mm, the noise's correlation length (lag-one correlation 0.7)
NOISE_SD = 80.0
TB_PERIOD = 0.8        # mm, the trabecular network's dominant spacing
TB_SPREAD = 0.6        # the spacing frequencies' relative spread (Tb.Sp varies by 30-40%)
BV_TV = 0.2            # proximal tibia: about 0.15-0.25, Tb.Th about 0.2 mm
PROFILE_SPACING = 0.6  # mm between the profiles used (about independent)
SEED = 3


def section(rng, kernel="exponential"):
    """The clean section, its noisy image, and the true edges per column."""
    rows = int(round((DEPTH[1] - DEPTH[0]) / PIXEL))
    cols = int(round(WIDTH / PIXEL))
    depth = DEPTH[0] + PIXEL * np.arange(rows)
    u = PIXEL * np.arange(cols)
    peri = 0.08 * np.sin(2 * np.pi * u / 23.0) + 0.05 * np.sin(2 * np.pi * u / 7.3)
    thick = 0.85 + 0.35 * np.sin(2 * np.pi * u / 31.0 + 1.0) + 0.1 * np.sin(2 * np.pi * u / 4.1)
    endo = peri + thick
    # trabeculae: band-pass noise around the network's spacing, thresholded
    white = rng.standard_normal((rows, cols))
    fy = np.fft.fftfreq(rows, PIXEL)[:, None]
    fx = np.fft.fftfreq(cols, PIXEL)[None, :]
    f = np.hypot(fx, fy)
    band = np.exp(-0.5 * ((f - 1.0 / TB_PERIOD) / (TB_SPREAD / TB_PERIOD)) ** 2)
    field = np.real(np.fft.ifft2(np.fft.fft2(white) * band))
    bone = field > np.quantile(field, 1.0 - BV_TV)
    d = depth[:, None]
    clean = np.where(d < peri, 0.0, np.where(d < endo, RHO_C, np.where(bone, RHO_T, 0.0)))
    # cortical pores
    n_pores = int(WIDTH * 4)
    pu = rng.uniform(0, WIDTH, n_pores)
    for c, r in zip(pu, rng.uniform(0.03, 0.06, n_pores)):
        j = int(c / PIXEL)
        pd = peri[j] + rng.uniform(0.15, 0.85) * thick[j]
        mask = (d - pd) ** 2 + (u[None, :] - c) ** 2 < r ** 2
        clean[mask & (d > peri) & (d < endo)] = 0.0
    blurred = ndimage.gaussian_filter(clean, PSF / PIXEL)
    noise = correlated_noise(rng, (rows, cols), kernel)
    return dict(depth=depth, u=u, peri=peri, endo=endo, clean=clean, image=blurred + noise, noise=noise)


def correlated_noise(rng, shape, kernel):
    """Noise of SD NOISE_SD whose correlation over a distance r is
    exp(-r / CORR_LENGTH) ("exponential": along any line an AR(1), the
    model's assumption) or exp(-r² / (4 KERNEL²)) ("gaussian": white noise
    through a Gaussian reconstruction kernel)."""
    white = rng.standard_normal(shape)
    if kernel == "gaussian":
        noise = ndimage.gaussian_filter(white, KERNEL / PIXEL)
    else:
        fy = np.fft.fftfreq(shape[0], PIXEL)[:, None]
        fx = np.fft.fftfreq(shape[1], PIXEL)[None, :]
        k2 = (2 * np.pi) ** 2 * (fx ** 2 + fy ** 2)
        spectrum = (1 + k2 * CORR_LENGTH ** 2) ** -1.5  # the 2D spectrum of exp(-r / l)
        noise = np.real(np.fft.ifft2(np.fft.fft2(white) * np.sqrt(spectrum)))
    return noise * (NOISE_SD / noise.std())


def profiles(sec):
    """Columns every PROFILE_SPACING, sampled every STEP."""
    every = int(round(PROFILE_SPACING / PIXEL))
    cols = np.arange(every // 2, sec["image"].shape[1], every)
    rows = np.arange(0, sec["image"].shape[0], int(round(STEP / PIXEL)))
    x = sec["depth"][rows]
    return x, sec["image"][np.ix_(rows, cols)].T, sec["peri"][cols], sec["endo"][cols], cols


# ------------------------------------------------------------------ the step model

def step(x, p, rho_c=RHO_C):
    """Blurred soft tissue / cortex / trabecular step; p = (m, t, sigma, rho_s, rho_b)."""
    m, t, s, rs, rb = p
    a = 0.5 * (1 + erf((x - m + t / 2) / (s * np.sqrt(2))))
    b = 0.5 * (1 + erf((x - m - t / 2) / (s * np.sqrt(2))))
    return rs + (rho_c - rs) * a + (rb - rho_c) * b


def fit_step(x, y, p0):
    r = optimize.least_squares(lambda p: step(x, p) - y, p0, x_scale=(0.1, 0.1, 0.02, 50, 50),
                               bounds=([-2, 0.05, 0.01, -500, -500], [6, 5, 0.5, 1500, 1500]))
    return r.x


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
    gate g (same shape), by the Kalman filter with state (eps_j, eps_j-1, nu_j).
    Returns the cost per profile, in least-squares units (times the noise's
    long-run variance), and with trace=True the predictions and innovations."""
    a1, a2, s2 = tex
    var, phi = noise
    r = np.atleast_2d(r)
    g = np.broadcast_to(np.atleast_2d(g), r.shape)
    b, n = r.shape
    F = np.array([[a1, a2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, phi]])
    Q = np.diag([s2, 0.0, var * (1 - phi ** 2)])
    g0, g1 = ar2_stationary(a1, a2, s2) if s2 > 0 else (0.0, 0.0)
    P = np.broadcast_to(np.array([[g0, g1, 0], [g1, g0, 0], [0, 0, var]]), (b, 3, 3)).copy()
    s = np.zeros((b, 3))
    cost = np.zeros(b)
    pred, innov, svar = (np.zeros((b, n)) for _ in range(3))
    for j in range(n):
        if j > 0:
            s = s @ F.T
            P = F @ P @ F.T + Q
        h = np.stack([g[:, j], np.zeros(b), np.ones(b)], axis=1)
        ph = np.einsum("bij,bj->bi", P, h)
        S = np.einsum("bi,bi->b", h, ph)
        yhat = np.einsum("bi,bi->b", h, s)
        v = r[:, j] - yhat
        k = ph / S[:, None]
        s = s + k * v[:, None]
        P = P - np.einsum("bi,bj->bij", k, ph)
        base = var if j == 0 else var * (1 - phi ** 2)
        cost += 0.5 * v ** 2 / S + 0.5 * np.log(S / base)
        pred[:, j], innov[:, j], svar[:, j] = yhat, v, S
    long_run = var * (1 + phi) / (1 - phi)
    out = long_run * cost
    return (out, pred, innov, svar) if trace else out


def dense_cost(r, g, tex, noise):
    """The same cost from the dense covariance (checks the filter)."""
    a1, a2, s2 = tex
    var, phi = noise
    n = len(r)
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    acf = ar2_acf(a1, a2, n) * ar2_stationary(a1, a2, s2)[0]
    cov = np.outer(g, g) * acf[lag] + var * phi ** lag
    base = var * phi ** lag
    _, ld = np.linalg.slogdet(cov)
    _, ld0 = np.linalg.slogdet(base)
    long_run = var * (1 + phi) / (1 - phi)
    return long_run * (0.5 * r @ np.linalg.solve(cov, r) + 0.5 * (ld - ld0))


def spectral_cost(x, y, p, model):
    return kalman(y - step(x, p), gate(x, p, model["kappa"]), model["tex"], model["noise"])[0]


def fit_spectral(x, y, p0, model):
    scale = np.array([0.1, 0.1, 0.02, 50, 50])
    f = lambda z: spectral_cost(x, y, p0 + scale * z, model)
    z = optimize.minimize(f, np.zeros(5), method="Powell", options=dict(xtol=1e-3, ftol=1e-6)).x
    return p0 + scale * z


# ------------------------------------------------------------------ the estimation

def segments(x, r, p):
    """Soft tissue, cortex and trabecular index ranges of a profile's residuals."""
    m, t, s = p[0], p[1], abs(p[2])
    pe, en = m - t / 2, m + t / 2
    return [x < pe - 3 * s, (x > pe + 2 * s) & (x < en - 2 * s), x > en + 3 * s]


def acov(segs, long_run=0.0):
    """Pooled lag-0..2 autocovariances of mean-removed segments, with the
    mean-removal bias (about long_run / L per segment) added back."""
    sums, counts, inv = np.zeros(3), np.zeros(3), np.zeros(3)
    for seg in segs:
        if len(seg) < 3:
            continue
        d = seg - seg.mean()
        for k in range(3):
            sums[k] += d[k:] @ d[:len(d) - k]
            counts[k] += len(d) - k
            inv[k] += (len(d) - k) / len(d)
    return (sums + long_run * inv) / counts, counts, inv


def estimate(x, ys, fits):
    soft, cort, trab = [], [], []
    for y, p in zip(ys, fits):
        r = y - step(x, p)
        for lst, mask in zip((soft, cort, trab), segments(x, r, p)):
            lst.append(r[mask])
    noise = (0.0, 0.0)
    for _ in range(4):
        g, _, _ = acov(soft, noise[0] * (1 + noise[1]) / (1 - noise[1]) if noise[0] else 0.0)
        noise = (g[0], np.clip(g[1] / g[0], 0, 0.95))
    var, phi = noise
    nl = var * (1 + phi) / (1 - phi)
    tex = (0.0, 0.0, 0.0)
    for _ in range(4):
        tl = tex[2] / (1 - tex[0] - tex[1]) ** 2 if tex[2] else 0.0
        g, counts, inv = acov(trab, nl + tl)
        g = g - var * phi ** np.arange(3)
        det = g[0] ** 2 - g[1] ** 2
        a1 = (g[1] * g[0] - g[1] * g[2]) / det
        a2 = (g[0] * g[2] - g[1] ** 2) / det
        tex = (a1, a2, g[0] - a1 * g[1] - a2 * g[2])
    g0 = ar2_stationary(*tex)[0]
    kappa = 0.0
    for _ in range(4):
        c, _, _ = acov(cort, nl + kappa ** 2 * tex[2] / (1 - tex[0] - tex[1]) ** 2)
        kappa = min(1.0, np.sqrt(max(c[0] - var, 0.0) / g0))
    return dict(noise=noise, tex=tex, kappa=kappa, segments=(soft, cort, trab),
                segment_length=counts[0] / inv[0])


def period(tex):
    a1, a2, _ = tex
    r = np.sqrt(-a2)
    return 2 * np.pi / np.arccos(a1 / (2 * r)) * STEP, r


# ------------------------------------------------------------------ run

def main():
    rng = np.random.default_rng(SEED)
    sec = section(rng)
    x, ys, peri, endo, cols = profiles(sec)
    truth_t = endo - peri
    p0 = np.array([np.median(peri + endo) / 2, np.median(truth_t), 0.1, 0.0, 250.0])
    step_fits = np.array([fit_step(x, y, p0) for y in ys])
    model = estimate(x, ys, step_fits)
    per, reg = period(model["tex"])
    print(f"{len(ys)} profiles; noise sd {np.sqrt(model['noise'][0]):.1f}, phi {model['noise'][1]:.3f}; "
          f"texture period {per:.3f} mm, regularity {reg:.3f}, sd {np.sqrt(ar2_stationary(*model['tex'])[0]):.1f}, "
          f"kappa {model['kappa']:.3f}; mean trabecular segment {model['segment_length'] * STEP:.2f} mm")
    # the filter equals the dense likelihood
    p = step_fits[0]
    r = ys[0] - step(x, p)
    g = gate(x, p, model["kappa"])
    k, d = kalman(r, g, model["tex"], model["noise"])[0], dense_cost(r, g, model["tex"], model["noise"])
    print(f"filter {k:.6f}, dense {d:.6f}")
    spec_fits = np.array([fit_spectral(x, y, q, model) for y, q in zip(ys, step_fits)])
    err_step = step_fits[:, 1] - truth_t
    err_spec = spec_fits[:, 1] - truth_t
    for name, e, fits in (("step", err_step, step_fits), ("spectral", err_spec, spec_fits)):
        pe = fits[:, 0] - fits[:, 1] / 2 - peri
        print(f"{name}: thickness bias {1e3 * e.mean():.0f} um, RMSE {1e3 * np.sqrt((e ** 2).mean()):.0f} um, "
              f"periosteal RMSE {1e3 * np.sqrt((pe ** 2).mean()):.0f} um")
    # the same section with a Gaussian reconstruction kernel: not an AR(1)
    gsec = section(np.random.default_rng(SEED), kernel="gaussian")
    gx, gys, _, _, _ = profiles(gsec)
    gfits = np.array([fit_step(gx, y, p0) for y in gys])
    gmodel = estimate(gx, gys, gfits)
    a1, a2, s2 = gmodel["tex"]
    stationary = a2 > -1 and a1 + a2 < 1 and a2 - a1 < 1 and s2 > 0
    print(f"Gaussian kernel: noise sd {np.sqrt(gmodel['noise'][0]):.1f}, phi {gmodel['noise'][1]:.3f}; "
          f"texture a1 {a1:.3f}, a2 {a2:.3f}, s2 {s2:.1f}: {'stationary' if stationary else 'not stationary (off)'}")
    d = dict(sec=sec, x=x, ys=ys, peri=peri, endo=endo, cols=cols, step=step_fits, spec=spec_fits,
             model=model, gauss=dict(model=gmodel, stationary=stationary, noise=gsec["noise"]))
    draw(d)


# ------------------------------------------------------------------ figures

C_STEP, C_SPEC, C_TRUE = "#d6604d", "#2166ac", "0.25"


def case(d):
    """The profile where the two models' thickness errors differ most."""
    t = d["endo"] - d["peri"]
    return int(np.argmax(np.abs(d["step"][:, 1] - t) - np.abs(d["spec"][:, 1] - t)))


def fig_problem(d, plt):
    sec, x = d["sec"], d["x"]
    i = case(d)
    col = d["cols"][i]
    fig = plt.figure(figsize=(15, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    u0 = sec["u"][col]
    sl = slice(max(col - 400, 0), col + 400)
    ext = (sec["u"][sl][0] - u0, sec["u"][sl][-1] - u0, DEPTH[1], DEPTH[0])
    ax.imshow(sec["image"][:, sl], cmap="gray", extent=ext, aspect="equal", vmin=-200, vmax=1200)
    ax.plot(sec["u"][sl] - u0, sec["peri"][sl], color="#ffd84d", lw=1.2, label="true periosteal edge")
    ax.plot(sec["u"][sl] - u0, sec["endo"][sl], color="#7fd3ff", lw=1.2, label="true endosteal edge")
    ax.axvline(0, color="#ff7f0e", lw=2, label="the profile")
    ax.set_xlabel("along the surface (mm)")
    ax.set_ylabel("along the normal, into the bone (mm)")
    ax.set_title("(a) synthetic section: cortex over trabeculae")
    ax.legend(loc="lower left", fontsize=10, framealpha=0.85)
    a = fig.add_subplot(gs[0, 1])
    y = d["ys"][i]
    a.plot(x, y, color="0.55", lw=1, label="profile (sampled every 61 µm)")
    rows = np.arange(0, sec["clean"].shape[0], 2)
    a.plot(sec["depth"][rows], sec["clean"][rows, col], color="0.2", lw=0.8, alpha=0.5, label="tissue (no blur, no noise)")
    a.plot(x, step(x, d["step"][i]), color=C_STEP, lw=2.2, label="step model, least squares")
    a.plot(x, step(x, d["spec"][i]), color=C_SPEC, lw=2.2, label="spectral model (its mean)")
    for v in (d["peri"][i], d["endo"][i]):
        a.axvline(v, color=C_TRUE, ls=":", lw=1.5)
    for v in edges(d["step"][i]):
        a.axvline(v, color=C_STEP, ls="--", lw=1.5)
    for v in edges(d["spec"][i]):
        a.axvline(v, color=C_SPEC, ls="--", lw=1.5)
    a.set_ylabel("density")
    a.set_title(f"(b) the profile: true thickness {d['endo'][i] - d['peri'][i]:.2f} mm (dotted), "
                f"step {d['step'][i][1]:.2f} mm, spectral {d['spec'][i][1]:.2f} mm (dashed)")
    a.legend(loc="upper right", fontsize=10)
    b = fig.add_subplot(gs[1, 1], sharex=a)
    res = y - step(x, d["step"][i])
    b.plot(x, res, color=C_STEP, lw=1.3)
    b.axhline(0, color="0.5", lw=0.8)
    for v in (d["peri"][i], d["endo"][i]):
        b.axvline(v, color=C_TRUE, ls=":", lw=1.5)
    b.set_xlabel("position along the normal (mm)")
    b.set_ylabel("residual")
    b.set_title("(c) residuals of the step fit: an oscillation, not white noise")
    save(fig, "spectral_problem.png")


def edges(p):
    return p[0] - p[1] / 2, p[0] + p[1] / 2


def fig_processes(d, plt):
    rng = np.random.default_rng(1)
    n = int(6.0 / STEP)
    xs = STEP * np.arange(n)
    a1, a2 = 2 * 0.9 * np.cos(2 * np.pi * STEP / 0.8), -0.81
    g0 = ar2_stationary(a1, a2, 1.0)[0]
    procs = [
        ("white noise", lambda: rng.standard_normal(n), lambda f: np.ones_like(f), lambda k: (k == 0) * 1.0),
        ("AR(1): correlated noise, $\\varphi = 0.8$", lambda: simulate_ar1(1.0, 0.8, n, rng),
         lambda f: ar1_spectrum(1.0, 0.8, f), lambda k: 0.8 ** k),
        ("AR(2): a resonance, period 0.8 mm, $r = 0.9$", lambda: simulate_ar2(a1, a2, 1 / g0, n, rng),
         lambda f: ar2_spectrum(a1, a2, 1 / g0, f), lambda k: ar2_acf(a1, a2, len(k))),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 9.5), layout="constrained")
    lags = np.arange(int(2.0 / STEP))
    f = np.linspace(0, 0.5, 400)
    for c, (title, sim, spec, acf) in enumerate(procs):
        axes[0, c].plot(xs, sim(), color="#4d4d4d", lw=1)
        axes[0, c].set_title(title)
        axes[0, c].set_xlabel("position (mm)")
        axes[1, c].stem(lags * STEP, acf(lags), basefmt=" ", linefmt="C0-", markerfmt="C0.")
        axes[1, c].axhline(0, color="0.5", lw=0.8)
        axes[1, c].set_xlabel("lag (mm)")
        axes[1, c].set_ylim(-1, 1.05)
        axes[2, c].semilogy(f / STEP, spec(f), color="C0", lw=2)
        axes[2, c].set_xlabel("frequency (cycles/mm)")
        axes[2, c].set_ylim(1e-3, 1e2)
    axes[0, 0].set_ylabel("a sample path")
    axes[1, 0].set_ylabel("autocorrelation $\\gamma_k / \\gamma_0$")
    axes[2, 0].set_ylabel("power spectrum")
    axes[2, 2].axvline(1 / 0.8, color="0.4", ls=":", lw=1.2)
    axes[2, 2].annotate("1 / period", (1 / 0.8, 30), xytext=(4, 30), fontsize=10,
                        arrowprops=dict(arrowstyle="->", color="0.4"), va="center")
    save(fig, "spectral_processes.png")


def fig_poles(d, plt):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.8), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.5]))
    th = np.linspace(0, 2 * np.pi, 300)
    a.plot(np.cos(th), np.sin(th), color="0.5", lw=1)
    a.axhline(0, color="0.8", lw=0.8)
    a.axvline(0, color="0.8", lw=0.8)
    f = np.linspace(0, 0.5, 600)
    w0 = 2 * np.pi * STEP / 0.8
    cases = [(0.6, w0, "C0"), (0.85, w0, "C1"), (0.95, w0, "C2"), (0.9, 2 * np.pi * STEP / 0.4, "C4")]
    for r, w, c in cases:
        a1, a2 = 2 * r * np.cos(w), -r * r
        a.plot([r * np.cos(w)] * 2, [r * np.sin(w), -r * np.sin(w)], "x", color=c, ms=10, mew=2.5)
        g0 = ar2_stationary(a1, a2, 1.0)[0]
        b.semilogy(f / STEP, ar2_spectrum(a1, a2, 1 / g0, f), color=c, lw=2,
                   label=f"complex poles: $r = {r}$, period {2 * np.pi * STEP / w:.1f} mm")
    # real poles: a drift
    r1, r2 = 0.97, 0.5
    a1, a2 = r1 + r2, -r1 * r2
    a.plot([r1, r2], [0, 0], "o", color="C3", ms=8, mfc="none", mew=2)
    g0 = ar2_stationary(a1, a2, 1.0)[0]
    b.semilogy(f / STEP, ar2_spectrum(a1, a2, 1 / g0, f), color="C3", lw=2, ls="--",
               label="real poles 0.97 and 0.5: a drift (texture off)")
    w = w0
    a.annotate("", (0.85 * np.cos(w), 0.85 * np.sin(w)), (0, 0), arrowprops=dict(arrowstyle="->", color="C1"))
    a.text(0.25, 0.12, "$r$", color="C1", fontsize=13)
    a.text(0.42, 0.02, "$\\omega_0$", color="C1", fontsize=13)
    a.set_aspect("equal")
    a.set_xlim(-1.1, 1.1)
    a.set_ylim(-1.1, 1.1)
    a.set_title("(a) the poles in the complex plane")
    a.set_xlabel("real part")
    a.set_ylabel("imaginary part")
    b.set_xlabel("frequency (cycles/mm)")
    b.set_ylabel("power spectrum (unit variance)")
    b.set_ylim(1e-3, 1e3)
    b.legend(fontsize=10, loc="upper right")
    b.set_title("(b) their spectra: $r$ sets the peak's sharpness, $\\omega_0$ its frequency")
    save(fig, "spectral_poles.png")


def fig_model(d, plt):
    x, i, m = d["x"], case(d), d["model"]
    p = d["spec"][i]
    rng = np.random.default_rng(7)
    mean = step(x, p)
    g = gate(x, p, m["kappa"])
    eps = simulate_ar2(*m["tex"], len(x), rng)
    nu = simulate_ar1(*m["noise"], len(x), rng)
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True, layout="constrained")
    rows = [
        (mean, "mean $\\hat f(x)$: the step model", "#4d4d4d"),
        (g, f"texture gate $g(x)$: 0, then $\\kappa = {m['kappa']:.2f}$ in the cortex, then 1", "#1b7837"),
        (g * eps, "gated texture $g(x)\\,\\varepsilon(x)$: AR(2)", "#762a83"),
        (nu, "noise $\\nu(x)$: AR(1)", "#8c510a"),
    ]
    pe, en = edges(p)
    for ax, (v, title, c) in zip(axes, rows):
        ax.plot(x, v, color=c, lw=1.6)
        ax.set_title(title, loc="left")
        for e in (pe, en):
            ax.axvline(e, color="0.6", ls=":", lw=1.2)
    axes[4].plot(x, mean + g * eps + nu, color=C_SPEC, lw=1.3, label="a draw from the fitted model")
    axes[4].plot(x, d["ys"][i], color="0.55", lw=1.0, alpha=0.9, label="the measured profile")
    axes[4].set_title("their sum $y = \\hat f + g\\,\\varepsilon + \\nu$, next to the data", loc="left")
    axes[4].legend(loc="upper right", fontsize=10)
    for e in (pe, en):
        axes[4].axvline(e, color="0.6", ls=":", lw=1.2)
    axes[4].set_xlabel("position along the normal (mm)")
    save(fig, "spectral_model.png")


def fig_kalman(d, plt):
    x, i, m = d["x"], case(d), d["model"]
    p = d["spec"][i]
    r = d["ys"][i] - step(x, p)
    g = gate(x, p, m["kappa"])
    _, pred, innov, svar = kalman(r, g, m["tex"], m["noise"], trace=True)
    pred, innov, svar = pred[0], innov[0], svar[0]
    fig = plt.figure(figsize=(15, 9.5), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    a = fig.add_subplot(gs[0, :])
    a.plot(x, r, color="0.45", lw=1.2, label="residual $y_j - \\hat f_j$")
    a.plot(x, pred, color=C_SPEC, lw=1.8, label="one-step prediction from $y_1 \\ldots y_{j-1}$")
    a.fill_between(x, pred - 2 * np.sqrt(svar), pred + 2 * np.sqrt(svar), color=C_SPEC, alpha=0.15,
                   label="$\\pm 2\\sqrt{S_j}$, the innovation's spread")
    for e in edges(p):
        a.axvline(e, color="0.6", ls=":", lw=1.2)
    a.set_xlabel("position along the normal (mm)")
    a.set_title("(a) the filter predicts each sample from the ones before it", loc="left")
    a.legend(loc="upper left", fontsize=10, ncol=3)
    b = fig.add_subplot(gs[1, :2], sharex=a)
    b.plot(x, innov / np.sqrt(svar), color=C_SPEC, lw=1.2)
    b.axhline(0, color="0.5", lw=0.8)
    b.set_xlabel("position along the normal (mm)")
    b.set_title("(b) standardised innovations $v_j / \\sqrt{S_j}$: what the model could not predict", loc="left")
    c = fig.add_subplot(gs[1, 2])
    # pooled autocorrelation over all profiles' trabecular zones
    lags = np.arange(25)
    raw, std = np.zeros(len(lags)), np.zeros(len(lags))
    nr = 0
    for y, q in zip(d["ys"], d["spec"]):
        rr = y - step(x, q)
        _, _, v, s = kalman(rr, gate(x, q, m["kappa"]), m["tex"], m["noise"], trace=True)
        sel = x > q[0] + q[1] / 2 + 3 * q[2]
        if sel.sum() <= 30:
            continue
        a_, b_ = rr[sel] - rr[sel].mean(), (v[0] / np.sqrt(s[0]))[sel]
        b_ = b_ - b_.mean()
        raw += [a_[k:] @ a_[:len(a_) - k] for k in lags]
        std += [b_[k:] @ b_[:len(b_) - k] for k in lags]
        nr += 1
    c.plot(lags * STEP, raw / raw[0], "o-", color="0.45", ms=4, label="residuals")
    c.plot(lags * STEP, std / std[0], "o-", color=C_SPEC, ms=4, label="standardised innovations")
    c.axhline(0, color="0.5", lw=0.8)
    c.set_xlabel("lag (mm)")
    c.set_ylabel("autocorrelation")
    c.set_title(f"(c) trabecular zones, {nr} profiles", loc="left")
    c.legend(fontsize=10)
    save(fig, "spectral_kalman.png")


def fig_estimation(d, plt):
    x, m = d["x"], d["model"]
    soft, cort, trab = m["segments"]
    var, phi = m["noise"]
    a1, a2, s2 = m["tex"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    i = case(d)
    p = d["step"][i]
    r = d["ys"][i] - step(x, p)
    for mask, c, label in zip(segments(x, r, p), ("#8c510a", "#1b7837", "#762a83"),
                              ("soft tissue", "cortex", "trabecular")):
        rr = np.where(mask, r, np.nan)
        axes[0].plot(x, rr, color=c, lw=1.3, label=label)
    axes[0].plot(x, np.where(np.any(segments(x, r, p), axis=0), np.nan, r), color="0.75", lw=1, label="unused (edges)")
    axes[0].set_xlabel("position along the normal (mm)")
    axes[0].set_ylabel("residual of the step fit")
    axes[0].set_title("(a) one profile's residuals, by segment", loc="left")
    axes[0].legend(fontsize=10, loc="lower right")
    # empirical autocovariances to more lags, against the models
    lags = np.arange(30)

    def emp(segs):
        out = np.zeros(len(lags))
        cnt = np.zeros(len(lags))
        for s in segs:
            s = s - s.mean()
            for k in lags:
                if len(s) > k:
                    out[k] += s[k:] @ s[:len(s) - k]
                    cnt[k] += len(s) - k
        return out / np.maximum(cnt, 1)

    g_soft, g_trab = emp(soft), emp(trab)
    tex_acf = ar2_acf(a1, a2, len(lags)) * ar2_stationary(a1, a2, s2)[0]
    axes[1].plot(lags * STEP, g_soft, "o", color="#8c510a", ms=4, label="soft tissue (measured)")
    axes[1].plot(lags * STEP, var * phi ** lags, color="#8c510a", lw=2, label="AR(1) noise (fitted)")
    axes[1].plot(lags * STEP, g_trab, "o", color="#762a83", ms=4, label="trabecular (measured)")
    axes[1].plot(lags * STEP, tex_acf + var * phi ** lags, color="#762a83", lw=2, label="AR(2) + noise (fitted)")
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].axvspan(-0.01, 2.5 * STEP, color="0.9", zorder=0)
    axes[1].text(2.7 * STEP, 0.9 * g_trab[0], "lags 0–2:\nused for the fit", fontsize=10, va="top")
    axes[1].set_xlabel("lag (mm)")
    axes[1].set_ylabel("autocovariance")
    axes[1].set_title("(b) autocovariances, pooled over profiles", loc="left")
    axes[1].legend(fontsize=9, loc="upper right")
    # spectra: averaged periodograms of 2 mm windows against the model
    win = int(1.8 / STEP)

    def pgram(segs):
        acc, n = np.zeros(win // 2 + 1), 0
        for s in segs:
            if len(s) >= win:
                w = s[:win] - s[:win].mean()
                acc += np.abs(np.fft.rfft(w * np.hanning(win))) ** 2 / (np.hanning(win) ** 2).sum()
                n += 1
        return acc / max(n, 1)

    f = np.fft.rfftfreq(win)
    ff = np.linspace(0, 0.5, 400)
    axes[2].semilogy(f[1:] / STEP, pgram(soft)[1:], "o", color="#8c510a", ms=4, label="soft tissue (measured)")
    axes[2].semilogy(ff / STEP, ar1_spectrum(var, phi, ff), color="#8c510a", lw=2, label="AR(1) noise")
    axes[2].semilogy(f[1:] / STEP, pgram(trab)[1:], "o", color="#762a83", ms=4, label="trabecular (measured)")
    axes[2].semilogy(ff / STEP, ar2_spectrum(a1, a2, s2, ff) + ar1_spectrum(var, phi, ff), color="#762a83", lw=2,
                     label="AR(2) + noise")
    axes[2].set_xlabel("frequency (cycles/mm)")
    axes[2].set_ylabel("power spectrum")
    axes[2].set_title("(c) spectra (1.8 mm windows)", loc="left")
    axes[2].legend(fontsize=9, loc="upper right")
    save(fig, "spectral_estimation.png")


def fig_edge(d, plt):
    x, i, m = d["x"], case(d), d["model"]
    y = d["ys"][i]
    truth = d["endo"][i] - d["peri"][i]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.6), layout="constrained")
    ts = np.linspace(0.4, truth + 1.2, 120)
    for fit, c, label, cost in ((d["step"][i], C_STEP, "step model (least squares)",
                                 lambda P: 0.5 * ((y[None, :] - np.array([step(x, q) for q in P])) ** 2).sum(1)),
                                (d["spec"][i], C_SPEC, "spectral model",
                                 lambda P: np.array([spectral_cost(x, y, q, m) for q in P]))):
        pe = fit[0] - fit[1] / 2
        P = np.array([[pe + t / 2, t, *fit[2:]] for t in ts])
        v = cost(P)
        v = v - v.min()
        a.plot(ts, v, color=c, lw=2.2, label=label)
        a.plot(ts[np.argmin(v)], 0, "v", color=c, ms=11)
    a.axvline(truth, color=C_TRUE, ls=":", lw=1.8, label="true thickness")
    a.set_xlabel("cortical thickness $t$ (mm), periosteal edge held")
    a.set_ylabel("cost above its minimum")
    a.set_ylim(0, None)
    a.set_title("(a) the profile of figure 1: cost against thickness", loc="left")
    a.legend(fontsize=10)
    t_true = d["endo"] - d["peri"]
    e1, e2 = 1e3 * (d["step"][:, 1] - t_true), 1e3 * (d["spec"][:, 1] - t_true)
    bins = np.linspace(min(e1.min(), e2.min()), max(e1.max(), e2.max()), 40)
    b.hist(e1, bins, color=C_STEP, alpha=0.55, label=f"step: bias {e1.mean():.0f} µm, RMSE {np.sqrt((e1 ** 2).mean()):.0f} µm")
    b.hist(e2, bins, color=C_SPEC, alpha=0.55, label=f"spectral: bias {e2.mean():.0f} µm, RMSE {np.sqrt((e2 ** 2).mean()):.0f} µm")
    b.axvline(0, color=C_TRUE, ls=":", lw=1.5)
    b.set_xlabel("thickness error (µm)")
    b.set_ylabel("profiles")
    b.set_title(f"(b) all {len(e1)} profiles of the section", loc="left")
    b.legend(fontsize=10)
    save(fig, "spectral_edge.png")


def fig_noise(d, plt):
    """The noise's autocorrelation along the normals, an AR(1)-like and a
    Gaussian reconstruction kernel, against the AR(1) through lag 1."""
    lags = np.arange(12)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", sharey=True)
    for ax, noise, title in ((axes[0], d["sec"]["noise"], "(a) exponential correlation: an AR(1)"),
                             (axes[1], d["gauss"]["noise"], "(b) a Gaussian reconstruction kernel")):
        z = noise[::int(round(STEP / PIXEL)), :]
        z = z - z.mean()
        g = np.array([(z[k:] * z[:len(z) - k]).mean() for k in lags])
        rho = g / g[0]
        ax.plot(lags * STEP, rho, "o", color="#8c510a", ms=7, label="the noise along the normals")
        ax.plot(lags * STEP, rho[1] ** lags, color="#8c510a", lw=2,
                label=f"AR(1) through lag 1, $\\varphi$ = {rho[1]:.2f}")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("lag (mm)")
        ax.set_title(title, loc="left")
        ax.legend(fontsize=10)
    axes[0].set_ylabel("autocorrelation")
    save(fig, "spectral_noise.png")


def draw(d):
    plt = style()
    fig_noise(d, plt)
    fig_problem(d, plt)
    fig_processes(d, plt)
    fig_poles(d, plt)
    fig_model(d, plt)
    fig_kalman(d, plt)
    fig_estimation(d, plt)
    fig_edge(d, plt)


if __name__ == "__main__":
    main()
