"""
Self-contained schedule generators and exact linear spectral evaluators for
unanchored Extragradient (EG):
    z_{t+1/2} = z_t - alpha_t F(z_t),
    z_{t+1}   = z_t - beta_t  F(z_{t+1/2}).
"""
import math
import numpy as np


def _vdc(n):
    """Van der Corput bit-reversal sequence in [0, 1)."""
    v, denom = 0.0, 1.0
    while n > 0:
        denom *= 2.0
        v += (n & 1) / denom
        n >>= 1
    return v


def balanced_interleave_equal(hs):
    """Spread long steps (> 1.0) in van der Corput order uniformly across base steps (<= 1.0)."""
    hs_sorted = sorted(hs)
    T = len(hs_sorted)
    short = [h for h in hs_sorted if h <= 1.0]
    long_steps = [h for h in hs_sorted if h > 1.0]
    if not long_steps:
        return hs_sorted
    nL = len(long_steps)
    vdc_idx = sorted(range(nL), key=lambda i: _vdc(i + 1))
    long_spread = [long_steps[i] for i in vdc_idx]
    out = []
    nS = len(short)
    s_pos = 0
    for j in range(nL):
        target_s = int(round((j + 1) * nS / (nL + 1)))
        out.extend(short[s_pos:target_s])
        s_pos = target_s
        out.append(long_spread[j])
    out.extend(short[s_pos:])
    assert len(out) == T
    return out


def build_mellin_r1_schedule(T, h0=0.80, h_min_long=2.4, frac_long=0.032, interleave=True):
    """
    Mellin r=1 equal-stepsize schedule achieving O(T^{-4/3}) on all linear monotone 1-Lipschitz
    operators: fraction frac_long of steps follow quantile law h_k = h_min_long * (1 - q_k)^{-2/3}.
    """
    n_long = int(math.floor(frac_long * T))
    if n_long < 1:
        raw = [h0] * T
    else:
        qs = (np.arange(n_long) + 0.5) / (n_long + 1.0)
        h_long = h_min_long * ((1.0 - qs) ** (-2.0 / 3.0))
        raw = [h0] * (T - n_long) + [float(x) for x in h_long]
    return balanced_interleave_equal(raw) if interleave else raw


def build_h2_tail_schedule(T, c=0.05, h_floor=0.70, interleave=True):
    """Critical h^{-2}-tail schedule h_{(k)} = max(h_floor, sqrt(c * T / (k - 0.5))) (1-indexed k=1..T)."""
    raw = [max(h_floor, math.sqrt(c * T / (k + 0.5))) for k in range(T)]
    return balanced_interleave_equal(raw) if interleave else raw


def build_silver_schedule(n):
    """Altschuler-Parrilo Silver stepsize schedule of length T = 2^n - 1."""
    rho = 1.0 + math.sqrt(2.0)
    if n == 1:
        return [math.sqrt(2.0)]
    prev = build_silver_schedule(n - 1)
    mid = 1.0 + (rho ** (n - 2))
    return prev + [mid] + prev


def build_hurwitz_reflected_eag(T, alpha_c=0.5):
    """
    Hurwitz-Reflected EAG-C(alpha_c) strictly positive unequal-stepsize EG schedule
    achieving O(1/T^2) on all linear monotone 1-Lipschitz operators, ordered by
    Lebedev-Finogenov / van der Corput bit-reversal on alpha_t * beta_t.
    """
    N = 2 * T
    M0 = np.zeros((N, N), dtype=np.float64)
    M1_diag = np.full(N, alpha_c, dtype=np.float64)
    for k in range(T):
        bk = 1.0 / (k + 2.0)
        M0[2 * k, 2 * k + 1] += 1.0
        M0[2 * k, 2 * k] -= (1.0 - bk)
        M0[2 * k, 0] -= bk
        if k + 1 < T:
            M0[2 * k + 1, 2 * (k + 1)] += 1.0
        M0[2 * k + 1, 2 * k] -= (1.0 - bk)
        M0[2 * k + 1, 0] -= bk
    A = (-1.0 / M1_diag)[:, None] * M0
    roots = np.linalg.eigvals(A)
    roots_rhp = np.abs(roots.real) + 1j * roots.imag

    tol = 1e-8
    real_roots = sorted(float(r.real) for r in roots_rhp if abs(r.imag) <= tol)
    pos_imag = [r for r in roots_rhp if r.imag > tol]
    pairs = []
    for r in pos_imag:
        re = float(r.real)
        mod2 = float(r.real ** 2 + r.imag ** 2)
        pairs.append((1.0 / (2.0 * re), 2.0 * re / mod2))
    assert len(real_roots) % 2 == 0
    for i in range(len(real_roots) // 2):
        r1 = real_roots[i]
        r2 = real_roots[len(real_roots) - 1 - i]
        pairs.append((1.0 / (r1 + r2), (r1 + r2) / (r1 * r2)))

    srt = sorted(pairs, key=lambda p: p[0] * p[1])
    idx = sorted(range(len(srt)), key=lambda i: _vdc(i))
    return [srt[i] for i in idx]


def eval_linear_skew_sup(alphas, betas, n_grid=5000):
    """
    Exact worst-case ||F(z_T)||^2 over 2D linear skew-symmetric rotations F(z) = omega * J z,
    omega in (0, 1]. Uses log-domain accumulation to avoid float64 overflow.
    """
    ws = np.geomspace(1e-5, 1.0, n_grid)
    u = ws * ws
    log_p = np.zeros_like(u)
    for a, b in zip(alphas, betas):
        val = (1.0 - a * b * u) ** 2 + (b * b) * u
        log_p += np.log(np.maximum(val, 1e-300))
    vals = np.log(u) + log_p
    idx = int(np.argmax(vals))
    return float(math.exp(min(vals[idx], 700.0))), float(ws[idx])


def eval_linear_coco_sup(alphas, betas, n_grid=4000):
    """
    Exact worst-case ||F(z_T)||^2 over linear 1-cocoercive operators (spectrum on boundary
    of disk |z - 1/2| <= 1/2: z = cos(phi) * exp(i*phi), phi in [0, pi/2)).
    """
    phis = np.linspace(1e-5, math.pi / 2.0 - 1e-5, n_grid)
    zs = np.cos(phis) * np.exp(1j * phis)
    log_p = np.zeros_like(phis)
    for a, b in zip(alphas, betas):
        m = 1.0 - b * zs + (a * b) * (zs * zs)
        log_p += np.log(np.maximum(np.abs(m) ** 2, 1e-300))
    vals = np.log(np.abs(zs) ** 2) + log_p
    idx = int(np.argmax(vals))
    return float(math.exp(min(vals[idx], 700.0))), float(phis[idx])
