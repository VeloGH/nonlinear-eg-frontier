"""
Adversarial Nonlinear Operator Constructions & Exact All-Pairs Verifiers:
  1. Pairwise pi/2-Angle Chained Catapult in R^{2M+2} (Theorem 2: monotone 1-Lipschitz PEP).
  2. Unconditional Zero-Deficit (mu = 1.05/h) Kirszbraun 1-Cocoercive Chained Catapult
     in R^{2M+2} (Theorem 3a: globally 1-cocoercive & monotone 1-Lipschitz, zero balance assumption).
  3. Full-H^2 Kirszbraun 1-Cocoercive Chained Catapult in R^{2M+2} (Theorem 3b: globally
     1-cocoercive & monotone 1-Lipschitz on all C_bal-balanced schedules).
  4. Explicit Closed-Form C^{1,1} Globally Convex-Concave Saddle Function Phi(x, y) in R^{2M+2}
     with Alternating Disjoint Huber-Clipped Hinges (Theorem 4a).
  5. Explicit 2D Sharp Hinge Saddle Phi(x, y) = om*x*y - ((1-om^2)/2)*((y-tau)_+)^2.
  6. Explicit 1D 1-Smooth Convex Asymmetric Quadratic f_mu(x) = (mu/2) x_+^2 + (1/2) x_-^2 (Theorem 4b).
"""
import math
import numpy as np


def J2(v):
    """90-degree counterclockwise rotation J(x, y) = (-y, x)."""
    return np.array([-v[1], v[0]], dtype=np.float64)


def apply_boundary_coco_rot(zp, om):
    """Exact boundary 1-cocoercive rotation: F_om(z) = om^2 z + om*sqrt(1-om^2) J z."""
    s = math.sqrt(max(0.0, 1.0 - om * om))
    return np.array([om * om * zp[0] - om * s * zp[1],
                     om * s * zp[0] + om * om * zp[1]], dtype=np.float64)


def check_all_pairs(X, G):
    """
    Exact O(N^2) check across ALL pairs (i, j) for:
      mv = max(0, -<X_i - X_j, G_i - G_j>)            (monotonicity violation)
      lv = max(0, ||G_i - G_j||^2 - ||X_i - X_j||^2)  (1-Lipschitz violation)
      cv = max(0, ||G_i - G_j||^2 - <X_i - X_j, G_i - G_j>) (1-cocoercivity violation)
    """
    dX = X[:, None, :] - X[None, :, :]
    dG = G[:, None, :] - G[None, :, :]
    ip = np.sum(dX * dG, axis=-1)
    nX2 = np.sum(dX * dX, axis=-1)
    nG2 = np.sum(dG * dG, axis=-1)
    mv = float(np.max(np.maximum(0.0, -ip)))
    lv = float(np.max(np.maximum(0.0, nG2 - nX2)))
    cv = float(np.max(np.maximum(0.0, nG2 - ip)))
    return mv, lv, cv


# ==============================================================================
# 1. PAIRWISE pi/2-ANGLE CHAINED CATAPULT (THEOREM 2: MONOTONE 1-LIPSCHITZ PEP)
# ==============================================================================
def run_pi2_monotone_catapult(alphas, betas, long_indices, theta_max=1.40, c_scale=0.98, verify_pairs=True):
    """
    Exact pi/2-Angle Chained Catapult in R^{2M+2} (Theorem 2).
    Chooses block frequencies om_j via exact bisection so every block's cumulative rotation
    (including the exit midpoint step alpha_{k_{j+1}}) stays strictly inside [0, theta_max] <= pi/2.
    """
    T = len(alphas)
    M = len(long_indices)
    d = 2 * (M + 1)
    cuts = [-1] + list(long_indices) + [T]

    oms = []
    for j in range(M + 1):
        ts, te = cuts[j] + 1, cuts[j + 1]
        max_ab = max([abs(alphas[t] * betas[t]) for t in range(ts, te)] + [1e-12])
        max_a = max([abs(alphas[t]) for t in range(ts, te)] + [1e-12])
        om_hi = min(0.65, 0.50 / math.sqrt(max_ab), 0.70 / max_a)

        def max_block_angle(om):
            ang = 0.0
            worst = 0.0
            for t in range(ts, te):
                ang_m = ang + math.atan(alphas[t] * om)
                worst = max(worst, ang_m)
                denom = 1.0 - alphas[t] * betas[t] * om * om
                if denom <= 0.1:
                    return 99.0
                ang += math.atan2(betas[t] * om, denom)
                worst = max(worst, ang)
            if j < M:
                worst = max(worst, ang + math.atan(alphas[te] * om))
            return worst

        if max_block_angle(om_hi) <= theta_max:
            om = om_hi
        else:
            lo, hi = 0.0, om_hi
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if max_block_angle(mid) <= theta_max:
                    lo = mid
                else:
                    hi = mid
            om = lo
        oms.append(om)

    long_map = {k: j + 1 for j, k in enumerate(long_indices)}
    X = [np.zeros(d)] if verify_pairs else None
    G = [np.zeros(d)] if verify_pairs else None
    z = np.zeros(d)
    z[0] = 1.0
    ap = 0

    for t in range(T):
        if t in long_map:
            np_ = long_map[t]
            cp = np_ - 1
            om = oms[cp]
            g = np.zeros(d)
            g[2 * cp] = -om * z[2 * cp + 1]
            g[2 * cp + 1] = om * z[2 * cp]
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            zm = z - alphas[t] * g
            ak = alphas[t]
            nrm = math.hypot(z[2 * cp], z[2 * cp + 1])
            c_j = c_scale * math.sqrt(max(0.0, ak * ak - 1.0)) * om * nrm
            gm = np.zeros(d)
            gm[2 * np_] = c_j
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - betas[t] * gm
            ap = np_
        else:
            om = oms[ap]
            g = np.zeros(d)
            g[2 * ap] = -om * z[2 * ap + 1]
            g[2 * ap + 1] = om * z[2 * ap]
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            zm = z - alphas[t] * g
            gm = np.zeros(d)
            gm[2 * ap] = -om * zm[2 * ap + 1]
            gm[2 * ap + 1] = om * zm[2 * ap]
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - betas[t] * gm

    om_last = oms[ap]
    gT = np.zeros(d)
    gT[2 * ap] = -om_last * z[2 * ap + 1]
    gT[2 * ap + 1] = om_last * z[2 * ap]
    val = float(np.dot(gT, gT))
    if verify_pairs:
        X.append(z.copy()); G.append(gT.copy())
        mv, lv, cv = check_all_pairs(np.array(X), np.array(G))
    else:
        mv, lv, cv = 0.0, 0.0, 0.0
    return {"val": val, "mv": mv, "lv": lv, "cv": cv, "oms": oms}


# ==============================================================================
# 2. UNCONDITIONAL ZERO-DEFICIT KIRSZBRAUN 1-COCOERCIVE CATAPULT (THEOREM 3a)
# ==============================================================================
def run_coco_zero_deficit_catapult(hs, long_indices, theta_max=0.60, c_scale=0.85, verify_pairs=True):
    """
    Unconditional Zero-Deficit (mu = 1.05/h) Kirszbraun 1-Cocoercive Chained Catapult in R^{2M+2}.
    Works for ANY positive equal-stepsize schedule with checkpoints h_{k_j} >= 4 and ARBITRARY
    block lengths (zero balance assumption!). Exact pairwise 1-cocoercivity (cv = 0) implies
    a 100% GLOBAL 1-cocoercive (hence globally monotone & 1-Lipschitz) extension by Kirszbraun's Theorem!
    """
    T = len(hs)
    M = len(long_indices)
    d = 2 * (M + 1)
    cuts = [-1] + list(long_indices) + [T]

    oms = []
    for j in range(M + 1):
        ts, te = cuts[j] + 1, cuts[j + 1]
        sb = sum(abs(hs[t]) for t in range(ts, te))
        ea = abs(hs[te]) if j < M else 0.0
        mab = max([hs[t] ** 2 for t in range(ts, te)] + [1e-12])
        hk_next = abs(hs[te]) if j < M else 1.0
        om = min(0.12, 0.40 / math.sqrt(mab), theta_max / max(sb + ea, 1.0), 0.15 / math.sqrt(hk_next))
        oms.append(om)

    long_map = {k: j + 1 for j, k in enumerate(long_indices)}
    X = [np.zeros(d)] if verify_pairs else None
    G = [np.zeros(d)] if verify_pairs else None
    z = np.zeros(d)
    z[0] = 1.0
    ap = 0

    for t in range(T):
        if t in long_map:
            np_ = long_map[t]
            cp = np_ - 1
            om = oms[cp]
            zp = z[2 * cp : 2 * cp + 2]
            gp = apply_boundary_coco_rot(zp, om)
            g = np.zeros(d)
            g[2 * cp : 2 * cp + 2] = gp
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            h = hs[t]
            zm = z - h * g
            r2 = float(np.dot(zp, zp))
            mu = 1.05 / h
            lam = (1.5 * h + 3.0) * om
            budget = h * (1.0 - mu) - (1.0 - mu) ** 2 - lam * lam - h * lam * om
            c_val = c_scale * math.sqrt(max(0.0, budget)) * om * math.sqrt(r2)
            gm = np.zeros(d)
            gm[2 * cp : 2 * cp + 2] = mu * gp + (lam * om) * zp
            gm[2 * np_] = c_val
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - h * gm
            ap = np_
        else:
            om = oms[ap]
            g = np.zeros(d)
            g[2 * ap : 2 * ap + 2] = apply_boundary_coco_rot(z[2 * ap : 2 * ap + 2], om)
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            zm = z - hs[t] * g
            gm = np.zeros(d)
            gm[2 * ap : 2 * ap + 2] = apply_boundary_coco_rot(zm[2 * ap : 2 * ap + 2], om)
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - hs[t] * gm

    om = oms[ap]
    gT = np.zeros(d)
    gT[2 * ap : 2 * ap + 2] = apply_boundary_coco_rot(z[2 * ap : 2 * ap + 2], om)
    val = float(np.dot(gT, gT))
    if verify_pairs:
        X.append(z.copy()); G.append(gT.copy())
        mv, lv, cv = check_all_pairs(np.array(X), np.array(G))
    else:
        mv, lv, cv = 0.0, 0.0, 0.0
    return {"val": val, "mv": mv, "lv": lv, "cv": cv, "oms": oms}


# ==============================================================================
# 3. FULL-H^2 KIRSZBRAUN 1-COCOERCIVE CATAPULT (THEOREM 3b: BALANCED SCHEDULES)
# ==============================================================================
def run_coco_full_h2_catapult(hs, long_indices, c_scale=0.50, ep_coeff=0.04, om_coeff=0.10, verify_pairs=True):
    """
    Full-H^2 Kirszbraun-Exact 1-Cocoercive Chained Catapult in R^{2M+2} (Lemma 3b / Theorem 3b).
    Uses strictly 1-cocoercive rotations F^{(j)}(z) = eps_j z + om_j J z whose positive radial slack
    absorbs the full-H^2 midpoint kick g_{k+1/2}^{(j-1)} = -((h-1)/2) om_{j-1} J z_k + (eps_{j-1}/2) z_k
    with bit-for-bit exact cv = 0.00e+00 under the exact sufficiency condition:
      h_{k_j} >= 100,  max_{t in I_{j-1}} h_t <= h_{k_j},  h_{k_j}^2 >= C_coco * max(1, B_{j-1}, B_j, h_{k_{j+1}}).
    """
    T = len(hs)
    M = len(long_indices)
    d = 2 * (M + 1)
    cuts = [-1] + list(long_indices) + [T]

    oms = []
    epss = []
    for j in range(M + 1):
        ts, te = cuts[j] + 1, cuts[j + 1]
        B_j = sum(abs(hs[t]) for t in range(ts, te))
        ea = abs(hs[te]) if j < M else 0.0
        ep = min(0.10, ep_coeff / max(B_j, 1.0), ep_coeff / max(ea, 1.0))
        om = min(0.50 * math.sqrt(ep), om_coeff / max(B_j + ea, 1.0))
        oms.append(om)
        epss.append(ep)

    long_map = {k: j + 1 for j, k in enumerate(long_indices)}
    X = [np.zeros(d)] if verify_pairs else None
    G = [np.zeros(d)] if verify_pairs else None
    z = np.zeros(d)
    z[0] = 1.0
    ap = 0

    for t in range(T):
        if t in long_map:
            np_ = long_map[t]
            cp = np_ - 1
            om, ep = oms[cp], epss[cp]
            zp = z[2 * cp : 2 * cp + 2]
            gp = om * J2(zp) + ep * zp
            g = np.zeros(d)
            g[2 * cp : 2 * cp + 2] = gp
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            h = hs[t]
            zm = z - h * g
            r2 = float(np.dot(zp, zp))
            nu = 0.5 * ep
            rad_min = min(nu * (1.0 - h * ep) - nu * nu, h * ep * (ep - nu) - (ep - nu) ** 2)
            rot_b = 0.25 * max(0.0, h * h - 1.0) * (om * om) * r2 + min(0.0, rad_min) * r2
            c_val = c_scale * math.sqrt(max(0.0, rot_b))
            gm = np.zeros(d)
            gm[2 * cp : 2 * cp + 2] = -0.5 * (h - 1.0) * om * J2(zp) + nu * zp
            gm[2 * np_] = c_val
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - h * gm
            ap = np_
        else:
            om, ep = oms[ap], epss[ap]
            zp = z[2 * ap : 2 * ap + 2]
            g = np.zeros(d)
            g[2 * ap : 2 * ap + 2] = om * J2(zp) + ep * zp
            if verify_pairs:
                X.append(z.copy()); G.append(g.copy())
            zm = z - hs[t] * g
            zmp = zm[2 * ap : 2 * ap + 2]
            gm = np.zeros(d)
            gm[2 * ap : 2 * ap + 2] = om * J2(zmp) + ep * zmp
            if verify_pairs:
                X.append(zm.copy()); G.append(gm.copy())
            z = z - hs[t] * gm

    om, ep = oms[ap], epss[ap]
    zp = z[2 * ap : 2 * ap + 2]
    gT = np.zeros(d)
    gT[2 * ap : 2 * ap + 2] = om * J2(zp) + ep * zp
    val = float(np.dot(gT, gT))
    if verify_pairs:
        X.append(z.copy()); G.append(gT.copy())
        mv, lv, cv = check_all_pairs(np.array(X), np.array(G))
    else:
        mv, lv, cv = 0.0, 0.0, 0.0
    return {"val": val, "mv": mv, "lv": lv, "cv": cv, "oms": oms, "epss": epss}


# ==============================================================================
# 4. EXPLICIT CLOSED-FORM C^{1,1} GLOBAL CONVEX-CONCAVE SADDLE Phi(x, y) (THM 4a)
# ==============================================================================
def run_explicit_global_saddle(alphas, betas, long_indices, angle_target=0.80, c1=0.7071067811865476,
                               use_huber=True, verify_pairs=False, verify_random=False):
    """
    Explicit Closed-Form C^{1,1} Globally Convex-Concave Saddle Function Phi(x, y) on R^{2M+2}:
      Phi(x, y) = sum_{j=0}^M om_j s_j x_j y_j
                  - sum_{j odd}  L_H * psi_{delta_j}(c1*(y_{j-1} - tau_j) + c2*y_j)
                  + sum_{j even} L_H * psi_{delta_j}(c1*(x_{j-1} - tau_j) + c2*x_j)
    where psi_delta'(u) = min(delta, max(0, u)) (or u_+ when use_huber=False),
    c1 >= 0, c1^2 + c2^2 = 1, and L_H = 1 - max_j om_j.
    Every hinge acts on disjoint coordinates, so F = (nabla_x Phi, -nabla_y Phi) is
    100% provably globally monotone and globally 1-Lipschitz on ALL of R^{2M+2},
    with exact equilibrium F(0, 0) = 0 whenever c1 >= 0 and tau_j > 0.
    """
    assert 0.0 <= c1 <= 1.0, "c1 must satisfy 0 <= c1 <= 1 for F(0, 0) = 0."
    T = len(alphas)
    M = len(long_indices)
    cuts = [-1] + list(long_indices) + [T]
    c2 = math.sqrt(1.0 - c1 * c1)

    oms = []
    for j in range(M + 1):
        ts, te = cuts[j] + 1, cuts[j + 1]
        sb = sum(abs(betas[t]) for t in range(ts, te))
        mab = max([abs(alphas[t] * betas[t]) for t in range(ts, te)] + [1e-12])
        oms.append(min(0.35, 0.50 / math.sqrt(mab), angle_target / max(sb, 1.0)))

    L_H = 1.0 - max(oms)
    signs = [1.0 if (j == 0 or j % 2 == 1) else -1.0 for j in range(M + 1)]
    taus = [1e30] * M
    deltas = [1e30] * M
    lset = {k: idx for idx, k in enumerate(long_indices)}

    def eval_F(xv, yv):
        fx = np.array([oms[j] * signs[j] * yv[j] for j in range(M + 1)], dtype=np.float64)
        fy = np.array([-oms[j] * signs[j] * xv[j] for j in range(M + 1)], dtype=np.float64)
        fired = []
        for idx in range(M):
            j = idx + 1
            if j % 2 == 1:
                u = c1 * (yv[j - 1] - taus[idx]) + c2 * yv[j]
                if u > 0.0:
                    val = min(u, deltas[idx]) if use_huber else u
                    fy[j - 1] += L_H * c1 * val
                    fy[j] += L_H * c2 * val
                    fired.append(idx)
            else:
                u = c1 * (xv[j - 1] - taus[idx]) + c2 * xv[j]
                if u > 0.0:
                    val = min(u, deltas[idx]) if use_huber else u
                    fx[j - 1] += L_H * c1 * val
                    fx[j] += L_H * c2 * val
                    fired.append(idx)
        return fx, fy, fired

    # Calibration pass to determine fixed (tau_j, delta_j)
    xv = np.zeros(M + 1); yv = np.zeros(M + 1); xv[0] = 1.0
    mc = [0.0] * M
    for t in range(T):
        if t in lset:
            idx = lset[t]; j = idx + 1
            taus[idx] = max(yv[j - 1] if j % 2 == 1 else xv[j - 1], mc[idx], 1e-15)
        fx, fy, _ = eval_F(xv, yv)
        xm = xv - alphas[t] * fx; ym = yv - alphas[t] * fy
        if t in lset:
            idx = lset[t]; j = idx + 1
            u_ov = c1 * ((ym[j - 1] if j % 2 == 1 else xm[j - 1]) - taus[idx]) + c2 * (ym[j] if j % 2 == 1 else xm[j])
            deltas[idx] = max(u_ov, 1e-18)
        for idx in range(M):
            if t < long_indices[idx]:
                j = idx + 1
                mc[idx] = max(mc[idx], yv[j - 1] if j % 2 == 1 else xv[j - 1],
                              ym[j - 1] if j % 2 == 1 else xm[j - 1])
        fxm, fym, _ = eval_F(xm, ym)
        xv = xv - betas[t] * fxm; yv = yv - betas[t] * fym

    # Clean verification pass on the COMPLETELY FIXED operator F!
    fx0, fy0, _ = eval_F(np.zeros(M + 1), np.zeros(M + 1))
    f0_norm = float(math.hypot(float(np.linalg.norm(fx0)), float(np.linalg.norm(fy0))))
    xv = np.zeros(M + 1); yv = np.zeros(M + 1); xv[0] = 1.0
    X = [np.zeros(2 * M + 2)] if verify_pairs else None
    G = [np.zeros(2 * M + 2)] if verify_pairs else None
    fc_next = [0] * M
    for t in range(T):
        fx, fy, f1 = eval_F(xv, yv)
        if verify_pairs:
            X.append(np.concatenate([xv, yv])); G.append(np.concatenate([fx, fy]))
        xm = xv - alphas[t] * fx; ym = yv - alphas[t] * fy
        fxm, fym, f2 = eval_F(xm, ym)
        if verify_pairs:
            X.append(np.concatenate([xm, ym])); G.append(np.concatenate([fxm, fym]))
        for idx in f1 + f2:
            next_cut = long_indices[idx + 1] if idx + 1 < M else T
            if t < next_cut:
                fc_next[idx] += 1
        xv = xv - betas[t] * fxm; yv = yv - betas[t] * fym

    fxT, fyT, _ = eval_F(xv, yv)
    pgrad = [float(fxT[j] ** 2 + fyT[j] ** 2) for j in range(M + 1)]
    mv, lv = 0.0, 0.0
    if verify_pairs:
        X.append(np.concatenate([xv, yv])); G.append(np.concatenate([fxT, fyT]))
        mv, lv, _ = check_all_pairs(np.array(X), np.array(G))
    mvr, lvr = 0.0, 0.0
    if verify_random:
        rng = np.random.default_rng(2026)
        P = rng.normal(size=(400, 2 * M + 2))
        GP = np.array([np.concatenate(eval_F(p[:M + 1], p[M + 1:])[:2]) for p in P])
        mvr, lvr, _ = check_all_pairs(P, GP)
    return {
        "val": sum(pgrad), "plane_M": pgrad[-1], "f_next": fc_next,
        "f0_norm": f0_norm, "mv": mv, "lv": lv, "mvr": mvr, "lvr": lvr,
        "L_H": L_H, "oms": oms, "min_tau": min(taus) if taus else 0.0,
    }


# ==============================================================================
# 5. EXPLICIT 2D SHARP HINGE SADDLE & 1D ASYMMETRIC QUADRATIC (THEOREM 4b)
# ==============================================================================
def run_2d_hinge_saddle(alphas, betas, om, tau=0.0):
    """
    2D C^{1,1} convex-concave saddle Phi(x, y) = om*x*y - ((1-om^2)/2)*((y - tau)_+)^2.
    Sharp 1-Lipschitzness: ||J_F||_op <= 1 iff L_H <= 1 - om^2 (exact!).
    """
    assert 0.0 <= om <= 1.0 and tau >= 0.0
    L_H = 1.0 - om * om
    x, y = 1.0, 0.0
    for a, b in zip(alphas, betas):
        fx = om * y
        fy = -om * x + L_H * max(0.0, y - tau)
        xm = x - a * fx
        ym = y - a * fy
        fxm = om * ym
        fym = -om * xm + L_H * max(0.0, ym - tau)
        x = x - b * fxm
        y = y - b * fym
    fx = om * y
    fy = -om * x + L_H * max(0.0, y - tau)
    return float(fx * fx + fy * fy)


def run_1d_asymmetric_quadratic(alphas, betas, mu):
    """
    1D 1-smooth convex (hence globally 1-cocoercive & monotone 1-Lipschitz) asymmetric quadratic
    f_mu(x) = (mu/2) x_+^2 + (1/2) x_-^2, F_mu(x) = mu * x_+ + x_-, starting at x_0 = 1 (z* = 0).
    """
    assert 0.0 <= mu <= 1.0
    x = 1.0
    for a, b in zip(alphas, betas):
        g = mu * x if x >= 0.0 else x
        xm = x - a * g
        gm = mu * xm if xm >= 0.0 else xm
        x = x - b * gm
    gT = mu * x if x >= 0.0 else x
    return float(gT * gT)
