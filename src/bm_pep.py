"""
Exact Primal Burer-Monteiro PEP Solver in R^d for Unanchored Extragradient
under both Monotone 1-Lipschitz (`mono_1lip`) and Kirszbraun-Exact 1-Cocoercive (`1_coco`)
pairwise constraints, with analytical gradients and post-hoc exact all-pairs verification.
"""
import math
import numpy as np
from scipy.optimize import minimize
from schedules import eval_linear_skew_sup, eval_linear_coco_sup


def solve_primal_bm_pep(alphas, betas, mode="mono_1lip", d=6, n_restarts=6, maxiter=220, seed=0):
    """
    Maximize ||F(z_T)||^2 over trajectories in R^d satisfying ||z_0 - z*|| = 1, F(z*) = 0,
    and all pairwise `mode` constraints (`mono_1lip` or `1_coco`).
    Returns (best_val, mv, lv, cv).
    """
    T = len(alphas)
    n_pts = 2 * T + 2
    rng = np.random.default_rng(seed)

    def unpack(vec):
        G = np.zeros((n_pts, d), dtype=np.float64)
        G[1:] = vec.reshape((2 * T + 1, d))
        X = np.zeros((n_pts, d), dtype=np.float64)
        X[1, 0] = 1.0
        for t in range(T):
            X[2 + 2 * t] = X[1 + 2 * t] - alphas[t] * G[1 + 2 * t]
            X[3 + 2 * t] = X[1 + 2 * t] - betas[t] * G[2 + 2 * t]
        return X, G

    def loss_and_grad(vec, pen):
        X, G = unpack(vec)
        dX = X[:, None, :] - X[None, :, :]
        dG = G[:, None, :] - G[None, :, :]
        ip = np.sum(dX * dG, axis=-1)
        nG2 = np.sum(dG * dG, axis=-1)
        if mode == "mono_1lip":
            nX2 = np.sum(dX * dX, axis=-1)
            vm = np.maximum(0.0, -ip)
            vl = np.maximum(0.0, nG2 - nX2)
            obj = -float(np.dot(G[-1], G[-1])) + pen * float(np.sum(vm * vm) + np.sum(vl * vl))
            wm = 4.0 * pen * vm
            wl = 4.0 * pen * vl
            dL_dX = -np.einsum("ab,abd->ad", wm, dG) - np.einsum("ab,abd->ad", wl, dX)
            dL_dG = -np.einsum("ab,abd->ad", wm, dX) + np.einsum("ab,abd->ad", wl, dG)
        elif mode == "1_coco":
            vc = np.maximum(0.0, nG2 - ip)
            obj = -float(np.dot(G[-1], G[-1])) + pen * float(np.sum(vc * vc))
            wc = 4.0 * pen * vc
            dL_dX = -np.einsum("ab,abd->ad", wc, dG)
            dL_dG = np.einsum("ab,abd->ad", wc, 2.0 * dG - dX)
        else:
            raise ValueError(f"Unknown mode {mode}")
        dL_dG[-1] += -2.0 * G[-1]

        adj_X = dL_dX.copy()
        grad_G = dL_dG.copy()
        for t in range(T - 1, -1, -1):
            grad_G[2 + 2 * t] += -betas[t] * adj_X[3 + 2 * t]
            adj_X[1 + 2 * t] += adj_X[3 + 2 * t]
            grad_G[1 + 2 * t] += -alphas[t] * adj_X[2 + 2 * t]
            adj_X[1 + 2 * t] += adj_X[2 + 2 * t]
        return obj, grad_G[1:].ravel()

    if mode == "mono_1lip":
        lin_val, lin_w = eval_linear_skew_sup(alphas, betas)
    else:
        lin_val, lin_phi = eval_linear_coco_sup(alphas, betas)
        lin_w = math.cos(lin_phi)

    best = (lin_val, 0.0, 0.0, 0.0)
    om_cands = [lin_w, min(0.85, 1.8 * lin_w), min(0.85, 3.0 * lin_w), max(1e-3, 0.5 * lin_w), 0.25, 0.50]

    for r in range(n_restarts):
        om = om_cands[r % len(om_cands)]
        G0 = np.zeros((2 * T + 1, d), dtype=np.float64)
        z = np.zeros(d); z[0] = 1.0
        for t in range(T):
            if mode == "mono_1lip":
                g = np.zeros(d); g[0] = -om * z[1]; g[1] = om * z[0]
                G0[2 * t] = g
                zm = z - alphas[t] * g
                gm = np.zeros(d); gm[0] = -om * zm[1]; gm[1] = om * zm[0]
                G0[2 * t + 1] = gm
            else:
                s = math.sqrt(max(0.0, 1.0 - om * om))
                g = np.zeros(d); g[0] = om * om * z[0] - om * s * z[1]; g[1] = om * s * z[0] + om * om * z[1]
                G0[2 * t] = g
                zm = z - alphas[t] * g
                gm = np.zeros(d); gm[0] = om * om * zm[0] - om * s * zm[1]; gm[1] = om * s * zm[0] + om * om * zm[1]
                G0[2 * t + 1] = gm
            z = z - betas[t] * gm
        if mode == "mono_1lip":
            G0[2 * T] = np.array([-om * z[1], om * z[0]] + [0.0] * (d - 2))
        else:
            s = math.sqrt(max(0.0, 1.0 - om * om))
            G0[2 * T] = np.array([om * om * z[0] - om * s * z[1], om * s * z[0] + om * om * z[1]] + [0.0] * (d - 2))
        if r >= 1:
            G0 += rng.normal(scale=0.12 * om, size=G0.shape)

        vec = G0.ravel()
        for pen in [100.0, 3e3, 1e5, 2e6]:
            res = minimize(loss_and_grad, vec, args=(pen,), jac=True, method="L-BFGS-B",
                           options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-9})
            vec = res.x

        X, G = unpack(vec)
        dX = X[:, None, :] - X[None, :, :]
        dG = G[:, None, :] - G[None, :, :]
        ip = np.sum(dX * dG, axis=-1)
        nX2 = np.sum(dX * dX, axis=-1)
        nG2 = np.sum(dG * dG, axis=-1)
        mv = float(np.max(np.maximum(0.0, -ip)))
        lv = float(np.max(np.maximum(0.0, nG2 - nX2)))
        cv = float(np.max(np.maximum(0.0, nG2 - ip)))
        val = float(np.dot(G[-1], G[-1]))
        feas = (mv < 1e-5 * max(1.0, val) and lv < 1e-5 * max(1.0, val)) if mode == "mono_1lip" else (cv < 1e-5 * max(1.0, val))
        if feas and val > best[0]:
            best = (val, mv, lv, cv)
    return best
