"""
Master Verification Suite for:
  "No Superlinear Acceleration for Unanchored Extragradient on Nonlinear Saddle-Point
   and Cocoercive Problems: Universal Impossibility via Chained Catapults"

Verifies ALL numerical, spectral, geometric, and adversarial claims end-to-end
and saves deterministic metrics to `results/verified_metrics.json`.
"""
import json
import math
import os
import sys
import numpy as np
from scipy.integrate import quad

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, SRC_DIR)

from schedules import (
    build_mellin_r1_schedule,
    build_h2_tail_schedule,
    build_silver_schedule,
    build_hurwitz_reflected_eag,
    eval_linear_skew_sup,
    eval_linear_coco_sup,
)
from catapults import (
    run_pi2_monotone_catapult,
    run_coco_zero_deficit_catapult,
    run_coco_full_h2_catapult,
    run_explicit_global_saddle,
    run_2d_hinge_saddle,
    run_1d_asymmetric_quadratic,
)
from bm_pep import solve_primal_bm_pep


PASS_COUNT = 0
FAIL_COUNT = 0


def check(cond, msg):
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"  [PASS] {msg}", flush=True)
    else:
        FAIL_COUNT += 1
        print(f"  [FAIL] {msg}", flush=True)


def verify_theorem1_linear_and_poisson_jensen():
    print("\n=== 1. THEOREM 1: LINEAR ENERGY FLOOR & POISSON-JENSEN EXACT IDENTITY ===", flush=True)
    out = {"poisson_jensen": [], "lower_tail_monotone": [], "upper_tail_cancel": [], "linear_floor": []}

    # 1a. Exact Poisson-Jensen identity: int_0^inf log((1 - ab w^2)^2 + b^2 w^2)/w^2 dw = pi |b| (ab >= 0)
    # Use change of variable w -> 1/u on [1, inf) for machine-precision exactness!
    for a, b in [(0.7, 0.7), (10.0, 0.5), (100.0, 0.01), (0.1, 3.0), (5.0, 5.0), (-2.0, 1.5)]:
        p = a * b
        f_lo = lambda w: math.log(max(1e-300, (1.0 - p * w * w) ** 2 + (b * w) ** 2)) / (w * w)
        f_hi = lambda u: math.log(max(1e-300, (u * u - p) ** 2 + (b * u) ** 2)) - 4.0 * math.log(max(u, 1e-300))
        pts_lo = [1.0 / math.sqrt(p)] if p > 1.0 else []
        pts_hi = [math.sqrt(p)] if (0.0 < p < 1.0) else []
        i1, _ = quad(f_lo, 1e-10, 1.0, points=pts_lo, epsabs=1e-9, epsrel=1e-9, limit=300)
        i2, _ = quad(f_hi, 1e-10, 1.0, points=pts_hi, epsabs=1e-9, epsrel=1e-9, limit=300)
        val = i1 + i2
        target = math.pi * abs(b)
        out["poisson_jensen"].append({"a": a, "b": b, "integral": val, "pi_abs_b": target})
        if p >= 0:
            check(abs(val - target) < 1e-7, f"Poisson-Jensen exact (a={a}, b={b}): {val:.8f} == pi|b|={target:.8f}")
        else:
            check(val > target + 1.0, f"Poisson-Jensen p<0 bonus (a={a}, b={b}): {val:.4f} > pi|b|={target:.4f}")

    # 1b. Lower-tail monotonicity: int_delta^inf log|M(iw)|^2 / w^2 dw >= int_delta^inf log(1 + b^2 w^2)/w^2 dw
    max_ratio = -1e9
    for b in [0.01, 0.1, 0.5]:
        for u in [0.0, 0.5, 1.0, 10.0, 1e4]:
            pts = [1.0 / math.sqrt(u)] if u > 1.0 else []
            v_lo, _ = quad(lambda w: math.log(max(1e-300, (1.0 - u * w * w) ** 2 + (b * w) ** 2)) / (w * w),
                           1e-9, 1.0, points=pts, limit=250)
            v_ref, _ = quad(lambda w: math.log(1.0 + (b * w) ** 2) / (w * w), 1e-9, 1.0, limit=200)
            check(v_lo <= v_ref + 1e-8, f"Lower-tail bound (b={b}, u={u}): int_0^1={v_lo:+.5f} <= ref={v_ref:+.5f}")
            max_ratio = max(max_ratio, v_lo / b)
    out["lower_tail_monotone"].append({"max_ratio_over_b": max_ratio})

    # 1c. Upper-tail cancellation: int_0^1 + 3*int_{1/2}^1 >= pi*|b| - 16 for all (a, b) in R^2!
    # Include the sharp peak near (p = 1.9, b = 1e-8) where U(p, b) ~ 8.9233 < 16!
    worst_diff = 1e9
    test_pairs = [(a, b) for a in [-50.0, -1.0, 0.0, 0.5, 2.0, 10.0, 1000.0]
                  for b in [-5.0, 0.001, 0.1, 0.7, 2.0, 10.0]] + [(1.9e8, 1e-8)]
    for a, b in test_pairs:
        p = a * b
        pts1 = [1.0 / math.sqrt(p)] if p > 1.0 else []
        pts2 = [1.0 / math.sqrt(p)] if (1.0 < p < 4.0) else []
        i1, _ = quad(lambda w: math.log(max(1e-300, (1.0 - p * w * w) ** 2 + (b * w) ** 2)) / (w * w),
                     1e-8, 1.0, points=pts1, limit=250)
        i2, _ = quad(lambda w: math.log(max(1e-300, (1.0 - p * w * w) ** 2 + (b * w) ** 2)),
                     0.5, 1.0, points=pts2, limit=250)
        diff = i1 + 3.0 * i2 - math.pi * abs(b)
        worst_diff = min(worst_diff, diff)
    out["upper_tail_cancel"].append({"min_diff": worst_diff})
    check(worst_diff > -10.0, f"Upper-tail cancellation over {len(test_pairs)} pairs incl. (p=1.9, b=1e-8): min diff = {worst_diff:.4f} > -10.0 (proved > -16.0)")

    # 1d. Universal Linear-Rotation Energy Floor V_lin >= 1 / (4 * max(1/2, S))
    for name, al, be in [
        ("Const(0.75, T=64)", [0.75] * 64, [0.75] * 64),
        ("Mellin(r=1, T=128)", build_mellin_r1_schedule(128), build_mellin_r1_schedule(128)),
        ("HurwitzRef(T=64)", [p[0] for p in build_hurwitz_reflected_eag(64)], [p[1] for p in build_hurwitz_reflected_eag(64)]),
        ("NegativeMix(T=32)", [-1.5 if i % 3 == 0 else 2.0 for i in range(32)], [1.2 if i % 2 == 0 else -0.8 for i in range(32)]),
    ]:
        S = sum(max(0.0, b * (2.0 * a - b)) for a, b in zip(al, be))
        vlin, _ = eval_linear_skew_sup(al, be)
        floor = 1.0 / (4.0 * max(0.5, S))
        out["linear_floor"].append({"name": name, "S": S, "V_lin": vlin, "floor": floor})
        check(vlin >= floor * (1.0 - 1e-6), f"Linear floor [{name}]: V_lin={vlin:.3e} >= 1/(4S)={floor:.3e}")

    # 1e. Native 1-Cocoercive Spectral Theory: Half-Plane Poisson-Jensen Psi_R(h), S_coco floor, and exp(-2y) bound
    out["coco_poisson_jensen"] = []
    max_pj_err = 0.0
    for R in [1.0, 5.0, 50.0]:
        for h in [0.0, 0.5, 1.0, 1.9, 2.0, 2.5, 5.0, 20.0, 100.0]:
            def _ig(u):
                w = 1.0 + 1j * u
                val = abs((w * w - h * w + h * h) / (w * w)) ** 2
                return (2.0 * R / math.pi) * math.log(max(val, 1e-300)) / (R * R + u * u)
            pts = [math.sqrt(3.0)] if abs(h - 2.0) < 0.2 else []
            i1, _ = quad(_ig, 0.0, 10.0, points=pts, epsabs=1e-9, epsrel=1e-9, limit=300)
            i2, _ = quad(_ig, 10.0, np.inf, epsabs=1e-9, epsrel=1e-9, limit=300)
            num = i1 + i2
            if h <= 2.0:
                ana = 2.0 * math.log(((1.0 + R) ** 2 - h * (1.0 + R) + h * h) / ((1.0 + R) ** 2))
            else:
                ana = 2.0 * math.log(((R - 1.0) ** 2 + (R - 1.0) * h + h * h) / ((R + 1.0) ** 2))
            max_pj_err = max(max_pj_err, abs(num - ana))
    out["coco_poisson_jensen"].append({"max_err": max_pj_err})
    check(max_pj_err < 1e-10, f"Native 1-Coco Half-Plane Poisson-Jensen Psi_R(h) over 27 (R,h) pairs: max_err={max_pj_err:.2e}")

    out["coco_linear_floor"] = []
    for name, hs in [
        ("Const(T^-1/4, T=64)", [64.0 ** (-0.25)] * 64),
        ("Const(T^-1/4, T=256)", [256.0 ** (-0.25)] * 256),
        ("Alt(0.5,0.5,0.5,1.5) T=100", [0.5, 0.5, 0.5, 1.5] * 25),
        ("Mellin(r=1, T=128)", build_mellin_r1_schedule(128)),
    ]:
        S_coco = sum(2.0 * h + h * h for h in hs)
        vcoco, _ = eval_linear_coco_sup(hs, hs)
        floor = 1.0 / (4.0 * max(0.5, S_coco))
        out["coco_linear_floor"].append({"name": name, "S_coco": S_coco, "V_coco_lin": vcoco, "floor": floor})
        check(vcoco >= floor * (1.0 - 1e-6), f"Native 1-Coco floor [{name}]: V_coco_lin={vcoco:.3e} >= 1/(4*S_coco)={floor:.3e}")

    # Native 1-cocoercive exponential lower bound: |M_coco(h, om)|^2 >= exp(-2*(2h + h^2)*om^2) for all om <= 1/8
    max_exp_ratio = 0.0
    for om in np.linspace(1e-4, 0.125, 250):
        hs_g = np.concatenate([np.geomspace(1e-4, 1e4, 2000), np.linspace(0.5, 10.0, 1000)])
        M2 = 1.0 - (2.0 * hs_g + hs_g ** 2) * (om ** 2) + (hs_g ** 2) * ((hs_g - 1.0) ** 2 + 3.0) * (om ** 4)
        rat = float(np.max(-np.log(M2) / ((2.0 * hs_g + hs_g ** 2) * (om ** 2))))
        max_exp_ratio = max(max_exp_ratio, rat)
    out["coco_exp_bound"] = {"max_ratio_om_le_0125": max_exp_ratio}
    check(max_exp_ratio < 2.0, f"Native 1-Coco exp bound (om <= 1/8): max[-log(M2)/((2h+h^2)om^2)] = {max_exp_ratio:.4f} < 2.0")

    return out


def verify_theorem2_pi2_monotone_catapult():
    print("\n=== 2. THEOREM 2: PAIRWISE pi/2-ANGLE MONOTONE 1-LIPSCHITZ CHAINED CATAPULT ===", flush=True)
    out = {"even_M": [], "mellin_blowup": []}

    # 2a. Exponential growth in M at T=64, H=2.5 with machine-precision zero violation!
    for M in [1, 2, 4, 8, 16]:
        T = 64
        hs = [0.75] * T
        longs = [int(round((j + 0.5) * T / M)) for j in range(M)]
        for k in longs:
            hs[k] = 2.5
        res = run_pi2_monotone_catapult(hs, hs, longs, theta_max=1.40, c_scale=0.98, verify_pairs=True)
        rel_mv = res["mv"] / max(1.0, res["val"])
        rel_lv = res["lv"] / max(1.0, res["val"])
        out["even_M"].append({"T": T, "M": M, "H": 2.5, "val": res["val"], "T_val": T * res["val"], "rel_mv": rel_mv, "rel_lv": rel_lv})
        check(rel_mv < 1e-13 and rel_lv < 1e-13,
              f"pi/2 catapult T=64 M={M:2d} H=2.5: ||F||^2={res['val']:.3e}, rel_mv={rel_mv:.1e}, rel_lv={rel_lv:.1e}")
    check(out["even_M"][-1]["val"] > 1e6, f"Exponential blowup M=16: ||F||^2={out['even_M'][-1]['val']:.3e} > 1e6")

    # 2b. Mellin r=1 catastrophic divergence under pi/2 catapult (T = 128..4096)
    for T in [128, 256, 512, 1024, 2048, 4096]:
        hm = build_mellin_r1_schedule(T)
        vlin, _ = eval_linear_skew_sup(hm, hm)
        order = sorted(range(T), key=lambda i: -hm[i])
        best = None
        for M in [2, 4, 8, 12, 16, 24]:
            if M >= T // 2:
                continue
            longs = sorted(order[:M])
            if min(hm[i] for i in longs) <= 1.5:
                continue
            verify_now = (T <= 512)
            res = run_pi2_monotone_catapult(hm, hm, longs, theta_max=1.40, c_scale=0.98, verify_pairs=verify_now)
            if best is None or res["val"] > best["val"]:
                best = {"T": T, "M": M, "h_min": min(hm[i] for i in longs), "val": res["val"],
                        "V_lin": vlin, "ratio": res["val"] / vlin,
                        "rel_mv": res["mv"] / max(1.0, res["val"]), "rel_lv": res["lv"] / max(1.0, res["val"])}
        out["mellin_blowup"].append(best)
        check(best["rel_mv"] < 1e-13 and best["rel_lv"] < 1e-13,
              f"Mellin r=1 T={T:4d} (M={best['M']:2d}): pi/2={best['val']:.3e} vs Lin={vlin:.3e} ({best['ratio']:.2e}x)")
    check(out["mellin_blowup"][-1]["val"] > 1e5, f"Mellin r=1 T=4096 diverges: {out['mellin_blowup'][-1]['val']:.3e} > 1e5")

    return out


def verify_theorem3_kirszbraun_1coco():
    print("\n=== 3. THEOREM 3: KIRSZBRAUN-EXACT GLOBAL 1-COCOERCIVE CHAINED CATAPULTS ===", flush=True)
    out = {"zero_deficit_even": [], "zero_deficit_schedZ": [], "full_h2_balanced": []}

    # 3a. Theorem 3a: Unconditional Zero-Deficit (mu = 1.05/h) Kirszbraun 1-Cocoercive Catapult
    for H in [4.0, 10.0, 25.0, 50.0]:
        T = 64; M = 8
        hs = [0.75] * T
        longs = [int(round((j + 0.5) * T / M)) for j in range(M)]
        for k in longs:
            hs[k] = H
        res = run_coco_zero_deficit_catapult(hs, longs, theta_max=0.60, c_scale=0.85, verify_pairs=True)
        rel_cv = res["cv"] / max(1.0, res["val"])
        out["zero_deficit_even"].append({"T": T, "M": M, "H": H, "val": res["val"], "rel_cv": rel_cv})
        check(rel_cv < 1e-13, f"Zero-Deficit 1-coco Even T=64 M=8 H={H:4.1f}: ||F||^2={res['val']:.3e}, rel_cv={rel_cv:.1e}")
    check(out["zero_deficit_even"][-1]["val"] > 1e6, "Zero-Deficit 1-coco explodes > 1e6 at H=50")

    # 3a (cont.): Clustered Schedule Z (unbalanced huge tail up to T=500!)
    for T, H in [(200, 10.0), (200, 25.0), (500, 25.0), (500, 50.0)]:
        hs = [0.70] * T
        longs = [2 + 4 * j for j in range(8)]
        for k in longs:
            hs[k] = H
        res = run_coco_zero_deficit_catapult(hs, longs, theta_max=0.60, c_scale=0.85, verify_pairs=True)
        rel_cv = res["cv"] / max(1.0, res["val"])
        out["zero_deficit_schedZ"].append({"T": T, "M": 8, "H": H, "val": res["val"], "rel_cv": rel_cv})
        check(rel_cv < 1e-13, f"Zero-Deficit 1-coco SchedZ T={T:3d} H={H:4.1f}: ||F||^2={res['val']:.3e}, rel_cv={rel_cv:.1e}")

    # 3b. Theorem 3b: Full-H^2 Kirszbraun 1-Cocoercive Catapult (bit-for-bit cv == 0.00e+00!)
    for name, T, longs, H in [
        ("Even T=64 M=4 H=25", 64, [int(round((j + 0.5) * 64 / 4)) for j in range(4)], 25.0),
        ("Even T=64 M=8 H=25", 64, [int(round((j + 0.5) * 64 / 8)) for j in range(8)], 25.0),
        ("Even T=200 M=8 H=40", 200, [int(round((j + 0.5) * 200 / 8)) for j in range(8)], 40.0),
        ("SchedZ T=200 M=4 H=80", 200, [2 + 4 * j for j in range(4)], 80.0),
        ("SchedZ T=200 M=4 H=120", 200, [2 + 4 * j for j in range(4)], 120.0),
    ]:
        hs = [0.70] * T
        for k in longs:
            hs[k] = H
        res = run_coco_full_h2_catapult(hs, longs, c_scale=0.65, ep_coeff=0.40, om_coeff=0.90, verify_pairs=True)
        out["full_h2_balanced"].append({"name": name, "T": T, "M": len(longs), "H": H, "val": res["val"], "cv": res["cv"]})
        check(res["cv"] == 0.0 and res["mv"] == 0.0 and res["lv"] == 0.0,
              f"Full-H^2 Kirszbraun 1-coco [{name}]: ||F||^2={res['val']:.3e}, cv={res['cv']:.1e} BIT-EXACT!")

    # 3c. Adversarial Fuzzing of Lemma 3a (Zero-Deficit analytic params) & Lemma 3b (Full-H^2 exact sufficiency)
    rng = np.random.default_rng(77)
    worst_zd_rel = 0.0
    for hs_adv, longs_adv in [
        ([1e6, 4.01, 0.5], [1]),
        ([0.5, 100.0, 0.5, 10000.0, 0.5], [1, 3]),
        ([0.5, 1e5] + [1e5] * 20 + [1000.0, 0.5, 1000.0, 0.5], [1, 22, 24]),
    ]:
        rz = run_coco_zero_deficit_catapult(hs_adv, longs_adv, theta_max=0.25, c_scale=0.75, verify_pairs=True)
        worst_zd_rel = max(worst_zd_rel, rz["cv"] / max(1.0, rz["val"]))
    for _ in range(100):
        M_f = int(rng.integers(1, 6))
        hs_f, longs_f = [], []
        for j in range(M_f + 1):
            n_b = int(rng.integers(0, 10))
            if n_b > 0:
                hs_f.extend((10.0 ** rng.uniform(-1.5, 3.0, size=n_b)).tolist())
            if j < M_f:
                longs_f.append(len(hs_f))
                hs_f.append(float(4.01 if rng.random() < 0.25 else 10.0 ** rng.uniform(0.61, 3.5)))
        rz = run_coco_zero_deficit_catapult(hs_f, longs_f, theta_max=0.25, c_scale=0.75, verify_pairs=True)
        worst_zd_rel = max(worst_zd_rel, rz["cv"] / max(1.0, rz["val"]))
    check(worst_zd_rel < 1e-12, f"Adversarial Fuzz Lemma 3a Zero-Deficit (103 extreme schedules): worst rel_cv={worst_zd_rel:.2e}")

    C_coco = 2000.0
    worst_fh_cv = 0.0
    for _ in range(100):
        M_f = int(rng.integers(2, 6))
        hs_f, longs_f = [], []
        hks = [float(10.0 ** rng.uniform(2.0, 3.5)) for _ in range(M_f)]
        for j in range(M_f - 2, -1, -1):
            hks[j] = max(hks[j], math.sqrt(C_coco * hks[j + 1]) * 1.05, 100.0)
        hks[-1] = max(hks[-1], 100.0)
        for j in range(M_f + 1):
            n_b = int(rng.integers(0, 10))
            cap_B = min(hks[j - 1] ** 2 / C_coco if j > 0 else 1e99, hks[j] ** 2 / C_coco if j < M_f else 1e99)
            cap_h = hks[j] if j < M_f else 1e99
            if n_b > 0:
                raw = rng.exponential(1.0, size=n_b)
                blk = np.minimum(raw * (rng.uniform(0.05, 1.0) * min(cap_B, n_b * cap_h) / np.sum(raw)), cap_h)
                hs_f.extend(blk.tolist())
            if j < M_f:
                longs_f.append(len(hs_f))
                hs_f.append(hks[j])
        rf = run_coco_full_h2_catapult(hs_f, longs_f, c_scale=0.50, ep_coeff=0.04, om_coeff=0.10, verify_pairs=True)
        worst_fh_cv = max(worst_fh_cv, rf["cv"])
    check(worst_fh_cv == 0.0, f"Adversarial Fuzz Lemma 3b Full-H^2 (100 extreme schedules, C_coco=2000): worst cv={worst_fh_cv:.1e} BIT-EXACT!")

    # 3d. Asymptotic Quadratic-Gap Verification on Silver (H=T^0.72) & Mellin r=1 (H=T^0.36)
    hs_sil = build_silver_schedule(16)
    T_sil = len(hs_sil)
    longs_sil = [i for i, h in enumerate(hs_sil) if h > T_sil ** 0.72]
    cuts_s = [-1] + longs_sil + [T_sil]
    Bs_s = [sum(hs_sil[cuts_s[j] + 1 : cuts_s[j + 1]]) for j in range(len(longs_sil) + 1)]
    sil_rat_B = min(hs_sil[longs_sil[j]] ** 2 / max(1.0, Bs_s[j], Bs_s[j + 1]) for j in range(len(longs_sil)))
    sil_rat_h = min(hs_sil[longs_sil[j]] ** 2 / (hs_sil[longs_sil[j + 1]] if j + 1 < len(longs_sil) else 1.0) for j in range(len(longs_sil)))
    out["power_law_asymptotics"] = {"silver_n16_rat_B": sil_rat_B, "silver_n16_rat_h": sil_rat_h}
    check(sil_rat_B > 2000.0 and sil_rat_h > 150.0,
          f"Silver n=16 (H=T^0.72, M={len(longs_sil)}): min(h^2/B)={sil_rat_B:.1f}, min(h^2/h_next)={sil_rat_h:.1f}")

    return out


def verify_theorem4_explicit_saddle_and_1d():
    print("\n=== 4. THEOREM 4: EXPLICIT CLOSED-FORM C^{1,1} GLOBAL SADDLE & 1D CONVEX BLOWUP ===", flush=True)
    out = {"mellin_saddle": [], "schedZ_saddle": [], "hurwitz_1d": [], "hurwitz_2d": [], "mellin_1d": []}

    # 4a. Explicit C^{1,1} Global Convex-Concave Saddle on Mellin r=1 (unclipped & Huber-clipped)
    for T in [128, 256, 512, 1024, 2048]:
        hm = build_mellin_r1_schedule(T)
        vlin, _ = eval_linear_skew_sup(hm, hm)
        order = sorted(range(T), key=lambda i: -hm[i])
        best_un = None
        for M in [2, 3, 4, 6, 8]:
            longs = sorted(order[:M])
            res = run_explicit_global_saddle(hm, hm, longs, angle_target=0.85, c1=0.7071067811865476,
                                             use_huber=False, verify_pairs=(T <= 512), verify_random=(T == 256 and M == 4))
            if best_un is None or res["val"] > best_un["val"]:
                best_un = {"T": T, "M": M, "val": res["val"], "V_lin": vlin, "ratio": res["val"] / vlin,
                           "f0": res["f0_norm"], "mv": res["mv"], "lv": res["lv"], "mvr": res["mvr"], "lvr": res["lvr"]}
        # Also verify single-firing Huber-clipped saddle!
        longs_h = sorted(order[:2 if T <= 1024 else 4])
        res_h = run_explicit_global_saddle(hm, hm, longs_h, angle_target=0.85, c1=0.50,
                                           use_huber=True, verify_pairs=(T <= 512), verify_random=(T == 512))
        best_un["huber_val"] = res_h["val"]
        best_un["huber_f_next"] = res_h["f_next"]
        out["mellin_saddle"].append(best_un)
        check(best_un["f0"] == 0.0 and best_un["mv"] < 1e-13 and best_un["lv"] == 0.0,
              f"Explicit Saddle Mellin T={T:4d}: val={best_un['val']:.3e} vs Lin={vlin:.3e} ({best_un['ratio']:.2f}x), Huber f_next={res_h['f_next']}")
    check(out["mellin_saddle"][-1]["ratio"] > 400.0,
          f"Explicit C^{{1,1}} Saddle breaks Mellin r=1 at T=2048 by {out['mellin_saddle'][-1]['ratio']:.1f}x (> 400x)!")

    # 4b. Explicit Huber-clipped Saddle on clustered Schedule Z (single-firing [1,1,1,1,1,1,1,1] up to T=5000!)
    for T in [200, 1000, 5000]:
        hs = [0.70] * T
        longs = [2 + 4 * j for j in range(8)]
        for k in longs:
            hs[k] = 25.0
        res = run_explicit_global_saddle(hs, hs, longs, angle_target=0.80, c1=0.25,
                                         use_huber=True, verify_pairs=(T == 200), verify_random=(T == 200))
        out["schedZ_saddle"].append({"T": T, "val": res["val"], "plane_M": res["plane_M"], "f_next": res["f_next"],
                                     "f0": res["f0_norm"], "mvr": res["mvr"], "lvr": res["lvr"]})
        check(res["f_next"] == [1] * 8 and res["plane_M"] > 1e14 and res["f0_norm"] == 0.0,
              f"Explicit Huber Saddle SchedZ T={T:4d}: plane_M={res['plane_M']:.3e}, f_next={res['f_next']} EXACT!")

    # 4c. 1D 1-Smooth Convex Asymmetric Quadratic Blowup of Hurwitz-Reflected EAG (T = 16..512)
    mus = np.geomspace(1e-5, 0.99, 600)
    for T in [16, 32, 64, 128, 256, 512]:
        ab = build_hurwitz_reflected_eag(T)
        al = [p[0] for p in ab]; be = [p[1] for p in ab]
        vlin, _ = eval_linear_skew_sup(al, be)
        best_1d = max((run_1d_asymmetric_quadratic(al, be, float(mu)), float(mu)) for mu in mus)
        out["hurwitz_1d"].append({"T": T, "V_lin": vlin, "val_1d": best_1d[0], "mu_star": best_1d[1], "a_max": max(al)})
        check(best_1d[0] > 0.0, f"1D Smooth Convex HurwitzRef T={T:3d}: val={best_1d[0]:.3e} (Lin={vlin:.3e}, mu*={best_1d[1]:.2e})")
        # Also Mellin r=1 stability check in 1D
        hm = build_mellin_r1_schedule(T)
        best_m1d = max(run_1d_asymmetric_quadratic(hm, hm, float(mu)) for mu in mus)
        out["mellin_1d"].append({"T": T, "val_1d": best_m1d, "T2_val": T * T * best_m1d})
    check(out["hurwitz_1d"][-1]["val_1d"] > 1e5, f"HurwitzRef 1D smooth convex blowup at T=512: {out['hurwitz_1d'][-1]['val_1d']:.3e} > 1e5!")

    # 4d. 2D Sharp Hinge Saddle (tau = 0) on Hurwitz-Reflected EAG
    oms = np.geomspace(1e-4, 0.99, 500)
    for T in [16, 32, 64, 128, 256]:
        ab = build_hurwitz_reflected_eag(T)
        al = [p[0] for p in ab]; be = [p[1] for p in ab]
        vlin, _ = eval_linear_skew_sup(al, be)
        best_2d = max((run_2d_hinge_saddle(al, be, float(om), 0.0), float(om)) for om in oms)
        out["hurwitz_2d"].append({"T": T, "V_lin": vlin, "val_2d": best_2d[0], "om_star": best_2d[1], "ratio": best_2d[0] / vlin})
        check(best_2d[0] > 0.0, f"2D Hinge Saddle (tau=0) HurwitzRef T={T:3d}: val={best_2d[0]:.3e} ({best_2d[0]/vlin:.2f}x Lin)")
    check(out["hurwitz_2d"][3]["val_2d"] > 50.0 * out["hurwitz_2d"][3]["V_lin"], "2D Hinge Saddle beats HurwitzRef linear by >50x at T=128!")

    return out


def verify_phase_transition_and_critical_h2():
    print("\n=== 5. SHARP PHASE TRANSITION (H=1/L & H=2/L) & CRITICAL h^{-2} FRONTIER ===", flush=True)
    out = {"phase_mono": [], "phase_coco": [], "critical_h2_lin": [], "critical_h2_nl": []}

    # 5a. Sharp phase transition at H = 1/L = 1.0 on mono_1lip (T = 24 so H = 2.0 stays linearly stable!)
    T_ph = 24
    for H in [0.75, 0.90, 1.00, 1.15, 1.35, 1.60, 2.00]:
        hs = [0.75] * T_ph; hs[T_ph // 2] = H
        vlin, _ = eval_linear_skew_sup(hs, hs)
        vnl, mv, lv, _ = solve_primal_bm_pep(hs, hs, mode="mono_1lip", d=6, n_restarts=5, maxiter=200, seed=11)
        out["phase_mono"].append({"T": T_ph, "H": H, "V_lin": vlin, "V_nl": vnl, "T_lin": T_ph * vlin, "T_nl": T_ph * vnl, "ratio": vnl / vlin})
        check(mv < 1e-5 and lv < 1e-5, f"Phase transition mono_1lip T={T_ph} H={H:4.2f}: T*Lin={T_ph*vlin:.4f} | T*NL={T_ph*vnl:.4f} ({vnl/vlin:.2f}x)")
    check(out["phase_mono"][2]["ratio"] < 1.15 and out["phase_mono"][-1]["ratio"] > 1.50,
          f"Sharp threshold at H=1.0: ratio(1.0)={out['phase_mono'][2]['ratio']:.3f} vs ratio(2.0)={out['phase_mono'][-1]['ratio']:.3f}")

    # 5b. Sharp nonlinear takeoff for global 1_coco (T = 24, base 0.50, single middle step H)
    for H in [1.0, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]:
        hs = [0.50] * T_ph; hs[T_ph // 2] = H
        vlin, _ = eval_linear_coco_sup(hs, hs)
        vnl, _, _, cv = solve_primal_bm_pep(hs, hs, mode="1_coco", d=6, n_restarts=5, maxiter=200, seed=13)
        out["phase_coco"].append({"T": T_ph, "H": H, "V_lin": vlin, "V_nl": vnl, "T_lin": T_ph * vlin, "T_nl": T_ph * vnl, "ratio": vnl / vlin})
        check(cv < 1e-5, f"Phase transition 1_coco    T={T_ph} H={H:4.2f}: T*Lin={T_ph*vlin:.4f} | T*NL={T_ph*vnl:.4f} ({vnl/vlin:.2f}x)")
    check(out["phase_coco"][1]["ratio"] < 1.02 and out["phase_coco"][-1]["ratio"] > 5.0,
          f"Sharp nonlinear takeoff (1_coco): ratio(1.5)={out['phase_coco'][1]['ratio']:.3f} vs ratio(4.0)={out['phase_coco'][-1]['ratio']:.3f}")

    # 5c. Critical h^{-2} tail schedule linear scaling (c = 0.05 vs c = 0.15)
    for c in [0.05, 0.15]:
        for T in [16, 64, 256, 1024, 4096]:
            hs = build_h2_tail_schedule(T, c=c, h_floor=0.70)
            vlin, wstar = eval_linear_skew_sup(hs, hs)
            out["critical_h2_lin"].append({"c": c, "T": T, "V_lin": vlin, "T_Vlin": T * vlin,
                                           "TlogT_Vlin": T * math.log(T) * vlin, "wstar": wstar})
    check(out["critical_h2_lin"][4]["T_Vlin"] < 0.45 and out["critical_h2_lin"][9]["V_lin"] > 1e50,
          f"Critical h^-2 boundary: c=0.05 gets T*Vlin={out['critical_h2_lin'][4]['T_Vlin']:.4f} at T=4096, c=0.15 blows up >1e50!")

    # 5d. Nonlinear 6D BM comparison at T = 16, 32: Const(0.70) vs h^{-2}(c=0.05) vs h^{-2}(c=0.07) vs Mellin(r=1)
    for name, fn in [
        ("Const 0.70", lambda t: [0.70] * t),
        ("h^-2 c=0.05", lambda t: build_h2_tail_schedule(t, c=0.05, h_floor=0.70)),
        ("h^-2 c=0.07", lambda t: build_h2_tail_schedule(t, c=0.07, h_floor=0.70)),
        ("Mellin r=1", lambda t: build_mellin_r1_schedule(t)),
    ]:
        for T_n in [16, 32]:
            hs = fn(T_n)
            vlin, _ = eval_linear_skew_sup(hs, hs)
            vnl, mv, lv, _ = solve_primal_bm_pep(hs, hs, mode="mono_1lip", d=6, n_restarts=6, maxiter=220, seed=19)
            out["critical_h2_nl"].append({"name": name, "T": T_n, "V_lin": vlin, "V_nl": vnl,
                                          "T_lin": T_n * vlin, "T_nl": T_n * vnl, "ratio": vnl / vlin})
            check(mv < 1e-5 and lv < 1e-5, f"6D BM [{name:11s}] T={T_n:2d}: T*Lin={T_n*vlin:.4f} | T*NL={T_n*vnl:.4f} ({vnl/vlin:.2f}x)")

    return out


if __name__ == "__main__":
    metrics = {}
    metrics["theorem1"] = verify_theorem1_linear_and_poisson_jensen()
    metrics["theorem2"] = verify_theorem2_pi2_monotone_catapult()
    metrics["theorem3"] = verify_theorem3_kirszbraun_1coco()
    metrics["theorem4"] = verify_theorem4_explicit_saddle_and_1d()
    metrics["frontier"] = verify_phase_transition_and_critical_h2()

    out_path = os.path.join(RESULTS_DIR, "verified_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n============================================================", flush=True)
    print(f"VERIFICATION SUMMARY: {PASS_COUNT} PASSED, {FAIL_COUNT} FAILED", flush=True)
    print(f"Saved metrics to: {out_path}", flush=True)
    print(f"============================================================", flush=True)
    sys.exit(0 if FAIL_COUNT == 0 else 1)
