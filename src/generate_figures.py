"""
Generate all 4 publication-grade figures from `results/verified_metrics.json`
and save directly to `figures/`.
"""
import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, SRC_DIR)

from schedules import build_mellin_r1_schedule, build_h2_tail_schedule, eval_linear_skew_sup
from catapults import run_coco_zero_deficit_catapult, run_coco_full_h2_catapult

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe scientific palette
C_BLUE = "#1f5a99"
C_RED = "#c9332b"
C_GREEN = "#238050"
C_ORANGE = "#d97316"
C_PURPLE = "#7a3b96"
C_GRAY = "#525c65"
C_TEAL = "#0f8b8d"


def load_metrics():
    with open(os.path.join(RESULTS_DIR, "verified_metrics.json"), "r") as f:
        return json.load(f)


def make_fig1(m):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: Linear vs. Nonlinear Extragradient Convergence Landscape
    Ts_ref = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096], dtype=float)
    ax1.loglog(Ts_ref, 0.75 / Ts_ref, "--", color=C_GRAY, lw=1.6, label=r"Constant EG $O(T^{-1})$")
    ax1.loglog(Ts_ref, 1.42 * (Ts_ref ** (-4.0 / 3.0)), "-.", color=C_BLUE, lw=1.8, label=r"Mellin $r=1$ Linear $O(T^{-4/3})$")
    ax1.loglog(Ts_ref, 15.8 * (Ts_ref ** (-2.0)), ":", color=C_TEAL, lw=2.0, label=r"Hurwitz-Ref. EAG Linear $O(T^{-2})$")

    # Mellin r=1 on Explicit C^{1,1} Global Saddle
    ms = m["theorem4"]["mellin_saddle"]
    ax1.loglog([r["T"] for r in ms], [r["val"] for r in ms], "s-", color=C_ORANGE, lw=2.2, ms=6,
               label=r"Mellin $r=1$ on Explicit $C^{1,1}$ Saddle")

    # Mellin r=1 on Pairwise pi/2 Chained Catapult
    mp = m["theorem2"]["mellin_blowup"]
    ax1.loglog([r["T"] for r in mp], [r["val"] for r in mp], "o-", color=C_RED, lw=2.2, ms=6,
               label=r"Mellin $r=1$ on $\pi/2$ Catapult (Thm 2)")

    # Hurwitz-Reflected EAG on 1D 1-smooth convex asymmetric quadratic
    h1 = m["theorem4"]["hurwitz_1d"]
    ax1.loglog([r["T"] for r in h1], [r["val_1d"] for r in h1], "^-", color=C_PURPLE, lw=2.2, ms=6.5,
               label=r"Hurwitz-Ref. EAG on 1D Convex $f_\mu$")

    # Impossibility barrier line (illustrative asymptotic slope T^{-1}/log^3 T)
    barrier = 0.08 / (Ts_ref * (np.log(Ts_ref) ** 1.0))
    ax1.fill_between(Ts_ref, 1e-8, barrier, color=C_RED, alpha=0.07)
    ax1.text(28, 3.5e-7, r"Forbidden by $\tilde{\Omega}(T^{-1})$ Impossibility" + "\n" + r"(Thms 2 & 3b)",
             color=C_RED, fontsize=8.8, fontweight="bold")

    ax1.set_title(r"(a) Linear Speedups Collapse Under Nonlinearity")
    ax1.set_xlabel(r"Horizon $T$")
    ax1.set_ylabel(r"Worst-Case Squared Gradient $\|F(z_T)\|^2$")
    ax1.set_ylim(5e-8, 5e7)
    ax1.set_xlim(14, 5200)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Sharp Korpelevich Phase Transition at H = 1/L (mono_1lip) and H = 2/L (1_coco)
    pm = m["frontier"]["phase_mono"]
    pc = m["frontier"]["phase_coco"]
    ax2.semilogy([r["H"] for r in pm], [r["ratio"] for r in pm], "o-", color=C_RED, lw=2.3, ms=6.5,
                 label=r"Monotone $1$-Lipschitz ($h_0 = 0.75$)")
    ax2.semilogy([r["H"] for r in pc], [r["ratio"] for r in pc], "s-", color=C_BLUE, lw=2.3, ms=6.5,
                 label=r"Global $1$-Cocoercive ($h_0 = 0.50$)")
    ax2.axvline(1.0, color=C_RED, ls="--", lw=1.4, alpha=0.8)
    ax2.axvline(2.0, color=C_BLUE, ls="--", lw=1.4, alpha=0.8)
    ax2.axhline(1.0, color=C_GRAY, ls=":", lw=1.2)
    ax2.annotate(r"$H = 1/L$" + "\n(Korpelevich\nthreshold)", xy=(1.0, 1.094), xytext=(1.12, 2.35),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), color=C_RED, fontsize=8.8)
    ax2.annotate(r"$H = 2/L$" + "\n(Cocoercive\nthreshold)", xy=(2.0, 1.00), xytext=(2.20, 4.20),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), color=C_BLUE, fontsize=8.8)

    ax2.set_title(r"(b) Sharp Single-Step Nonlinear Threshold ($T = 24$, 6D PEP)")
    ax2.set_xlabel(r"Middle-Step Magnitude $H = h_{T/2}$")
    ax2.set_ylabel(r"Nonlinear-to-Linear Ratio $V_{\mathrm{NL}} / V_{\mathrm{lin}}$")
    ax2.set_xlim(0.65, 4.18)
    ax2.set_ylim(0.92, 18.0)
    ax2.set_yticks([1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 15.0])
    ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.5)
    path = os.path.join(FIG_DIR, "fig1_impossibility_landscape.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def make_fig2(m):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Exponential Blowup vs Chain Depth M (T = 64) for ALL 3 Catapult Constructions
    Ms_pi2 = [r["M"] for r in m["theorem2"]["even_M"]]
    Vs_pi2 = [r["val"] for r in m["theorem2"]["even_M"]]

    # Compute M = 1, 2, 4, 8 curves for Zero-Deficit 1-coco (H=25) and Full-H^2 1-coco (H=40)
    Ms_c = [1, 2, 4, 8]
    Vs_zd25 = []
    Vs_fh40 = []
    for M in Ms_c:
        T = 64
        hs25 = [0.75] * T
        hs40 = [0.75] * T
        longs = [int(round((j + 0.5) * T / M)) for j in range(M)]
        for k in longs:
            hs25[k] = 25.0
            hs40[k] = 40.0
        r_zd = run_coco_zero_deficit_catapult(hs25, longs, theta_max=0.60, c_scale=0.85, verify_pairs=True)
        r_fh = run_coco_full_h2_catapult(hs40, longs, c_scale=0.65, ep_coeff=0.40, om_coeff=0.90, verify_pairs=True)
        assert r_zd["cv"] / max(1.0, r_zd["val"]) < 1e-13
        assert r_fh["cv"] == 0.0
        Vs_zd25.append(r_zd["val"])
        Vs_fh40.append(r_fh["val"])

    ax1.semilogy(Ms_pi2, Vs_pi2, "o-", color=C_RED, lw=2.3, ms=6.5,
                 label=r"Pairwise $\pi/2$ Monotone ($H=2.5$, $\mathrm{mv}\leq 10^{-16}$)")
    ax1.semilogy(Ms_c, Vs_zd25, "s-", color=C_BLUE, lw=2.3, ms=6.5,
                 label=r"Global $1$-Coco Zero-Deficit ($H=25$, $\mathrm{cv}\leq 10^{-16}$)")
    ax1.semilogy(Ms_c, Vs_fh40, "^-", color=C_GREEN, lw=2.3, ms=6.5,
                 label=r"Global $1$-Coco Full-$H^2$ ($H=40$, $\mathrm{cv}=0$ exact)")

    ax1.set_title(r"(a) Exponential Chained Catapult Growth vs. Depth $M$ ($T=64$)")
    ax1.set_xlabel(r"Number of Chained Long Steps $M$ (Dimension $d = 2M + 2$)")
    ax1.set_ylabel(r"Final Squared Gradient $\|F(z_T)\|^2$")
    ax1.set_xticks([1, 2, 4, 8, 12, 16])
    ax1.set_ylim(1e-6, 1e17)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Exact Poisson-Jensen Identity Verification across Extreme Aspect Ratios alpha/beta
    pj = [r for r in m["theorem1"]["poisson_jensen"] if r["a"] * r["b"] >= 0]
    labels = [f"({r['a']:g}, {r['b']:g})" for r in pj]
    x = np.arange(len(pj))
    w = 0.36
    ax2.bar(x - w / 2, [r["integral"] for r in pj], width=w, color=C_BLUE, label=r"Numerical $\int_0^\infty \omega^{-2}\log|M(i\omega)|^2\,d\omega$")
    ax2.bar(x + w / 2, [r["pi_abs_b"] for r in pj], width=w, color=C_ORANGE, alpha=0.88, label=r"Exact Theory $\pi|\beta|$ (independent of $\alpha$!)")
    for xi, r in zip(x, pj):
        ratio_ab = r["a"] / r["b"]
        lbl_ab = "1/30" if abs(ratio_ab - 1.0 / 30.0) < 1e-6 else f"{ratio_ab:g}"
        ax2.text(xi, max(r["integral"], r["pi_abs_b"]) + 0.45,
                 rf"$\alpha/\beta={lbl_ab}$", ha="center", fontsize=8.2, color=C_GRAY)

    ax2.set_title(r"(b) Exact Poisson–Jensen Identity $\int_0^\infty \omega^{-2}\log|M(i\omega)|^2 d\omega = \pi|\beta|$")
    ax2.set_xlabel(r"Stepsize Pair $(\alpha, \beta)$ with $\alpha\beta \geq 0$")
    ax2.set_ylabel(r"Integral Value")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 19.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.5)
    path = os.path.join(FIG_DIR, "fig2_chained_catapult_verification.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def make_fig3(m):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Explicit C^{1,1} Global Convex-Concave Saddle on Mellin r=1 & Schedule Z
    ms = m["theorem4"]["mellin_saddle"]
    Ts = [r["T"] for r in ms]
    ax1.loglog(Ts, [r["V_lin"] for r in ms], "--o", color=C_BLUE, lw=2.0, ms=6,
               label=r"Mellin $r=1$ Linear $V_{\mathrm{lin}} = O(T^{-4/3})$")
    ax1.loglog(Ts, [r["val"] for r in ms], "-s", color=C_RED, lw=2.4, ms=6.5,
               label=r"Mellin $r=1$ Explicit $C^{1,1}$ Saddle $\Phi(x,y)$")
    ax1.loglog(Ts, [r["huber_val"] for r in ms], "-.^", color=C_ORANGE, lw=2.0, ms=6,
               label=r"Mellin $r=1$ Huber-Clipped Saddle ($f_{\mathrm{next}}=[1,\dots,1]$)")

    # Annotate crossover and 473x gap
    ax1.annotate(f"{ms[-1]['ratio']:.0f}$\\times$ above\nlinear bound!",
                 xy=(ms[-1]["T"], ms[-1]["val"]), xytext=(720, 1.4e-2),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 color=C_RED, fontsize=9.2, fontweight="bold")
    ax1.annotate("Crossover\n($T = 512$)", xy=(512, ms[2]["val"]), xytext=(200, 1.7e-4),
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.1),
                 color=C_GRAY, fontsize=8.5)

    ax1.set_title(r"(a) Explicit $C^{1,1}$ Convex–Concave Saddle Breaks Mellin $r=1$")
    ax1.set_xlabel(r"Horizon $T$")
    ax1.set_ylabel(r"Final Squared Gradient $\|F_\Phi(z_T)\|^2$")
    ax1.set_xticks(Ts)
    ax1.set_xticklabels([str(t) for t in Ts])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylim(2.5e-5, 2.5e-1)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Low-Dimensional Collapse of Hurwitz-Reflected EAG (d=1 Convex & d=2 Hinge Saddle)
    h1 = m["theorem4"]["hurwitz_1d"]
    h2 = m["theorem4"]["hurwitz_2d"]
    m1 = m["theorem4"]["mellin_1d"]
    Ts_h = [r["T"] for r in h1]
    ax2.loglog(Ts_h, [r["V_lin"] for r in h1], "--", color=C_TEAL, lw=1.8,
               label=r"Hurwitz-Ref. EAG Linear $O(T^{-2})$")
    ax2.loglog(Ts_h, [r["val_1d"] for r in h1], "o-", color=C_PURPLE, lw=2.4, ms=6.5,
               label=r"Hurwitz-Ref. EAG on 1D Smooth Convex $f_\mu$")
    ax2.loglog([r["T"] for r in h2], [r["val_2d"] for r in h2], "s-", color=C_RED, lw=2.2, ms=6,
               label=r"Hurwitz-Ref. EAG on 2D Hinge Saddle ($\tau=0$)")
    ax2.loglog([r["T"] for r in m1], [r["val_1d"] for r in m1], "^:", color=C_GREEN, lw=2.0, ms=6,
               label=r"Mellin $r=1$ on 1D Smooth Convex $f_\mu$ (stable $O(T^{-2})$)")

    ax2.annotate(r"$2.87 \times 10^5$ blowup" + "\n(1D convex!)",
                 xy=(512, h1[-1]["val_1d"]), xytext=(88, 6e1),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.3),
                 color=C_PURPLE, fontsize=9.0, fontweight="bold")

    ax2.set_title(r"(b) Exponential Collapse of Hurwitz-Reflected EAG in $d=1, 2$")
    ax2.set_xlabel(r"Horizon $T$")
    ax2.set_ylabel(r"Worst-Case Squared Gradient $\|F(z_T)\|^2$")
    ax2.set_xticks(Ts_h)
    ax2.set_xticklabels([str(t) for t in Ts_h])
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylim(2e-7, 2e7)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.5)
    path = os.path.join(FIG_DIR, "fig3_explicit_saddle_and_1d_blowup.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def make_fig4(m):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Critical h^{-2} Tail Stability Cliff on Linear Rotations (c=0.05 vs c=0.10 vs c=0.15)
    Ts = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    for c_val, col, sty, lbl in [
        (0.05, C_BLUE, "o-", r"$c = 0.05$ (stable $O(1/(T\log T))$ linearly)"),
        (0.10, C_GREEN, "s-", r"$c = 0.10$ (near stability cliff $c_{\mathrm{crit}}\approx 0.136$)"),
        (0.15, C_RED, "^-", r"$c = 0.15$ (linear blowup at $\omega=1$!)"),
    ]:
        t_plot, y_plot = [], []
        for T in Ts:
            hs = build_h2_tail_schedule(T, c=c_val, h_floor=0.70)
            vl, _ = eval_linear_skew_sup(hs, hs)
            val = T * vl
            if val <= 1e22:
                t_plot.append(T)
                y_plot.append(val)
        ax1.loglog(t_plot, y_plot, sty, color=col, lw=2.2, ms=5.5, label=lbl)

    ax1.annotate(r"Reaches $1.3 \times 10^{71}$" + "\n" + r"at $T=4096$",
                 xy=(1024, 4.59e19), xytext=(55, 8e10),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 color=C_RED, fontsize=8.8, fontweight="bold")

    ax1.axhline(0.75, color=C_GRAY, ls="--", lw=1.4, label=r"Constant EG $T \cdot V_{\mathrm{lin}} \approx 0.75$")
    ax1.set_title(r"(a) Critical $h^{-2}$ Tail $h_{(k)}=\max(0.7, \sqrt{cT/(k-0.5)})$: Linear Scaling")
    ax1.set_xlabel(r"Horizon $T$")
    ax1.set_ylabel(r"Normalized Linear Risk $T \cdot V_{\mathrm{lin}}$")
    ax1.set_ylim(0.20, 5e21)
    ax1.set_xlim(14, 5200)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: 6D Burer-Monteiro Nonlinear PEP Comparison at T = 32
    nl_data = [r for r in m["frontier"]["critical_h2_nl"] if r["T"] == 32]
    pretty_names = [
        "Const\n$h=0.70$",
        "$h^{-2}$ tail\n($c=0.05$)",
        "$h^{-2}$ tail\n($c=0.07$)",
        "Mellin\n$r=1$",
    ]
    t_lin = [r["T_lin"] for r in nl_data]
    t_nl = [r["T_nl"] for r in nl_data]
    x = np.arange(len(pretty_names))
    w = 0.36
    ax2.bar(x - w / 2, t_lin, width=w, color=C_BLUE, label=r"Linear Rotation $T \cdot V_{\mathrm{lin}}$")
    ax2.bar(x + w / 2, t_nl, width=w, color=C_RED, label=r"Nonlinear 6D PEP $T \cdot V_{\mathrm{NL}}$")
    ax2.axhline(t_nl[0], color=C_GRAY, ls="--", lw=1.3, label=rf"Constant EG Baseline (${t_nl[0]:.3f}$)")
    for i in range(len(pretty_names)):
        ax2.text(x[i] - w / 2, t_lin[i] - 0.05, f"{t_lin[i]:.3f}", ha="center", va="top",
                 fontsize=8.2, color="white", fontweight="bold")
        ax2.text(x[i] + w / 2, t_nl[i] + 0.03, f"{t_nl[i]:.3f}\n({t_nl[i]/t_lin[i]:.2f}x)",
                 ha="center", va="bottom", fontsize=8.1, color=C_RED, fontweight="bold")

    ax2.set_title(r"(b) Nonlinear 6D PEP Pulls Critical $h^{-2}$ Tail Above Constant EG ($T=32$)")
    ax2.set_ylabel(r"Normalized Worst-Case Risk $T \cdot \|F(z_T)\|^2$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pretty_names)
    ax2.set_ylim(0, max(t_nl) * 1.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=1.5)
    path = os.path.join(FIG_DIR, "fig4_critical_h2_frontier.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    metrics = load_metrics()
    make_fig1(metrics)
    make_fig2(metrics)
    make_fig3(metrics)
    make_fig4(metrics)
    print("All 4 figures generated successfully.")
