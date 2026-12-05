"""
make_plots.py - turns the files in results/ into slide-ready PNG figures.

Run AFTER run_project.py:
    python3 run_project.py      # creates results/*.csv and results/schedules.json
    python3 make_plots.py       # creates results/figures/*.png

Figures made (any figure whose input file is missing is skipped):
    fig1_untreated.png    Slide 2: untreated tumour passes the 500 cap
    fig2_optimal_52wk.png Slide 4: optimal 21-dose schedule over 52 weeks
    fig3_runtime.png      Slide 4 / report: runtime vs horizon K (log scale)
    fig4_nodes.png        Report: B&B nodes explored vs K
    fig5_pareto.png       Report: doses needed vs tumour cap S_TOL
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")                     # save files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

S_TOL, S_MIN = 500, 10

# ---- one consistent, slide-readable style for every figure ----
plt.rcParams.update({
    "figure.figsize": (10, 5.6),          # 16:9-ish, fills half to full slide
    "figure.dpi": 100,
    "savefig.dpi": 200,                   # sharp on projectors
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 17,
    "legend.fontsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2.5,
})
BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#1f77b4", "#e66101", "#1b9e77", "#7570b3", "#c0392b", "#7f7f7f"


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def limits(ax):
    """Dashed lines for the safe band [S_MIN, S_TOL]."""
    ax.axhline(S_TOL, color=RED, ls="--", lw=2)
    ax.axhline(S_MIN, color=GREY, ls="--", lw=1.5)


def have(fname):
    ok = os.path.exists(os.path.join(RES, fname))
    if not ok:
        print("skipped: results/%s not found (run run_project.py first)" % fname)
    return ok


# ---------------------------------------------------------------- schedules.json figures
if have("schedules.json"):
    sched = json.load(open(os.path.join(RES, "schedules.json")))
    s52 = sched["52"]

    # Fig 1 (Slide 2): untreated growth, first 9 weeks
    LETHAL = 1000                         # paper's lethal tumour size (about 1 kg)
    unt = s52["S_untreated"][:9]
    weeks = range(1, len(unt) + 1)
    first_bad = next(i + 1 for i, v in enumerate(unt) if v > S_TOL)
    first_dead = next(i + 1 for i, v in enumerate(unt) if v > LETHAL)
    fig, ax = plt.subplots()
    ax.plot(weeks, unt, "o-", color=PURPLE, ms=8, label="No treatment")
    ax.axhline(S_TOL, color=ORANGE, ls="--", lw=2)
    ax.axhline(LETHAL, color=RED, ls="-", lw=2)
    ax.text(1.1, S_TOL + 30, "acceptable limit = 500", color=ORANGE, fontsize=14)
    ax.text(1.1, LETHAL + 30, "lethal size = 1000", color=RED, fontsize=14)
    ax.annotate("passes 500 in week %d" % first_bad,
                xy=(first_bad, unt[first_bad - 1]), xytext=(first_bad - 3.6, unt[first_bad - 1] + 110),
                arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=15)
    ax.annotate("passes 1000 in week %d" % first_dead,
                xy=(first_dead, unt[first_dead - 1]), xytext=(first_dead - 3.9, unt[first_dead - 1] + 40),
                arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=15)
    ax.set(title="Without treatment, the tumour becomes lethal by week %d" % first_dead,
           xlabel="Week", ylabel="Tumour size (model units, approx. g)", ylim=(0, max(unt) * 1.15))
    ax.set_xticks(list(weeks))
    save(fig, "fig1_untreated.png")

    # Fig 2 (Slide 4): optimal schedule over 52 weeks
    S = s52["S_after_dosing"]
    K = len(S)
    dose_wks = s52["weeks_with_dose"]
    # Paper's model: G_k = A * S_(k-1) (growth, G_1 = S0), then S_k = G_k * (1 - RF * X_k).
    # Draw each week as growth up to G_k, then a vertical drop to S_k on dose weeks,
    # so the 60% cut (G_k -> 0.4 G_k) is visible instead of the net week-to-week change.
    S0, A = s52["S_untreated"][0], s52["S_untreated"][1] / s52["S_untreated"][0]
    G = [S0] + [A * v for v in S[:-1]]
    xs, ys = [1], [G[0]]
    for k in range(1, K + 1):
        if k > 1:
            xs.append(k); ys.append(G[k - 1])          # grow during the week
        xs.append(k); ys.append(S[k - 1])              # dose (vertical drop) or stay
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.plot(xs, ys, "-", color=BLUE, lw=2, label="Tumour size")
    ax.plot(dose_wks, [G[w - 1] for w in dose_wks], "o", color=BLUE, mfc="white", ms=6,
            label="Before dose, G (grows ×1.5 per week)")
    ax.plot(dose_wks, [S[w - 1] for w in dose_wks], "v", color=ORANGE, ms=9,
            label="After dose, S = 0.4 G (60%% removed), %d doses" % s52["doses"])
    limits(ax)
    ax.text(K + 1.5, S_TOL, "500 cap on S", color=RED, va="center", fontsize=14)
    ax.text(K + 1.5, S_MIN, "10 floor", color=GREY, va="center", fontsize=14)
    ax.set(title="Optimal plan: %d doses (cost %d); every post-dose size stays within 10 to 500"
                 % (s52["doses"], s52["cost"]),
           xlabel="Week", ylabel="Tumour size (model units, approx. g)",
           xlim=(0, K + 1), ylim=(0, max(G) * 1.22))
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=12)
    save(fig, "fig2_optimal_52wk.png")

# ---------------------------------------------------------------- scalability.csv figures
SETUPS = [("A_best_nocut_cold", "B&B A: best-first, no cut", RED, "s"),
          ("B_depth_ceil_cold", "B&B B: depth-first + ceiling cut", ORANGE, "^"),
          ("C_best_ceil_warm", "B&B C: cut + warm start", GREEN, "D")]

if have("scalability.csv"):
    sc = pd.read_csv(os.path.join(RES, "scalability.csv"))

    # Fig 3: runtime vs K
    fig, ax = plt.subplots()
    ax.plot(sc["K"], sc["dp_time"], "o-", color=BLUE, ms=7, label="Backward DP")
    for key, label, col, mk in SETUPS:
        if key + "_time" not in sc:
            continue
        d = sc.dropna(subset=[key + "_time"])
        ax.plot(d["K"], d[key + "_time"], mk + "-", color=col, ms=7, label=label)
        unproved = d[d[key + "_proved"].astype(str) == "False"]
        if len(unproved):                 # outlined markers = hit time cap, not proven
            ax.plot(unproved["K"], unproved[key + "_time"], mk, ms=13, mfc="none", mec="black", mew=1.5)
    ax.set_yscale("log")
    ax.set(title="DP solves every horizon in well under a second",
           xlabel="Treatment horizon K (weeks)", ylabel="Runtime (s, log scale)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=12)
    ax.text(1.02, 0.02, "outlined = stopped at time cap, not proven",
            transform=ax.transAxes, ha="left", fontsize=11, color=GREY, wrap=True)
    save(fig, "fig3_runtime.png")

    # Fig 4: nodes explored vs K
    fig, ax = plt.subplots()
    for key, label, col, mk in SETUPS:
        if key + "_nodes" not in sc:
            continue
        d = sc.dropna(subset=[key + "_nodes"])
        ax.plot(d["K"], d[key + "_nodes"], mk + "-", color=col, ms=7, label=label)
    ax.plot(sc["K"], sc["dp_states"], "o--", color=BLUE, ms=6, label="DP states (for scale)")
    ax.set_yscale("log")
    ax.set(title="Ceiling cut and warm start shrink the search tree",
           xlabel="Planning horizon K (weeks)", ylabel="Nodes / states (log scale)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=12)
    save(fig, "fig4_nodes.png")

# ---------------------------------------------------------------- pareto csv figure
if have("pareto_doses_vs_tumour_cap.csv"):
    par = pd.read_csv(os.path.join(RES, "pareto_doses_vs_tumour_cap.csv")).dropna(subset=["doses"])
    fig, ax = plt.subplots()
    ax.step(par["S_TOL"], par["doses"], where="post", color=BLUE)
    ax.plot(par["S_TOL"], par["doses"], "o", color=BLUE, ms=4)
    base = par.iloc[(par["S_TOL"] - S_TOL).abs().argmin()]
    ax.plot(base["S_TOL"], base["doses"], "o", color=ORANGE, ms=12, zorder=5)
    ax.annotate("paper's cap 500: %d doses" % base["doses"], xy=(base["S_TOL"], base["doses"]),
                xytext=(base["S_TOL"] * 1.4, base["doses"] + 1.2), arrowprops=dict(arrowstyle="->"))
    ax.set_xscale("log")
    ax.set(title="Tighter tumour caps cost more doses (52 weeks)",
           xlabel="Maximum allowed tumour size S_TOL (log scale)", ylabel="Minimum doses needed")
    sec = ax.secondary_yaxis("right", functions=(lambda d: d * 10, lambda c: c / 10))
    sec.set_ylabel("Cost (10 per dose)")
    save(fig, "fig5_pareto.png")
