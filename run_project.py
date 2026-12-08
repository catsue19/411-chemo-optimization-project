"""Runs all the experiments for the report and writes the results into results/.

validation_bruteforce.csv       solvers vs exhaustive search, K = 2..18
scalability.csv                 runtime, nodes and states for K up to 300
pareto_doses_vs_tumour_cap.csv  doses needed as the tumour cap S_TOL changes (K = 52)
schedules.json                  week-by-week schedules for K = 8 and K = 52

Unproven BBM runs stop at their time cap, so a full run takes a few minutes. Timings depend
on the machine; doses and node counts do not.
"""
import itertools
import json
import os
import statistics
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bbm_dp import DEFAULT, branch_and_bound, dp_backward, feasible, heuristic, simulate

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def med(fn, reps=15):
    """Median time of fn over several runs; DP is fast enough that one run is mostly noise."""
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def brute(K):
    """Try all 2^K schedules. Only practical for small K, which is why it stops at 18."""
    best = None
    for X in itertools.product([0, 1], repeat=K):
        if (best is None or sum(X) < best) and feasible(X):
            best = sum(X)
    return best


# validation against brute force, K = 2..18
val = pd.DataFrame([dict(K=K, brute=brute(K), dp=dp_backward(K)["doses"],
                         bbm_warm=branch_and_bound(K)["doses"],
                         bbm_cold=branch_and_bound(K, warm_start=False, select="depth")["doses"],
                         heuristic=sum(heuristic(K)))
                    for K in range(2, 19)])
val.to_csv(os.path.join(OUT, "validation_bruteforce.csv"), index=False)
assert (val.drop(columns="K").nunique(axis=1) == 1).all(), "solvers disagree"

# scalability: DP vs the three BBM setups (A, B, C as defined in bbm_dp.branch_and_bound)
setups = [("A_best_nocut_cold", dict(use_ceil=False, warm_start=False, select="best", time_limit=20)),
          ("B_depth_ceil_cold", dict(use_ceil=True, warm_start=False, select="depth", time_limit=60)),
          ("C_best_ceil_warm", dict(use_ceil=True, warm_start=True, select="best", time_limit=60))]
rows = []
for K in [4, 8, 12, 16, 20, 24, 28, 32, 40, 52, 75, 100, 150, 200, 300]:
    d = dp_backward(K)
    r = dict(K=K, doses=d["doses"], dp_states=d["states"], dp_time=med(lambda K=K: dp_backward(K)))
    for name, kw in setups:
        if name.startswith("A") and K > 52:   # A already times out well before here
            continue
        res = branch_and_bound(K, **kw)
        r[name + "_time"] = res["time"]
        r[name + "_nodes"] = res["nodes"]
        r[name + "_proved"] = res["proved"]
        r[name + "_doses"] = res["doses"]
    rows.append(r)
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scalability.csv"), index=False)
for col in [c for c in sc.columns if c.endswith("_doses") and c != "doses"]:
    assert (sc[col].isna() | (sc[col] == sc["doses"])).all(), col

# doses vs tumour cap at K = 52 (epsilon-constraint: vary S_TOL, minimise doses)
K = 52
par = []
for s_tol in np.unique(np.round(np.geomspace(40, 4000, 90))):
    p = dict(DEFAULT, S_TOL=float(s_tol))
    d = dp_backward(K, p)
    b = branch_and_bound(K, p)
    if d["X"] is not None:
        assert feasible(d["X"], p)   # recheck in the original model
    par.append(dict(S_TOL=float(s_tol), doses=d["doses"],
                    cost=None if d["doses"] is None else DEFAULT["P"] * d["doses"],
                    bbm_doses=b["doses"],
                    max_S=None if d["X"] is None else float(simulate(d["X"], p).max())))
pd.DataFrame(par).to_csv(os.path.join(OUT, "pareto_doses_vs_tumour_cap.csv"), index=False)

# example schedules
sched = {}
for K in (8, 52):
    d = dp_backward(K)
    X = d["X"]
    sched[K] = dict(doses=d["doses"], cost=DEFAULT["P"] * d["doses"],
                    weeks_with_dose=[i + 1 for i, x in enumerate(X) if x],
                    S_after_dosing=[round(float(v), 2) for v in simulate(X)],
                    S_untreated=[round(float(v), 2) for v in simulate([0] * K)])
json.dump(sched, open(os.path.join(OUT, "schedules.json"), "w"), indent=1)
