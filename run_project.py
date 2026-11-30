"""
===========================================================================================
 run_project.py - main script that runs our project experiments
===========================================================================================
Runs four experiments and saves the output files into results :
  1. VALIDATION   : checks that our solvers match brute force for K = 2..18.
  2. SCALABILITY  : measures runtime, nodes, and states as horizon K grows from 4 to 300,
                    comparing our backward DP, three B&B setups, and two HiGHS MILP models.
  3. PARETO       : maps out the trade-off between dose count (cost) and max allowed tumour
                    size S_TOL for a 52-week horizon (epsilon-constraint method).
  4. SCHEDULES    : saves full week-by-week schedules and tumour sizes for K = 8 and K = 52.

Run with:  python3 run_project.py  (takes a few minutes since unpruned runs hit time limits)
Saved files: validation_bruteforce.csv, scalability.csv, pareto_doses_vs_tumour_cap.csv,
             schedules.json

B&B SETUPS TESTED (see bnb_dp.py for details):
  A  best-first, NO ceiling cut, cold start  : plain textbook style (slowest)
  B  depth-first, ceiling cut, cold start    : ceiling cut alone speeds things up a lot
  C  best-first, ceiling cut, warm start     : heuristic starting guess + cut -> proves best
                                               answer right at the root node[cite: 1, 3]
===========================================================================================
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
from bnb_dp import DEFAULT, branch_and_bound, dp_backward, feasible, heuristic, simulate
import exponential as paper      # comparison MILP models (Big-M and log) using HiGHS

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def med(fn, reps=15):
    """Run fn() `reps` times and return the median time.  Taking the median avoids one-off
    computer slowdowns when measuring fast runs."""
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---------------------------------------------------------------- 1. check answers vs brute force
def brute(K):
    """Try every single one of the 2^K possible 0/1 schedules to find the true minimum doses.
    Slow for big K, so we only use it to double-check small cases."""
    best = None
    for X in itertools.product([0, 1], repeat=K):
        if (best is None or sum(X) < best) and feasible(X):
            best = sum(X)
    return best


val = []
for K in range(2, 19):
    row = dict(K=K, brute=brute(K), dp=dp_backward(K)["doses"],
               bnb_warm=branch_and_bound(K)["doses"],
               bnb_cold=branch_and_bound(K, warm_start=False, select="depth")["doses"],
               heuristic=sum(heuristic(K)))
    val.append(row)
val = pd.DataFrame(val)
val.to_csv(os.path.join(OUT, "validation_bruteforce.csv"), index=False)
# Make sure all methods report the exact same dose count for every K in 2..18
assert (val.drop(columns="K").nunique(axis=1) == 1).all(), "solvers disagree"
print("validation: all solvers agree with brute force for K = 2..18")

# ---------------------------------------------------------------- 2. scalability & feature check
# Testing with features turned off/on ("ablation") shows how much each trick helps[cite: 3].
Ks = [4, 8, 12, 16, 20, 24, 28, 32, 40, 52, 75, 100, 150, 200, 300]
rows = []
for K in Ks:
    r = dict(K=K)
    d = dp_backward(K)
    r["doses"] = d["doses"]
    r["dp_states"] = d["states"]
    r["dp_time"] = med(lambda K=K: dp_backward(K))
    for name, kw in [("A_best_nocut_cold", dict(use_ceil=False, warm_start=False, select="best", time_limit=20)),
                     ("B_depth_ceil_cold", dict(use_ceil=True, warm_start=False, select="depth", time_limit=60)),
                     ("C_best_ceil_warm", dict(use_ceil=True, warm_start=True, select="best", time_limit=60))]:
        if name.startswith("A") and K > 52:          # setup A already hits its 20 s cap early
            continue
        res = branch_and_bound(K, **kw)
        r[name + "_time"] = res["time"]
        r["%s_nodes" % name] = res["nodes"]
        r[name + "_proved"] = res["proved"]
        r[name + "_doses"] = res["doses"]
    if K <= 28:                                       # Big-M MILP gets too slow past ~K=28
        res, t = paper.milp_bigM(K, time_limit=20)
        r["bigM_time"] = t
        r["bigM_proved"] = (res.status == 0)
        r["bigM_doses"] = paper.doses(res, K)
    res, t = paper.milp_log(K, time_limit=60)
    r["logMILP_time"] = t
    r["logMILP_doses"] = paper.doses(res, K)
    rows.append(r)
    print("K=%d done" % K, flush=True)
sc = pd.DataFrame(rows)
sc.to_csv(os.path.join(OUT, "scalability_level1.csv"), index=False)
# Check that every solver that finished matches the exact DP optimum
for col in [c for c in sc.columns if c.endswith("_doses") and c != "doses"]:
    ok = sc[col].isna() | (sc[col] == sc["doses"])
    print("agree with DP:", col, bool(ok.all()))
print(sc.round(4).to_string())

# ---------------------------------------------------------------- 3. trade-off between doses and tumour cap
# Lower tumour caps S_TOL protect the patient more, but can require more doses (higher cost).
# We test many S_TOL values at K = 52 to trace that trade-off curve (Pareto front)[cite: 3, 6].
K = 52
par = []
for s_tol in np.unique(np.round(np.geomspace(40, 4000, 90))):
    p = dict(DEFAULT, S_TOL=float(s_tol))              # copy defaults and swap in new S_TOL cap
    d = dp_backward(K, p)
    b = branch_and_bound(K, p)
    if d["X"] is not None:
        assert feasible(d["X"], p)                    # double-check schedule in original model
    par.append(dict(S_TOL=float(s_tol),
                    doses=d["doses"],
                    cost=None if d["doses"] is None else DEFAULT["P"] * d["doses"],
                    bnb_doses=b["doses"],
                    max_S=None if d["X"] is None else float(simulate(d["X"], p).max())))
par = pd.DataFrame(par)
par.to_csv(os.path.join(OUT, "pareto_doses_vs_tumour_cap.csv"), index=False)
print(par.to_string())

# ---------------------------------------------------------------- 4. sample schedules for K = 8 and K = 52
sched = {}
for K in (8, 52):
    d = dp_backward(K)
    X = d["X"]
    sched[K] = dict(doses=d["doses"],
                    cost=DEFAULT["P"] * d["doses"],
                    weeks_with_dose=[i + 1 for i, x in enumerate(X) if x],
                    S_after_dosing=[round(float(v), 2) for v in simulate(X)],
                    S_untreated=[round(float(v), 2) for v in simulate([0] * K)])
json.dump(sched, open(os.path.join(OUT, "schedules.json"), "w"), indent=1)
print("K=8:", sched[8]["weeks_with_dose"], " K=52:", sched[52]["weeks_with_dose"])
