"""
===========================================================================================
 exponential.py - MILP comparison models solved with SciPy's HiGHS solver
===========================================================================================
Exponential tumour growth model with yes/no (0/1) weekly chemotherapy doses, based on
Bräutigam (2024), Computers & Industrial Engineering 191:110078, Section 3[cite: 2, 12, 15].

WHY THIS FILE IS HERE
  bnb_dp.py has OUR OWN solvers (backward dynamic programming and branch-and-bound)[cite: 1].
  This file sets up the same problem as a Mixed-Integer Linear Program (MILP) and sends it
  to a ready-made solver (HiGHS via scipy.optimize.milp) so we can compare speeds and
  formulations:
    A) the paper's "big-M" straight-line rewrite of G*X   (more variables, looser bound)
    B) our log-transformed model y = ln(S)                (fewer variables, tighter bound)[cite: 2]

THE PROBLEM IN SIMPLE WORDS
  Decision : X[k] = 1 if we give a dose at the start of week k, else 0   (for k = 1..K)
  Growth   : G[k] = S0 (week 1),  G[k] = A * S[k-1] (later weeks)  size BEFORE dosing
  After    : S[k] = G[k] * (1 - RF * X[k])                          size AFTER dosing
  Goal     : minimise total cost  P * sum_k X[k]
  Rules    : keep S_MIN <= S[k] <= S_TOL every week (tumour not too big, not over-shrunk)[cite: 2, 14]

WHY IT STARTS OUT TRICKY
  S[k] = G[k] * (1 - RF * X[k]) multiplies two unknowns (G and X) while X is a 0/1 integer
  choice—making it a mixed-integer nonlinear program (MINLP).  Linear models are easier for
  standard solvers to handle, so we compare the paper's big-M rewrite against our log trick[cite: 2].

QUICK WORDS TO KNOW
  MILP          : straight-line (linear) goal and rules, where some variables must be whole
                  numbers (integers).
  LP relaxation : same problem, but integer variables are temporarily allowed to be decimals.
                  Gives a lower bound on the best possible answer.  A "tight" bound is close
                  to the real answer and cuts down search; a "loose" bound is far away and
                  makes the solver search more.
  big-M         : a large constant used with a 0/1 switch to turn a rule on or off.  Bigger
                  M values usually make the decimal (LP) estimate looser[cite: 2].

Run:  python3 exponential.py
===========================================================================================
"""
import itertools
import math
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

# ---- example parameters from Section 3.1 of the paper (fictitious drug) ----
# S0    : starting tumour size             A     : weekly growth factor (1.5 = +50% per week)
# RF    : fraction removed by a dose       S_TOL : max allowed tumour size
# S_MIN : min allowed tumour size after   P     : cost of one dose[cite: 2, 15]
S0, A, RF, S_TOL, S_MIN, P = 50.0, 1.5, 0.6, 500.0, 10.0, 10.0


# =====================================================================  simulation / checks
def simulate(X):
    """Compute tumour size after dosing S[k] for a 0/1 schedule X using the original formula
    (no logs).  Used to verify every schedule we get."""
    S = []
    for k, x in enumerate(X):
        G = S0 if k == 0 else A * S[-1]      # grow from last week's size (or start at S0)
        S.append(G * (1 - RF * x))           # shrink by fraction RF if a dose (x=1) is given
    return np.array(S)


def feasible(X):
    """Return True if tumour size stays within [S_MIN, S_TOL] every week (with tiny rounding
    tolerance 1e-9)."""
    S = simulate(X)
    return S.max() <= S_TOL + 1e-9 and S.min() >= S_MIN - 1e-9


def heuristic(K):
    """Paper's simple rule: only give a dose when skipping it would push size above S_TOL.
    Fast and valid here, but does not guarantee the lowest possible dose count."""
    X, S_prev = [], None
    for k in range(K):
        G = S0 if k == 0 else A * S_prev
        x = 1 if G > S_TOL else 0            # dose only if G would exceed S_TOL
        S_prev = G * (1 - RF * x)
        X.append(x)
    return X


def brute_force(K):
    """Test all 2^K possible 0/1 schedules (only practical for small K) to get the exact
    minimum dose count for checking our models.  Checking 'sum(X) < best' first saves work
    because counting doses is cheaper than running the full simulation."""
    best = None
    for X in itertools.product([0, 1], repeat=K):
        if (best is None or sum(X) < best) and feasible(X):
            best = sum(X)
    return best


# =====================================================================  MILP A: paper's big-M
def milp_bigM(K, time_limit=20):
    """Paper's straight-line rewrite (eqs. 6-9 in Bräutigam, 2024)[cite: 2, 15].

    IDEA: Define R[k] = RF * X[k] * G[k] (amount of tumour shrunk by a dose), so
    S[k] = G[k] - R[k] becomes linear.  Because X[k] is 0 or 1, we use four linear
    inequalities with min/max bounds (glo, ghi) on G[k] to force:
        X = 0  ->  R = 0
        X = 1  ->  R = RF * G
    Downside: when X is relaxed to a decimal, these rules allow extra 'fake' combinations,
    making the LP bound looser and slowing down search[cite: 2].

    Variable order in one list:  [ X(K) | G(K) | R(K) | S(K) ]   (4K variables total)."""
    n = 4 * K
    iX, iG, iR, iS = 0, K, 2 * K, 3 * K          # start index of each variable group
    rows, lb, ub = [], [], []                     # one entry per rule: lb <= (row . vars) <= ub

    def add(coefs, lo, hi):
        """Save one linear rule using {variable_index: multiplier} and lower/upper limits."""
        rows.append(coefs); lb.append(lo); ub.append(hi)

    for k in range(K):
        glo = S0 if k == 0 else A * S_MIN          # smallest possible G[k]
        ghi = S0 if k == 0 else A * S_TOL          # largest possible G[k]
        if k == 0:
            add({iG + k: 1}, S0, S0)                                    # G1 = S0
        else:
            add({iG + k: 1, iS + k - 1: -A}, 0, 0)                      # G_k = A * S_{k-1}
        add({iS + k: 1, iG + k: -1, iR + k: 1}, 0, 0)                   # S = G - R
        add({iX + k: RF * glo, iR + k: -1}, -np.inf, 0)                 # (6) lower squeeze on R
        add({iR + k: 1, iX + k: -RF * ghi}, -np.inf, 0)                 # (7) upper squeeze on R
        add({iG + k: 1, iR + k: -1 / RF, iX + k: glo}, glo, np.inf)     # (8) lower bound when X=1
        add({iG + k: 1, iR + k: -1 / RF, iX + k: ghi}, -np.inf, ghi)    # (9) upper bound when X=1
    # Convert rule list to a sparse matrix (most cells are 0, so sparse saves memory/time)
    M = lil_matrix((len(rows), n))
    for r, coefs in enumerate(rows):
        for j, a in coefs.items():
            M[r, j] = a
    c = np.r_[np.full(K, P), np.zeros(3 * K)]            # cost: P per dose X[k], 0 on G, R, S
    integrality = np.r_[np.ones(K), np.zeros(3 * K)]     # 1 = must be integer (only X[k])
    bounds = Bounds(np.r_[np.zeros(3 * K), np.full(K, S_MIN)],               # lower bounds
                    np.r_[np.ones(K), np.full(2 * K, 2000.0), np.full(K, S_TOL)])  # upper bounds
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(M.tocsr(), lb, ub), integrality=integrality,
               bounds=bounds, options={"time_limit": time_limit})
    return res, time.perf_counter() - t0


# =====================================================================  MILP B: log transform
def milp_log(K, time_limit=60):
    """Our log-transformed MILP model.  Let y[k] = ln(S[k]).
    Multiplying by A adds ln(A); multiplying by (1 - RF) adds ln(1 - RF) = -lam.
    So:
          y[k] = y[k-1] + ln(A) - lam * X[k]     with  lam = -ln(1 - RF)
    is completely linear—no G*X product and no big-M constants.  Bounds become simple
    ln(S_MIN) <= y[k] <= ln(S_TOL) with [X(K) | y(K)] (2K variables), giving a tight LP
    bound equal to (ln(S0) + (K-1)*ln(A) - ln(S_TOL)) / lam doses[cite: 2]."""
    lam = -math.log(1 - RF)
    M = lil_matrix((K, 2 * K))
    lb = np.zeros(K)
    ub = np.zeros(K)
    for k in range(K):
        M[k, K + k] = 1
        M[k, k] = lam                                      # y_k + lam * X_k = ...
        if k == 0:
            lb[k] = ub[k] = math.log(S0)                   # y_1 + lam * X_1 = ln(S0)
        else:
            M[k, K + k - 1] = -1
            lb[k] = ub[k] = math.log(A)                    # y_k - y_{k-1} + lam * X_k = ln(A)
    c = np.r_[np.full(K, P), np.zeros(K)]
    integrality = np.r_[np.ones(K), np.zeros(K)]
    bounds = Bounds(np.r_[np.zeros(K), np.full(K, math.log(S_MIN))],
                    np.r_[np.ones(K), np.full(K, math.log(S_TOL))])
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(M.tocsr(), lb, ub), integrality=integrality,
               bounds=bounds, options={"time_limit": time_limit})
    return res, time.perf_counter() - t0


def doses(res, K):
    """Return total doses from a solver result (or None if no solution was found).  round()
    cleans up tiny decimal noise like 0.9999999."""
    return None if res.x is None else int(round(res.x[:K].sum()))


# =====================================================================  quick demo
if __name__ == "__main__":
    # ---- 1. small example we can check by hand, K = 8 ----
    K = 8
    res, _ = milp_log(K)
    X = np.rint(res.x[:K]).astype(int)
    print("K = 8 example: optimal schedule X =", X.tolist(), "-> doses =", X.sum(), ", cost =", P * X.sum())
    S_none = simulate([0] * K)
    print("  S(k) with no drug :", np.round(S_none, 1), "<- exceeds", S_TOL, "at k =",
          int(np.argmax(S_none > S_TOL)) + 1)
    print("  S(k) with schedule:", np.round(simulate(X), 1), "feasible:", feasible(X))

    # ---- 2. check answers and compare speed across K ----
    # 'closed' is the formula lower bound rounded up—it should match every solver's dose count.
    print("\n  K | brute  heuristic | log-MILP doses  time(s) | big-M MILP doses  time(s)  proved? | ln-formula")
    for K in [4, 8, 12, 16, 20, 24, 28, 32, 40, 52]:
        bf = brute_force(K) if K <= 16 else None         # brute force takes too long past K ~ 16-20
        h = sum(heuristic(K))
        rl, tl = milp_log(K)
        closed = max(0, math.ceil((math.log(S0) + (K - 1) * math.log(A) - math.log(S_TOL)) / -math.log(1 - RF) - 1e-12))
        if K <= 32:
            rb, tb = milp_bigM(K)
            big = "%4s %9.2f %9s" % (doses(rb, K), tb, rb.status == 0)   # status 0 = proven best
        else:
            big = "   (skipped)"                          # skipped because big-M is too slow here
        print("%3d | %5s %8d | %10d %10.3f | %s | %d" % (K, bf if bf is not None else "-", h,
                                                       doses(rl, K), tl, big, closed))
