"""Our two exact solvers for the chemo dose-scheduling problem (SYDE 411 project).

Taking logs of the tumour model (y = ln S) turns the nonlinear G*X product into a linear
equation: y_k = y_(k-1) + ln(A) - lam*X_k with lam = -ln(1-RF). It also shows the size in
week k depends only on k and how many doses have been given so far, which is what makes the
DP work. Both solvers use that: dp_backward is Bellman's recursion over (week, doses so far),
and branch_and_bound solves LP relaxations of the log model and branches on fractional doses.
simulate() uses the original non-log model, so it is our independent check on everything.
"""
import heapq
import math
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

# parameters of the paper's test case (50 start, +50%/week, dose removes 60%, size kept in [10, 500])
DEFAULT = dict(S0=50.0, A=1.5, RF=0.6, S_TOL=500.0, S_MIN=10.0, P=10.0)


def simulate(X, p=DEFAULT):
    """Tumour size after dosing in each week, from the original (non-log) model."""
    S = []
    for k, x in enumerate(X):
        G = p["S0"] if k == 0 else p["A"] * S[-1]
        S.append(G * (1 - p["RF"] * x))
    return np.array(S)


def feasible(X, p=DEFAULT):
    """True if the schedule keeps every post-dose size in [S_MIN, S_TOL] (tiny float tolerance)."""
    S = simulate(X, p)
    return bool(S.max() <= p["S_TOL"] * (1 + 1e-9) and S.min() >= p["S_MIN"] * (1 - 1e-9))


def heuristic(K, p=DEFAULT):
    """'Wait until forced': dose only when skipping would exceed S_TOL."""
    X, prev = [], None
    for k in range(K):
        G = p["S0"] if k == 0 else p["A"] * prev
        x = 1 if G > p["S_TOL"] else 0
        prev = G * (1 - p["RF"] * x)
        X.append(x)
    return X


def closed_form_bound(K, p=DEFAULT):
    """Fractional dose count needed to end week K under S_TOL. Rounded up it is a lower bound on
    doses, and it matches the root LP bound in branch_and_bound."""
    lam = -math.log(1 - p["RF"])
    return max(0.0, (math.log(p["S0"]) + (K - 1) * math.log(p["A"]) - math.log(p["S_TOL"])) / lam)


def _build_lp(K, p):
    """Build the LP shared by every node. Variables are [X_1..X_K, y_1..y_K]; only the bounds on X
    change from node to node."""
    lam = -math.log(1 - p["RF"])
    A_eq = lil_matrix((K, 2 * K))
    b_eq = np.zeros(K)
    for k in range(K):
        A_eq[k, K + k] = 1
        A_eq[k, k] = lam
        if k == 0:
            b_eq[k] = math.log(p["S0"])
        else:
            A_eq[k, K + k - 1] = -1
            b_eq[k] = math.log(p["A"])
    c = np.r_[np.ones(K), np.zeros(K)]
    y_bounds = [(math.log(p["S_MIN"]), math.log(p["S_TOL"]))] * K
    return c, A_eq.tocsr(), b_eq, y_bounds


def branch_and_bound(K, p=DEFAULT, use_ceil=True, warm_start=True, select="best",
                     node_limit=200000, time_limit=60.0, trace=False, show_tree=False):
    """LP-based branch-and-bound. Each node relaxes the undecided X to [0, 1] and solves the LP.

    Outcomes use the course names: branch, IFS (integer feasible), NFS (no feasible solution),
    NFI (no further improvement). The three project setups are
      A: select="best",  use_ceil=False, warm_start=False
      B: select="depth", use_ceil=True,  warm_start=False
      C: select="best",  use_ceil=True,  warm_start=True
    use_ceil rounds LP bounds up (doses are whole numbers); warm_start begins with the
    wait-until-forced schedule as the incumbent. If node_limit or time_limit is hit, the
    result has proved=False. trace=True records the bound and incumbent at every node.
    """
    t0 = time.perf_counter()
    c, A_eq, b_eq, y_bounds = _build_lp(K, p)

    best, best_X = math.inf, None
    if warm_start:
        h = heuristic(K, p)
        if feasible(h, p):
            best, best_X = sum(h), h

    nodes = n_infeasible = n_bound = n_integral = n_branched = 0
    max_depth = max_open = 0
    root_bound = None
    history = [] if trace else None
    proved = True

    # entries are (sort key, tie-breaker so dicts are never compared, fixed X values, parent LP bound)
    counter = 0
    open_nodes = [(0.0, counter, {}, 0.0)]

    def global_lb():
        # only used for the convergence trace
        if not open_nodes:
            return best
        m = min(e[3] for e in open_nodes)
        if use_ceil:
            m = math.ceil(m - 1e-7)
        return min(m, best)

    while open_nodes:
        if nodes >= node_limit or time.perf_counter() - t0 > time_limit:
            proved = False
            break

        entry = heapq.heappop(open_nodes) if select == "best" else open_nodes.pop()
        fixed = entry[2]
        nodes += 1
        max_depth = max(max_depth, len(fixed))

        bnds = [(fixed[k], fixed[k]) if k in fixed else (0, 1) for k in range(K)] + y_bounds
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")

        event = None
        if res.status != 0:
            n_infeasible += 1
            event = "infeasible"
        else:
            bound = res.fun
            if root_bound is None:
                root_bound = bound
            lb = math.ceil(bound - 1e-7) if use_ceil else bound
            if lb >= best - 1e-9:   # NFI
                n_bound += 1
                event = "pruned_by_bound"
            else:
                x = res.x[:K]
                frac = np.abs(x - np.rint(x))
                j = int(np.argmax(frac))
                if frac[j] < 1e-6:   # nothing fractional left: IFS
                    n_integral += 1
                    event = "integral"
                    X = [int(round(v)) for v in x]
                    if feasible(X, p) and sum(X) < best:
                        best, best_X = sum(X), X
                else:
                    n_branched += 1   # split on the most fractional dose
                    event = "branched"
                    for val in (0, 1):
                        child = dict(fixed)
                        child[j] = val
                        counter += 1
                        new = (bound if select == "best" else 0.0, counter, child, bound)
                        if select == "best":
                            heapq.heappush(open_nodes, new)
                        else:
                            open_nodes.append(new)
        max_open = max(max_open, len(open_nodes))

        if show_tree:
            label = {"infeasible": "NFS (no feasible solution): fathom",
                     "pruned_by_bound": "NFI (no further improvement): fathom",
                     "integral": "IFS (integer feasible solution): backtrack",
                     "branched": "branch on X%d (= %.3f)" % (j + 1, x[j]) if event == "branched" else ""}[event]
            decided = ", ".join("X%d=%d" % (k + 1, v) for k, v in fixed.items())
            val = "" if res.status != 0 else "  f=%.3f" % res.fun
            print("%snode %d {%s}%s  -> %s" % ("  " * len(fixed), nodes, decided, val, label))

        if trace:
            lbg = global_lb()
            history.append(dict(node=nodes, time=time.perf_counter() - t0, depth=len(fixed),
                                event=event,
                                lp_bound=None if res.status != 0 else float(res.fun),
                                incumbent=None if best == math.inf else int(best),
                                lower_bound=None if lbg == math.inf else float(lbg),
                                open_nodes=len(open_nodes)))

    return dict(doses=None if best_X is None else int(best), X=best_X, nodes=nodes,
                lp_solves=nodes, time=time.perf_counter() - t0, proved=proved,
                root_bound=root_bound, n_infeasible=n_infeasible, n_pruned_bound=n_bound,
                n_integral=n_integral, n_branched=n_branched, max_depth=max_depth,
                max_open=max_open, history=history)


def dp_backward(K, p=DEFAULT, verbose=False):
    """Backward DP: stage = week k, state = doses given before week k (n_prev).

    f_k(s, x) = x + f*_{k+1}(s + x) and f*_k(s) = min over x in {0, 1} of f_k(s, x),
    with s = n_prev, f*_{K+1} = 0, and moves that leave [S_MIN, S_TOL] costing infinity. Only states inside the feasible corridor are
    visited, so there are roughly 4 per week, not K^2/2. verbose=True prints each stage table.
    Returns dict(doses, X, time, states); doses is None if no schedule exists.
    """
    t0 = time.perf_counter()
    lam, lnA, lnS0 = -math.log(1 - p["RF"]), math.log(p["A"]), math.log(p["S0"])
    zL, zU = math.log(p["S_MIN"]) - 1e-12, math.log(p["S_TOL"]) + 1e-12   # float slack at the limits

    def ok(k, n):
        return zL <= lnS0 + (k - 1) * lnA - lam * n <= zU

    INF = math.inf
    f = [[INF] * (K + 2) for _ in range(K + 2)]
    best_x = [[None] * (K + 2) for _ in range(K + 2)]
    for n in range(K + 1):
        f[K + 1][n] = 0.0
    tables = {}
    states = 0
    for k in range(K, 0, -1):
        rows = []
        for n in range(k):
            if k > 1 and not ok(k - 1, n):
                continue
            states += 1
            opts = [x + f[k + 1][n + x] if ok(k, n + x) else INF for x in (0, 1)]
            f[k][n] = min(opts)
            best_x[k][n] = None if f[k][n] == INF else (0 if opts[0] <= opts[1] else 1)   # skip on ties: doses as late as possible
            tie = opts[0] == opts[1] != INF
            rows.append((n, opts[0], opts[1], f[k][n], "0 or 1" if tie else best_x[k][n]))
        tables[k] = rows
    if verbose:
        fmt = lambda v: " inf" if v == INF else "%4d" % v
        for k in range(K, 0, -1):
            print("stage k=%d   f_k(s, x) = x + f*_{k+1}(s + x)" % k)
            print("  s (doses so far) | x=0 | x=1 | f*_k(s) | x*_k")
            for n, a0, a1, fs, xs in tables[k]:
                print("  %16d | %s | %s | %7s | %s" % (n, fmt(a0), fmt(a1), "inf" if fs == INF else int(fs), xs))
    if f[1][0] == INF:
        return dict(doses=None, X=None, time=time.perf_counter() - t0, states=states)
    X, n = [], 0
    for k in range(1, K + 1):
        x = best_x[k][n]
        X.append(x)
        n += x
    return dict(doses=int(f[1][0]), X=X, time=time.perf_counter() - t0, states=states)


def dp_count_optimal(K, p=DEFAULT):
    """Return (minimum doses, how many different schedules reach it). Counts get huge, so object ints."""
    lam, lnA, lnS0 = -math.log(1 - p["RF"]), math.log(p["A"]), math.log(p["S0"])
    zL, zU = math.log(p["S_MIN"]) - 1e-12, math.log(p["S_TOL"]) + 1e-12
    n_idx = np.arange(K + 1)
    allowed = lambda k: (lnS0 + k * lnA - lam * n_idx >= zL) & (lnS0 + k * lnA - lam * n_idx <= zU)
    ways = np.zeros(K + 1, dtype=object)
    ok0 = allowed(0)
    ways[0] = 1 if ok0[0] else 0
    ways[1] = 1 if ok0[1] else 0
    for k in range(1, K):
        new = ways.copy()
        new[1:] = new[1:] + ways[:-1]
        ways = np.array([w if o else 0 for w, o in zip(new, allowed(k))], dtype=object)
    for n in range(K + 1):
        if ways[n] > 0:
            return n, int(ways[n])
    return None, 0
