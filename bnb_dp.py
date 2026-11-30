"""
===========================================================================================
 bnb_dp.py  -  Chemotherapy dose scheduling: OUR OWN SOLVERS
 Backward Dynamic Programming (DP)  and  LP-based Branch-and-Bound (B&B)
===========================================================================================

THE PROBLEM
    A tumour starts at size S0 and grows by a multiplier A each week (period).  At the start
    of each week, we choose whether to give a dose (X[k] = 1) or skip it (X[k] = 0).  A dose
    shrinks the tumour by a fraction RF.  Every week, the tumour size after dosing must stay
    between S_MIN and S_TOL, and we want to use as few doses as possible (each dose costs P).
    Let S[k] be the size after dosing in week k, and G[k] be the size right before dosing:

        G[1] = S0,   G[k] = A * S[k-1]          (tumour grows between weeks)
        S[k] = G[k] * (1 - RF * X[k])           (a dose shrinks the tumour by fraction RF)
        S_MIN <= S[k] <= S_TOL                  (keep tumour inside safe limits every week)
        X[k] in {0, 1}                          (yes/no decision to give a dose)
        minimise  P * (X[1] + ... + X[K])

    Multiplying G[k] and X[k] together makes this a mixed-integer nonlinear program (MINLP),
    which is harder to solve than a straight-line (linear) problem[cite: 1, 14].

STEP 1 - THE LOG TRICK (makes the math straight-line / linear)
    Set y[k] = ln(S[k]) (natural log of tumour size).  Taking logs turns multiplication into
    addition and subtraction:

        y[1] = ln(S0) - lam * X[1]
        y[k] = y[k-1] + ln(A) - lam * X[k]      for k >= 2,      lam = -ln(1 - RF)

    Now the equations are linear in X and y, with no G*X product and no "big-M" helper
    constants.  The safe size limits become  ln(S_MIN) <= y[k] <= ln(S_TOL)[cite: 1].

    Unrolling that formula shows something really helpful:

        y[k] = ln(S0) + (k - 1) * ln(A) - lam * n[k],    n[k] = X[1] + ... + X[k]

    That means the tumour size after week k only depends on WHICH week k we are in and HOW
    MANY doses n[k] we have given so far—not on WHICH specific weeks had doses.  That is
    why dynamic programming works so cleanly here[cite: 1].

STEP 2 - OUR TWO SOLVERS
    * dp_backward     : solves backward from the last week to the first using Bellman's rule
                        and stage tables.
    * branch_and_bound: solves relaxed linear problems where doses can temporarily be fractions
                        between 0 and 1, splits ("branches") on fractional doses, and cuts off
                        ("prunes") dead-end or non-improving branches.

QUICK WORDS TO KNOW
    feasible        : obeys every rule and size limit.
    incumbent       : best valid schedule found so far (an upper cap on the lowest possible cost).
    lower bound     : lowest cost a relaxed problem says is possible (a floor the true answer
                      cannot beat).
    relaxation      : a loosened version of the problem where 0/1 choices can temporarily be
                      fractions in [0, 1].  Easier to solve, and gives a valid lower bound.
    gap             : difference between best valid schedule and lower bound.  Gap = 0 means
                      we have proven we found the true best answer.
    global optimum  : best possible answer across ALL valid schedules, not just nearby ones.
    local optimum   : best answer among close neighbours, which might still be worse than the
                      true best answer elsewhere[cite: 1].
===========================================================================================
"""
import heapq          # priority queue: always pops the smallest number first
import math
import time
import numpy as np
from scipy.optimize import linprog        # solves linear programming (LP) relaxations
from scipy.sparse import lil_matrix       # stores sparse grids where most entries are zero

# Default settings from the paper's example (a test drug):
#   S0    : starting tumour size
#   A     : growth multiplier per period (1.5 means +50% growth per week)
#   RF    : fraction of the tumour removed when a dose is given (0.6 means 60% removed)
#   S_TOL : upper limit on tumour size
#   S_MIN : lower limit on tumour size after dosing
#   P     : cost of one dose
DEFAULT = dict(S0=50.0, A=1.5, RF=0.6, S_TOL=500.0, S_MIN=10.0, P=10.0)


# =========================================================================================
# PART 1.  ORIGINAL MODEL CHECKS (ground truth without logs)
# =========================================================================================
def simulate(X, p=DEFAULT):
    """Run the original formula (no logs) for a 0/1 dose list X and return tumour sizes S[k]
    after each week's dosing.  Used as an independent check on all our solvers."""
    S = []
    for k, x in enumerate(X):
        # size before dosing: S0 in week 1, or last week's size grown by A
        G = p["S0"] if k == 0 else p["A"] * S[-1]
        # if x == 1, shrink by fraction RF; if x == 0, leave unchanged
        S.append(G * (1 - p["RF"] * x))
    return np.array(S)


def feasible(X, p=DEFAULT):
    """Return True if schedule X stays between S_MIN and S_TOL every week (allowing tiny
    floating-point rounding wiggle room)."""
    S = simulate(X, p)
    return bool(S.max() <= p["S_TOL"] * (1 + 1e-9) and S.min() >= p["S_MIN"] * (1 - 1e-9))


def heuristic(K, p=DEFAULT):
    """Simple rule from the paper: 'wait until forced'—only give a dose if skipping it would
    push the tumour above S_TOL.  Quick and usually valid, but not guaranteed to be the cheapest."""
    X, prev = [], None
    for k in range(K):
        G = p["S0"] if k == 0 else p["A"] * prev
        x = 1 if G > p["S_TOL"] else 0          # only dose if G would go over S_TOL
        prev = G * (1 - p["RF"] * x)
        X.append(x)
    return X


def closed_form_bound(K, p=DEFAULT):
    """Rough fractional dose count from y[K] = ln(S0) + (K-1)*ln(A) - lam*n <= ln(S_TOL).
    Rounding this up gives a guaranteed floor on doses needed, and matches the LP bound at
    the very top (root) of the branch-and-bound tree."""
    lam = -math.log(1 - p["RF"])
    return max(0.0, (math.log(p["S0"]) + (K - 1) * math.log(p["A"]) - math.log(p["S_TOL"])) / lam)


# =========================================================================================
# PART 2.  LP-BASED BRANCH-AND-BOUND
# =========================================================================================
#
# HOW IT WORKS
#   There are 2^K possible 0/1 dose schedules—way too many to check one by one when K is
#   large.  Branch-and-bound builds a decision tree and skips whole branches that cannot help:
#
#       start (root): no doses fixed yet
#         |-- X[j] = 0 ...   (try setting dose j to 0)
#         |-- X[j] = 1 ...   (try setting dose j to 1)
#       and so on, fixing one more dose decision at each step down the tree.
#
#   At each node in the tree, we temporarily let undecided doses take any decimal value in
#   [0, 1] and solve a fast linear program (LP relaxation).  Four things can happen (using the
#   names and shorthand from in-class):
#
#     (a) some dose X[j] comes out as a fraction (like 0.37) and the branch still looks good
#         enough to beat our best schedule -> pick the most fractional X[j] and SPLIT ("fathom" /
#         branch) into two subproblems: one with X[j] = 0 and one with X[j] = 1.
#     (b) all doses in the LP answer come out as 0 or 1 -> IFS (Integer Feasible Solution):
#         a real schedule!  Save it if it beats our current best, then step back ("backtrack").
#     (c) the LP has no valid solution at all -> NFS (No Feasible Solution): nothing below this
#         node can work, so stop here and backtrack.
#     (d) the LP's lowest possible cost is already worse than or equal to our best schedule so far
#         -> NFI (No Further Improvement): no point searching deeper here, so cut it off and
#         backtrack.
#
#   Because we are minimising doses, a relaxation gives a LOWER bound, and case (d) triggers
#   when that lower bound is >= our best schedule so far.  Setting use_ceil=False,
#   warm_start=False, and select="depth" matches the basic procedure; turning on
#   show_tree=True prints each step of the tree.
#
#   Two extra speed-up tricks we added:
#     * CEILING CUT: since you cannot give 20.06 doses, a lower bound of 20.06 means at least
#       21 doses are needed.  Rounding up lets us cut off hopeless branches earlier.
#     * WARM START : start with the quick heuristic schedule as our first best-so-far solution
#       so pruning can start right away.
#
#   Order for picking the next waiting node:
#     "best"  : best-first—always pick the waiting node with the smallest lower bound first.
#     "depth" : depth-first—keep going down the newest branch first (more efficient than checking 
#               level by level / breadth-first).
# -----------------------------------------------------------------------------------------
def _build_lp(K, p):
    """Build the linear equations and bounds used at every tree node.  Only the bounds on X
    change from node to node.  Variables are ordered as: [X[1..K], y[1..K]] (2K total).

        equations per week k:   y[k] - y[k-1] + lam * X[k] = ln(A)   (for k >= 2)
                                y[1]          + lam * X[1] = ln(S0)
        objective:  minimise  X[1] + ... + X[K]  (number of doses; multiply by P for cost)
        bounds:     ln(S_MIN) <= y[k] <= ln(S_TOL);   0 <= X[k] <= 1 (tightened at nodes)"""
    lam = -math.log(1 - p["RF"])
    A_eq = lil_matrix((K, 2 * K))      # grid holding the left-hand side of each equation
    b_eq = np.zeros(K)                 # right-hand side numbers for each equation
    for k in range(K):
        A_eq[k, K + k] = 1             # multiplier on y[k]
        A_eq[k, k] = lam               # multiplier on X[k]
        if k == 0:
            b_eq[k] = math.log(p["S0"])           # week 1 equation
        else:
            A_eq[k, K + k - 1] = -1               # multiplier on previous week's y[k-1]
            b_eq[k] = math.log(p["A"])            # later weeks' growth equation
    c = np.r_[np.ones(K), np.zeros(K)]            # cost per variable: 1 per dose X[k], 0 on y[k]
    y_bounds = [(math.log(p["S_MIN"]), math.log(p["S_TOL"]))] * K   # safe size limits in log units
    return c, A_eq.tocsr(), b_eq, y_bounds


def branch_and_bound(K, p=DEFAULT, use_ceil=True, warm_start=True, select="best",
                     node_limit=200000, time_limit=60.0, trace=False, show_tree=False):
    """Solve the dose-scheduling problem using LP-based branch-and-bound.

    Options:
      use_ceil   : round lower bounds up to the next whole dose before pruning.
      warm_start : start with the 'wait until forced' heuristic as the initial best schedule.
      select     : "best" (lowest bound first) or "depth" (deepest/newest branch first).
      node_limit / time_limit : safety caps; if hit, 'proved' is False because the search
                                stopped early.
      show_tree  : if True, print a readable line for each node visited (best for small K).
      trace      : if True, save step-by-step history (best schedule, bound, gap) for plotting.

    Returns a dictionary with the best schedule, run stats, and optional trace history."""
    t0 = time.perf_counter()
    c, A_eq, b_eq, y_bounds = _build_lp(K, p)

    # ---- best valid schedule found so far (infinity means none found yet) ----
    best, best_X = math.inf, None
    if warm_start:
        h = heuristic(K, p)
        if feasible(h, p):
            best, best_X = sum(h), h            # use heuristic as our starting best schedule

    # ---- counters for tracking how the search behaves ----
    nodes = 0                                    # total nodes visited (and LPs solved)
    n_infeasible = n_bound = n_integral = n_branched = 0     # counts of each outcome (a)-(d)
    max_depth = 0                                # deepest level reached in the tree
    max_open = 0                                 # most waiting nodes in memory at one time
    root_bound = None                            # LP lower bound at the top (root) node
    history = [] if trace else None              # optional step-by-step log

    # ---- waiting list of nodes still to check ----
    # Each item is (sort_key, tie_breaker, fixed_choices, parent_lp_bound):
    #   fixed_choices  : dict {week_index: 0_or_1} locked in along the path from the root
    #   parent_lp_bound: LP value from the parent node (still valid for its children)
    #   sort_key       : used by best-first search; ignored by depth-first search
    #   tie_breaker    : unique number so Python never tries to compare two dictionaries
    counter = 0
    open_nodes = [(0.0, counter, {}, 0.0)]       # start with root node (nothing fixed yet)
    proved = True                                # stays True if we finish before time/node limits

    def global_lower_bound():
        """Lowest possible cost across all waiting nodes (used for trace logging).
        Once no waiting nodes remain, our best schedule itself is the lower bound (gap = 0)."""
        if not open_nodes:
            return best
        m = min(e[3] for e in open_nodes)        # smallest parent bound among waiting nodes
        if use_ceil:
            m = math.ceil(m - 1e-7)              # whole doses only
        return min(m, best)                      # floor cannot go above current best schedule

    while open_nodes:
        # ---- stop early if we hit our node or time limit ----
        if nodes >= node_limit or time.perf_counter() - t0 > time_limit:
            proved = False
            break

        # ---- pick the next waiting node to examine ----
        entry = heapq.heappop(open_nodes) if select == "best" else open_nodes.pop()
        fixed = entry[2]
        nodes += 1
        max_depth = max(max_depth, len(fixed))

        # ---- set allowed ranges for X and y at this node ----
        # locked-in doses have lower bound == upper bound; free doses stay in [0, 1]
        bnds = [(fixed[k], fixed[k]) if k in fixed else (0, 1) for k in range(K)] + y_bounds

        # ---- solve the relaxed LP at this node ----
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bnds, method="highs")

        event = None
        if res.status != 0:
            # case (c), NFS: even fractional doses cannot satisfy the rules -> stop this branch
            n_infeasible += 1
            event = "infeasible"
        else:
            bound = res.fun                       # fractional lower bound for this branch
            if root_bound is None:
                root_bound = bound                # save first (root) LP value
            # Round up if ceiling cut is on, since real dose counts are whole numbers
            lb = math.ceil(bound - 1e-7) if use_ceil else bound
            if lb >= best - 1e-9:
                # case (d), NFI: this branch cannot beat our best schedule -> cut it off
                n_bound += 1
                event = "pruned_by_bound"
            else:
                x = res.x[:K]                     # dose values from LP (may have fractions)
                frac = np.abs(x - np.rint(x))     # how far each dose is from a whole number
                j = int(np.argmax(frac))          # pick the dose with the biggest fraction
                if frac[j] < 1e-6:
                    # case (b), IFS: all doses are basically 0 or 1 -> valid integer schedule
                    n_integral += 1
                    event = "integral"
                    X = [int(round(v)) for v in x]
                    # verify in the original model and save if it improves on current best
                    if feasible(X, p) and sum(X) < best:
                        best, best_X = sum(X), X
                else:
                    # case (a): split into two child nodes, one with X[j] = 0 and one with X[j] = 1
                    # (appending 0 then 1 means depth-first pops X[j] = 1 first)
                    n_branched += 1
                    event = "branched"
                    for val in (0, 1):
                        child = dict(fixed)
                        child[j] = val
                        counter += 1
                        entry_new = (bound if select == "best" else 0.0, counter, child, bound)
                        if select == "best":
                            heapq.heappush(open_nodes, entry_new)
                        else:
                            open_nodes.append(entry_new)
        max_open = max(max_open, len(open_nodes))

        # ---- optional tree printout ----
        if show_tree:
            label = {"infeasible": "NFS (no feasible solution): fathom",
                     "pruned_by_bound": "NFI (no further improvement): fathom",
                     "integral": "IFS (integer feasible solution): backtrack",
                     "branched": "branch on X%d (= %.3f)" % (j + 1, x[j]) if event == "branched" else ""}[event]
            decided = ", ".join("X%d=%d" % (k + 1, v) for k, v in fixed.items())
            val = "" if res.status != 0 else "  f=%.3f" % res.fun
            print("%snode %d {%s}%s  -> %s" % ("  " * len(fixed), nodes, decided, val, label))

        # ---- optional step-by-step trace ----
        if trace:
            lbg = global_lower_bound()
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


# =========================================================================================
# PART 3.  BACKWARD DYNAMIC PROGRAMMING
# =========================================================================================
#
# HOW IT WORKS
#   Dynamic programming breaks a multi-step problem into stages and saves answers to smaller
#   subproblems so we do not repeat work.  It applies when the best move from now on only
#   needs a compact summary of the current situation ("state"), not the whole past history.
#
#   Here, each week k = 1..K is a stage.  From our log formula:
#       y[k] = ln(S0) + (k - 1) * ln(A) - lam * n
#   once we know week k and how many doses n_prev were given BEFORE week k, the tumour size
#   is fixed.  So (k, n_prev) is a valid Markovian state.
#
#   How this maps to the stagecoach example:
#     stage n            <->  week k = 1..K             (4 stages in the stagecoach; K here)
#     state s            <->  n_prev = doses given before week k (fixes size along with k)
#     decision x_n       <->  x = 0 (skip dose) or 1 (give dose) in week k
#     step cost C        <->  x   (1 dose; multiply by P if talking in dollars)
#     f_n(s, x_n)        <->  f_k(n_prev, x) = x + f*_{k+1}(n_prev + x)   (Bellman's rule)
#     f*_n(s)            <->  f*_k(n_prev) = best of x=0 and x=1 (when allowed)
#     after final week   <->  f*_{K+1}(.) = 0              (no future cost left after week K)
#     invalid move       <->  cost = infinity             (tumour would leave [S_MIN, S_TOL])
#   The answer we want is f*_1(0): fewest doses starting from week 1 with 0 prior doses.
#
#   Why it is fast: there are at most K*(K+1)/2 states and each checks two choices (0 or 1),
#   so work grows like K^2 instead of 2^K.  We fill tables backward from week K to week 1,
#   then walk forward using the best choice best_x at each step to read out the schedule[cite: 1, 10].
# -----------------------------------------------------------------------------------------
def dp_backward(K, p=DEFAULT, verbose=False):
    """Backward dynamic programming solver matching Bellman rule and tables.
    Set verbose=True to print stage tables (s | x=0 | x=1 | f*(s) | x*), where "0 or 1"
    means both choices tie for the best future cost.
    Returns dict(doses, X, time, states)."""
    t0 = time.perf_counter()
    lam, lnA, lnS0 = -math.log(1 - p["RF"]), math.log(p["A"]), math.log(p["S0"])
    zL, zU = math.log(p["S_MIN"]) - 1e-12, math.log(p["S_TOL"]) + 1e-12

    def ok(k, n):
        """Return True if size after week k's dosing stays inside [S_MIN, S_TOL] with n total
        doses given up through week k."""
        return zL <= lnS0 + (k - 1) * lnA - lam * n <= zU

    INF = math.inf
    f = [[INF] * (K + 2) for _ in range(K + 2)]        # f[k][n_prev]: lowest doses from week k on
    best_x = [[None] * (K + 2) for _ in range(K + 2)]  # best_x[k][n_prev]: best choice (0 or 1)
    for n in range(K + 1):
        f[K + 1][n] = 0.0                              # zero cost remaining after the last week
    tables = {}
    states = 0
    for k in range(K, 0, -1):                          # work backward: last week K down to week 1
        rows = []
        for n in range(0, k):                          # at most k-1 doses can happen before week k
            if k > 1 and not ok(k - 1, n):
                continue                               # skip states already outside safe bounds
            states += 1
            opts = [x + f[k + 1][n + x] if ok(k, n + x) else INF for x in (0, 1)]   # step + future
            f[k][n] = min(opts)
            # prefer x=0 on ties so doses are delayed as late as possible
            best_x[k][n] = None if f[k][n] == INF else (0 if opts[0] <= opts[1] else 1)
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
    X, n = [], 0                                       # walk forward from week 1 to build schedule
    for k in range(1, K + 1):
        x = best_x[k][n]
        X.append(x)
        n += x
    return dict(doses=int(f[1][0]), X=X, time=time.perf_counter() - t0, states=states)


def dp_count_optimal(K, p=DEFAULT):
    """Count how many different schedules achieve the minimum possible dose count (there can
    be more than one optimal schedule).  Uses Python big integers so counts never overflow."""
    lam = -math.log(1 - p["RF"]); lnA = math.log(p["A"]); lnS0 = math.log(p["S0"])
    zL, zU = math.log(p["S_MIN"]) - 1e-12, math.log(p["S_TOL"]) + 1e-12
    n_idx = np.arange(K + 1)
    allowed = lambda k: (lnS0 + k * lnA - lam * n_idx >= zL) & (lnS0 + k * lnA - lam * n_idx <= zU)
    ways = np.zeros(K + 1, dtype=object)
    ok0 = allowed(0)
    ways[0] = 1 if ok0[0] else 0                   # 1 way with 0 doses in week 1
    ways[1] = 1 if ok0[1] else 0                   # 1 way with 1 dose in week 1
    for k in range(1, K):
        new = ways.copy()                          # ways reaching each count with no dose this week
        new[1:] = new[1:] + ways[:-1]              # add ways reaching each count with a dose this week
        ok = allowed(k)
        ways = np.array([w if o else 0 for w, o in zip(new, ok)], dtype=object)
    for n in range(K + 1):                         # first dose count with >0 ways is the minimum
        if ways[n] > 0:
            return n, int(ways[n])
    return None, 0