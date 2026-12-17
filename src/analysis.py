"""Stability and performance of G in feedback with p = Delta(q), Delta described by hard IQCs, with a certificate X > 0."""

import cvxpy as cvx
import numpy as np

from src import iqc, lti


def solve(constraints, objective, tol):
    """Solve with MOSEK. Returns "optimal", "stalled" (feasible, possibly not optimal) or "" (no feasible point)."""
    # The returned point is always checked: MOSEK may violate strict LMIs slightly, and often stalls at feasible points.
    problem = cvx.Problem(objective, constraints)
    try:
        problem.solve(solver=cvx.MOSEK, accept_unknown=True)
    except cvx.SolverError:
        return ""
    if problem.status not in (cvx.OPTIMAL, cvx.OPTIMAL_INACCURATE) or any(v.value is None for v in problem.variables()):
        return ""
    if max(np.max(c.violation()) for c in constraints) > tol:
        return ""
    return "optimal" if problem.status == cvx.OPTIMAL else "stalled"


def bisect(test, lo, hi, tol=1e-4):
    """Smallest level in [lo, hi] (up to the factor 1 + tol) that passes the monotone test, for test(hi) true."""
    while hi / lo > 1 + tol:
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if test(mid) else (mid, hi)
    return hi


def augment(G, iqcs):
    """G: col(p, w) -> col(q, z) with the IQC filter: col(p, w) -> col(psi, z), and the combined IQC."""
    f = iqc.combine(iqcs)
    A, B, C, D = lti.ssdata(G)
    AP, BP, CP, DP = lti.ssdata(f.Psi)
    n, nP, n_q = A.shape[0], AP.shape[0], f.n_q
    Ip = np.eye(f.n_p, B.shape[1])
    Cz = np.hstack([C[n_q:], np.zeros((C.shape[0] - n_q, nP))])
    return (np.block([[A, np.zeros((n, nP))], [BP[:, :n_q] @ C[:n_q], AP]]),
            np.vstack([B, BP[:, :n_q] @ D[:n_q] + BP[:, n_q:] @ Ip]),
            np.hstack([DP[:, :n_q] @ C[:n_q], CP]), DP[:, :n_q] @ D[:n_q] + DP[:, n_q:] @ Ip, Cz, D[n_q:], f)


def storage(A, B, X, alpha=0.0):
    """[I 0; A B]' [2 alpha X, X; X, 0] [I 0; A B]."""
    I0, AB = np.eye(A.shape[0], A.shape[0] + B.shape[1]), np.hstack([A, B])
    return 2 * alpha * I0.T @ X @ I0 + I0.T @ X @ AB + AB.T @ X @ I0


def neg(L, eps):
    """L <= -eps I."""
    return (L + L.T) / 2 << -eps * np.eye(L.shape[0])


def stability(G, iqcs, eps=1e-6):
    """True if the loop of G: p -> q with Delta is certified stable."""
    A, B, C, D, _, _, f = augment(G, iqcs)
    X = cvx.Variable((A.shape[0],) * 2, symmetric=True)
    CD = np.hstack([C, D])
    constraints = [X >> eps * np.eye(A.shape[0]), neg(storage(A, B, X) + CD.T @ f.M @ CD, eps)]
    return bool(solve(f.constraints + constraints, cvx.Minimize(0), eps / 2))


def performance(G, iqcs, measure="l2", alpha=0.0, refine=True):
    """Smallest certified gamma for G: col(p, w) -> col(q, z), and the multiplier M. gamma = inf if not certified.

    "l2":  int e^{2 alpha t} |z|^2 dt <= gamma^2 int e^{2 alpha t} |w|^2 dt
    "h2":  sum_j int e^{2 alpha t} |z_j|^2 dt <= gamma^2, z_j the response to an impulse in w_j
    "iss": |x(t)| <= c e^{-alpha t} |x(0)| + gamma sup |w|
    refine: bisect over gamma if the solver stalls at a feasible but not minimal gamma.
    """
    A, B, C, D, Cz, Dz, f = augment(G, iqcs)
    n, n_p, n_w = A.shape[0], f.n_p, B.shape[1] - f.n_p
    X = cvx.Variable((n, n), symmetric=True)
    if measure == "h2":
        Bw, B, D, Dz = B[:, n_p:], B[:, :n_p], D[:, :n_p], Dz[:, :n_p]
    CD, CDz = np.hstack([C, D]), np.hstack([Cz, Dz])
    Ew = np.eye(n + n_p + n_w)[n + n_p:]
    L0 = storage(A, B, X, alpha) + CD.T @ f.M @ CD

    def feasible(gamma2, eps, objective):
        constraints = f.constraints + [X >> eps * np.eye(n)]
        if measure == "l2":
            constraints += [neg(L0 + CDz.T @ CDz - gamma2 * Ew.T @ Ew, eps)]
        elif measure == "h2":
            constraints += [neg(L0 + CDz.T @ CDz, eps), cvx.trace(Bw.T @ X @ Bw) <= gamma2]
        elif measure == "iss":
            constraints += [neg(L0 - 2 * alpha * gamma2 * Ew.T @ Ew, eps), X >> np.eye(n)]
        return solve(constraints, objective, eps / 2)

    # the small margin is the less conservative one, the large margin the numerically safer one
    margins = (1e-9, 1e-6)
    gamma2 = cvx.Variable(nonneg=True)
    status = next((s for eps in margins if (s := feasible(gamma2, eps, cvx.Minimize(gamma2)))), "")
    gamma = np.sqrt(gamma2.value) if status else np.inf
    M = f.M.value if status else None
    if status != "optimal" and refine:
        def test(g):
            nonlocal gamma, M
            ok = any(feasible(g ** 2, eps, cvx.Minimize(0)) for eps in margins)
            if ok:
                gamma, M = g, f.M.value
            return ok
        if test(1e6):
            bisect(test, 1e-3, 1e6)
    return gamma, M
