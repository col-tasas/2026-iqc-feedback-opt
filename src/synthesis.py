"""Output-feedback synthesis for the robust L2-gain with fixed IQC multipliers (unstable weights), following
J. Veenman, M. Lahr, C. W. Scherer, "Robust controller synthesis with unstable weights", CDC 2016."""

import os

import cvxpy as cvx
import numpy as np
import scipy.linalg

from src import iqc, lti
from src.analysis import bisect, neg, performance, solve


def he(L):
    return L + L.T


def weight(Psi, M, n_q, eps):
    """Pi = Psi^* M Psi + eps diag(I_{n_q}, 0)."""
    A, B, C, D = lti.ssdata(Psi)
    n, n_p = A.shape[0], D.shape[1] - n_q
    M = (M + M.T) / 2
    return lti.ss(np.block([[A, np.zeros((n, n))], [C.T @ M @ C, -A.T]]), np.vstack([B, C.T @ M @ D]),
                  np.hstack([D.T @ M @ C, -B.T]), D.T @ M @ D + eps * np.diag(np.r_[np.ones(n_q), np.zeros(n_p)]))


def controller_step(P, n_y, n_u, Pi=None, n_q=0, n_p=0, gamma=None, eps=1e-9, subopt=1.05):
    """Controller u = K y for P: col(p, w, u) -> col(q, z, y) with the fixed weight Pi on col(q, p), Pi_11 > 0.

    gamma = None minimizes gamma and returns K for subopt * gamma, otherwise K for the given gamma. Pi = None is nominal
    H-infinity synthesis. Returns (K, gamma), or None if it fails.
    """
    A, B, C, D = lti.ssdata(P)
    n = A.shape[0]
    n_w, n_z = B.shape[1] - n_p - n_u, C.shape[0] - n_q - n_y
    ip, iw, iu = np.split(np.arange(B.shape[1]), [n_p, n_p + n_w])
    iq, iz, iy = np.split(np.arange(C.shape[0]), [n_q, n_q + n_z])
    O, I = np.zeros, np.eye

    # plant from col(e, p, f, w), u to h = col(q - e/2, p/2, z), y
    Bu, Cy, Dyu = B[:, iu], C[iy], D[np.ix_(iy, iu)]
    Bv = np.hstack([O((n, n_q)), B[:, ip], O((n, n_z)), B[:, iw]])
    Ch = np.vstack([C[iq], O((n_p, n)), C[iz]])
    Dh = np.block([[-I(n_q) / 2, D[np.ix_(iq, ip)], O((n_q, n_z)), D[np.ix_(iq, iw)]],
                   [O((n_p, n_q)), I(n_p) / 2, O((n_p, n_z + n_w))],
                   [O((n_z, n_q)), D[np.ix_(iz, ip)], O((n_z, n_z)), D[np.ix_(iz, iw)]]])
    E = np.vstack([D[np.ix_(iq, iu)], O((n_p, n_u)), D[np.ix_(iz, iu)]])
    F = np.hstack([O((n_y, n_q)), D[np.ix_(iy, ip)], O((n_y, n_z)), D[np.ix_(iy, iw)]])

    # weight W = col(Pi col(e, p), f)
    AW, BP, CP, DP = lti.ssdata(Pi) if Pi is not None else (O((0, 0)),) * 4
    nW, nh = AW.shape[0], n_q + n_p + n_z
    nv, ns, nK = nh + n_w, nW + n, nW + n
    BW = np.hstack([BP, O((nW, n_z + n_w))])
    CW = np.vstack([CP, O((n_z, nW))])
    DW = scipy.linalg.block_diag(DP, np.eye(n_z, n_z + n_w))
    Mg = lambda gamma2: np.diag(np.r_[O(n_q + n_p), -np.ones(n_z), O(n_w)]) - gamma2 * np.diag(np.r_[O(nh), np.ones(n_w)])

    # primal and dual LMI on the kernels of [0 Cy F] and [E'CW Bu' E'DW], and the coupling condition
    Es, Ev = np.eye(ns, ns + nv), np.eye(ns + nv)[ns:]
    Tx = np.hstack([scipy.linalg.block_diag(AW, A), np.vstack([BW, Bv])])
    Ty = np.hstack([np.block([[AW, O((nW, n))], [-Ch.T @ CW, -A.T]]), np.vstack([BW, -Ch.T @ DW])])
    Wx = np.hstack([CW, O((nh, n)), DW])
    Hx = np.hstack([O((nh, nW)), Ch, Dh])
    Nx = scipy.linalg.null_space(np.hstack([O((n_y, nW)), Cy, F]))
    Ny = scipy.linalg.null_space(np.hstack([E.T @ CW, Bu.T, E.T @ DW]))
    Sy = np.eye(ns, ns + n)
    Sx = scipy.linalg.block_diag(I(nW), np.hstack([O((n, n)), -I(n)]))
    J = O((ns + n, ns + n))
    J[nW:ns, ns:] = I(n)
    X, Y = (cvx.Variable((ns, ns), symmetric=True) for _ in range(2))

    def lmis(gamma2, delta=eps):
        Lx = he(Es.T @ X @ Tx) + he(Wx.T @ Hx) + Ev.T @ Mg(gamma2) @ Ev
        Ly = he(Es.T @ Y @ Ty) - he(Es.T @ np.vstack([CW.T @ Dh, Bv]) @ Ev) - Ev.T @ (Mg(gamma2) + he(DW.T @ Dh)) @ Ev
        Lc = Sy.T @ Y @ Sy + Sx.T @ X @ Sx + he(J)
        return [neg(L, delta) for L in (Nx.T @ Lx @ Nx, -Ny.T @ Ly @ Ny, -Lc) if L.shape[0]]

    if gamma is None:
        g2 = cvx.Variable(nonneg=True)
        if solve(lmis(g2), cvx.Minimize(g2), eps / 2) != "optimal":
            return None
        gamma = subopt * np.sqrt(g2.value)
        # well-conditioned solution: smallest bound c on X and Y, then the largest margin for the bound 2 c
        c, delta = cvx.Variable(), cvx.Variable()
        bounds = lambda c: [s * V << c * I(ns) for V in (X, Y) for s in (1, -1)]
        if not (solve(lmis(gamma ** 2) + bounds(c), cvx.Minimize(c), eps / 2)
                and solve(lmis(gamma ** 2, delta) + bounds(2 * c.value), cvx.Maximize(delta), eps / 2)):
            return None
    elif not solve(lmis(gamma ** 2), cvx.Minimize(0), eps / 2):
        return None

    # closed-loop storage on col(x_W, x, x_K)
    X11, X12, X22 = X.value[:nW, :nW], X.value[:nW, nW:], X.value[nW:, nW:]
    Y11, Y12, Yi = Y.value[:nW, :nW], Y.value[:nW, nW:], np.linalg.inv(Y.value[nW:, nW:])
    X13 = np.hstack([X12 + Y12 @ Yi, X11 + Y11 - Y12 @ Yi @ Y12.T])
    X23 = np.hstack([X22 - Yi, X12.T + Yi @ Y12.T])
    X33 = np.vstack([X23, X13])
    Xcl = np.block([[X11, X12, X13], [X12.T, X22, X23], [X13.T, X23.T, he(X33) / 2]])
    nc = ns + nK

    # closed-loop LMI, affine in the controller matrices
    Kt = cvx.Variable((nK + n_u, nK + n_y))
    M0 = np.block([[scipy.linalg.block_diag(AW, A, O((nK, nK))), np.vstack([BW, Bv, O((nK, nv))])],
                   [np.hstack([O((nh, nW)), Ch, O((nh, nK))]), Dh]])
    Lk = np.vstack([O((nW, nK + n_u)), np.hstack([O((n, nK)), Bu]), np.eye(nK, nK + n_u), np.hstack([O((nh, nK)), E])])
    Rk = np.vstack([np.hstack([O((nK, ns)), I(nK), O((nK, nv))]), np.hstack([O((n_y, nW)), Cy, O((n_y, nK)), F])])
    Mcl = M0 + Lk @ Kt @ Rk
    L = (he(np.eye(nc, nc + nv).T @ Xcl @ Mcl[:nc]) + he(np.hstack([CW, O((nh, n + nK)), DW]).T @ Mcl[nc:])
         + scipy.linalg.block_diag(O((nc, nc)), Mg(gamma ** 2)))
    if not solve([neg(L, eps)], cvx.Minimize(cvx.norm(Kt, "fro")), eps / 2):
        return None

    # undo the removal of D_yu
    AK, BK, CK, DK = Kt.value[:nK, :nK], Kt.value[:nK, nK:], Kt.value[nK:, :nK], Kt.value[nK:, nK:]
    R = np.linalg.inv(I(n_u) + DK @ Dyu)
    return lti.ss(AK - BK @ Dyu @ R @ CK, BK - BK @ Dyu @ R @ DK, R @ CK, R @ DK), gamma


def controller(P, n_y, n_u, Pi=None, n_q=0, n_p=0, eps=1e-9, subopt=1.05, start=1.0):
    """controller_step with minimal gamma. If the solver fails to minimize it, gamma is bisected instead."""
    step = lambda gamma=None: controller_step(P, n_y, n_u, Pi, n_q, n_p, gamma, eps, subopt)
    res = step()
    if res:
        return res
    hi = start
    while not (res := step(hi)):
        hi *= 4
        if hi > 1e6:
            return None
    level = bisect(step, hi / 4, hi, tol=1e-3)
    return step(subopt * level) or step(level)


def robust(P, iqcs, n_y, n_u, K, iterations=10, tol=1e-2, eps=1e-9, eps_pi=1e-3, subopt=1.05):
    """Alternate the analysis of K (multipliers free) and the controller step (multipliers fixed), from a certified K.

    P: col(p, w, u) -> col(q, z, y). Returns the best K and its certified gamma; stops once gamma improves by less than tol.
    """
    f = iqc.combine(iqcs)
    best, K_best = np.inf, None
    for _ in range(iterations):
        gamma, M = performance(lti.lft(P, K), iqcs)
        converged = gamma > (1 - tol) * best
        if gamma < best:
            best, K_best = gamma, K
        if converged or np.isinf(gamma):
            break
        res = controller(P, n_y, n_u, weight(f.Psi, M, f.n_q, eps_pi), f.n_q, f.n_p, eps, subopt, start=gamma / 4)
        if res is None:
            break
        K = res[0]
    return K_best, best


def cached(file, synthesize):
    """Load the controller from file, or synthesize and save it. Delete the file to synthesize again."""
    if not os.path.exists(file):
        np.savez(file, **dict(zip("ABCD", lti.ssdata(synthesize()))))
    data = np.load(file)
    return lti.ss(*(data[k] for k in "ABCD"))
