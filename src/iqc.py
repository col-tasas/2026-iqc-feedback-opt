"""Hard IQCs int_0^T e^{2 alpha t} psi' M psi dt >= 0, psi = Psi[col(q, p)], for p = Delta(q)."""

from collections import namedtuple

import cvxpy as cvx
import numpy as np
import scipy.linalg

from src import lti

# filter Psi, multiplier M (affine in cvxpy variables), constraints on M, dimensions of q and p
IQC = namedtuple("IQC", "Psi M constraints n_q n_p")


def slope_restricted(n, L, pole=1.0, nu=0, noncausal=False, alpha=0.0):
    """Zames-Falb IQC for p = grad f(q), f convex and L-smooth on R^n. L = inf: p in df(q), f convex.

    2 int p' (lam - H)[L q - p] >= 0 with H(s) = sum_k h_k b(s)^k + d_k b(-s)^k, b(s) = pole/(s + pole), h_k, d_k >= 0
    and ||H||_1 <= lam. nu = 0 is the static sector condition, d = 0 unless noncausal. alpha > 0 needs pole > 2 alpha.
    """
    noncausal = noncausal and nu > 0
    I, O = np.eye(n), np.zeros((n, n))
    E = np.hstack([I, O]) if np.isinf(L) else np.hstack([L * I, -I])   # v = L q - p, or v = q for L = inf
    Ep = np.hstack([O, I])

    # psi = col(basis[v], p) or col(basis[v], basis[p])
    A, B, C, D = lti.ssdata(lti.kron_eye(lti.basis(pole, nu), n))
    if noncausal:
        Psi = lti.ss(scipy.linalg.block_diag(A, A), np.vstack([B @ E, B @ Ep]),
                     scipy.linalg.block_diag(C, C), np.vstack([D @ E, D @ Ep]))
    else:
        Psi = lti.ss(A, B @ E, np.vstack([C, np.zeros((n, n * nu))]), np.vstack([D @ E, Ep]))

    lam = cvx.Variable(nonneg=True)
    h = cvx.Variable(nu, nonneg=True) if nu else []
    d = cvx.Variable(nu, nonneg=True) if noncausal else []
    K = cvx.bmat([[lam * I] + [-d[k] * I for k in range(nu) if noncausal]] +
                 [[-h[k] * I] + [O] * (nu if noncausal else 0) for k in range(nu)])
    M = cvx.bmat([[np.zeros((K.shape[0],) * 2), K], [K.T, np.zeros((K.shape[1],) * 2)]])
    l1 = (pole / (pole - 2 * alpha)) ** np.arange(1, nu + 1)           # int_0^inf e^{2 alpha t} b^k(t) dt
    constraints = [l1 @ h + (l1 @ d if noncausal else 0) <= lam] if nu else []
    return IQC(Psi, M, constraints, n, n)


def lti_dynamic(n_q, n_p, pole=1.0, nu=0):
    """p = delta[q] with a stable LTI delta, ||delta||_inf <= 1: M = diag(Z, -Z), Z >= 0, on the basis filters of q, p."""
    psi = lti.basis(pole, nu)
    Z = cvx.Variable((nu + 1, nu + 1), symmetric=True)
    O = np.zeros(((nu + 1) * n_q, (nu + 1) * n_p))
    M = cvx.bmat([[cvx.kron(Z, np.eye(n_q)), O], [O.T, -cvx.kron(Z, np.eye(n_p))]])
    return IQC(lti.append(lti.kron_eye(psi, n_q), lti.kron_eye(psi, n_p)), M, [Z >> 0], n_q, n_p)


def combine(iqcs):
    """IQC for Delta = diag(Delta_1, ..., Delta_N)."""
    n_q, n_p = sum(f.n_q for f in iqcs), sum(f.n_p for f in iqcs)

    # T: col(q, p) -> col(q_1, p_1, ..., q_N, p_N)
    order, iq, ip = [], 0, n_q
    for f in iqcs:
        order += [*range(iq, iq + f.n_q), *range(ip, ip + f.n_p)]
        iq, ip = iq + f.n_q, ip + f.n_p
    T = np.eye(n_q + n_p)[order]

    A, B, C, D = lti.ssdata(lti.append(*[f.Psi for f in iqcs]))
    M = cvx.bmat([[f.M if i == j else np.zeros((f.M.shape[0], g.M.shape[0])) for j, g in enumerate(iqcs)]
                  for i, f in enumerate(iqcs)])
    return IQC(lti.ss(A, B @ T, C, D @ T), M, [c for f in iqcs for c in f.constraints], n_q, n_p)
