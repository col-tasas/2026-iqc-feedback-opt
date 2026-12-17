"""State-space helpers."""

import control as ctrl
import numpy as np
import scipy.linalg


def ss(A, B, C, D):
    """Realization (A, B, C, D), also without states (static gain)."""
    D = np.atleast_2d(np.asarray(D, dtype=float))
    n = 0 if np.size(A) == 0 else np.atleast_2d(A).shape[0]
    return ctrl.ss(np.reshape(A, (n, n)), np.reshape(B, (n, D.shape[1])), np.reshape(C, (D.shape[0], n)), D)


def gain(D):
    """Static gain."""
    return ss([], [], [], D)


def ssdata(G):
    """Arrays (A, B, C, D) of G."""
    return tuple(np.asarray(M, dtype=float) for M in ctrl.ssdata(G))


def kron_eye(G, n):
    """G (x) I_n."""
    return ss(*(np.kron(M, np.eye(n)) for M in ssdata(G)))


def append(*Gs):
    """diag(G_1, ..., G_N)."""
    return ss(*(scipy.linalg.block_diag(*Ms) for Ms in zip(*map(ssdata, Gs))))


def basis(pole, nu):
    """col(1, pole/(s+pole), ..., (pole/(s+pole))^nu)."""
    return ss(pole * (np.eye(nu, k=-1) - np.eye(nu)), pole * np.eye(nu, 1),
              np.vstack([np.zeros((1, nu)), np.eye(nu)]), np.eye(nu + 1, 1))


def lft(P, K):
    """Lower LFT P * K: the last inputs and outputs of P are closed with u = K y."""
    A, B, C, D = ssdata(P)
    AK, BK, CK, DK = ssdata(K)
    n_u, n_y = DK.shape
    n, nK = A.shape[0], AK.shape[0]
    B1, B2 = B[:, :-n_u], B[:, -n_u:]
    C1, C2 = C[:-n_y], C[-n_y:]
    D11, D12, D21, D22 = D[:-n_y, :-n_u], D[:-n_y, -n_u:], D[-n_y:, :-n_u], D[-n_y:, -n_u:]

    # col(u, y) = Fx col(x, x_K) + Fw w
    T = np.linalg.inv(np.block([[np.eye(n_u), -DK], [-D22, np.eye(n_y)]]))
    Fx = T @ np.block([[np.zeros((n_u, n)), CK], [C2, np.zeros((n_y, nK))]])
    Fw = T @ np.vstack([np.zeros((n_u, B1.shape[1])), D21])
    Buy = scipy.linalg.block_diag(B2, BK)
    Duy = np.hstack([D12, np.zeros((D12.shape[0], n_y))])
    return ss(scipy.linalg.block_diag(A, AK) + Buy @ Fx,
              np.vstack([B1, np.zeros((nK, B1.shape[1]))]) + Buy @ Fw,
              np.hstack([C1, np.zeros((C1.shape[0], nK))]) + Duy @ Fx,
              D11 + Duy @ Fw)


def reduce_order(A, B, C, D, r):
    """Balanced singular perturbation approximation of order r, which keeps the DC gain."""
    P = scipy.linalg.solve_continuous_lyapunov(A, -B @ B.T)
    Q = scipy.linalg.solve_continuous_lyapunov(A.T, -C.T @ C)
    Lp, Lq = np.linalg.cholesky(P), np.linalg.cholesky(Q)
    U, s, Vt = np.linalg.svd(Lq.T @ Lp)
    T, Ti = Lp @ Vt.T / np.sqrt(s), (U / np.sqrt(s)).T @ Lq.T
    A, B, C = Ti @ A @ T, Ti @ B, C @ T
    S = np.linalg.solve(A[r:, r:], np.hstack([A[r:, :r], B[r:]]))
    return (A[:r, :r] - A[:r, r:] @ S[:, :r], B[:r] - A[:r, r:] @ S[:, r:],
            C[:, :r] - C[:, r:] @ S[:, :r], D - C[:, r:] @ S[:, r:])


def freqresp(A, B, C, D, omega):
    """G(j omega) for all frequencies in omega, shape (len(omega), n_y, n_u)."""
    return np.array([C @ np.linalg.solve(1j * x * np.eye(A.shape[0]) - A, B) + D for x in omega])
