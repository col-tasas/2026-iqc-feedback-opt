"""Plants x' = A x + B u + Bw w, y = C x used in several notebooks."""

import numpy as np


def academic_example():
    """Plant A, B, C, Bw and the quadratic costs u' Qu u / 2, y' Qy y / 2."""
    A = np.array([[-1., -4, -1, 3], [1, -4, -1, -3], [-1, 4, -1, -9], [0, 0, 0, -4]])
    B = np.array([[0.], [1], [0], [1]])
    C = np.array([[1., -1, 0, -4], [1, 0, 2, 0]])
    Bw = np.array([[1.], [0], [0], [0]])
    Qu = np.array([[0.20161127814235358]])
    Qy = np.array([[1.998050722100921, -1.999610370628592], [-1.999610370628592, 13.022316183309583]])
    return A, B, C, Bw, Qu, Qy


# Multicore processor. Thermal data: Fu et al., EMSOFT 2012, Table 5. Power model u = k f^theta fitted to the same data.
K_POW, THETA = 7.101073152872093, 1.2406714111260964
U_MIN, U_MAX = K_POW * 0.8 ** THETA, K_POW * 2.0 ** THETA     # power at 0.8 GHz and 2 GHz [W]
T_HI = 72.0                                                   # Phi_2 is continued quadratically above T_HI [deg C]


def multicore(N):
    """N dual-core units in a 2 x N grid on one heat sink: x = col(T_11, T_12, ..., T_N2, T_h), u = power per core of
    each unit, w = ambient temperature, y = core temperatures. [W], [deg C], [s]"""
    g_h, g_c, g_w = np.array([1 / 0.53, 1 / 0.57]), 1 / 5.5, 1 / 0.2
    kappa, kappa_h = np.array([50.38, 39.14]), 390.0
    n = 2 * N
    G = np.zeros((n + 1, n + 1))                              # conductances between the nodes
    for l in range(N):
        G[2 * l, 2 * l + 1] = g_c                             # within a unit
        if l < N - 1:
            G[2 * l, 2 * l + 2] = G[2 * l + 1, 2 * l + 3] = g_c   # between adjacent units
        G[2 * l:2 * l + 2, n] = g_h
    G = G + G.T
    cap = np.r_[np.tile(kappa, N), N * kappa_h]
    A = (G - np.diag(G.sum(1)) - np.diag(np.r_[np.zeros(n), N * g_w])) / cap[:, None]
    B = np.vstack([np.kron(np.eye(N), np.ones((2, 1))), np.zeros((1, N))]) / cap[:, None]
    Bw = np.r_[np.zeros(n), g_w / kappa_h][:, None]
    return A, B, np.eye(n, n + 1), Bw


def multicore_costs(N):
    """Gradients of Phi_1(u) = -2 c1 sum_l (u_l / k)^(1/theta) and Phi_2(y) = c2 sum_i a_i e^{beta (y_i - 60)}, the costs
    (Phi_1, Phi_2), and m_1, L_2. Everything is scaled such that L_1 = 1."""
    c1, c2 = 0.015, 1000 / (10 * 8760)
    a = np.random.default_rng(1).uniform(1, 2, 2 * N)         # ageing factors
    beta = 0.9 / 8.617e-5 / (60 + 273.15) ** 2                # Arrhenius law, activation energy 0.9 eV
    freq = lambda u: (u / K_POW) ** (1 / THETA)
    curvature = lambda u: 2 * c1 * (1 / THETA) * (1 - 1 / THETA) * freq(u) / u ** 2
    L1 = curvature(U_MIN)
    Phi_1 = lambda u: -2 * c1 * np.sum(freq(u)) / L1
    Phi_2 = lambda y: c2 * np.sum(a * np.exp(beta * (y - 60))) / L1
    grad_1 = lambda u: -2 * c1 * freq(u) / (THETA * u) / L1
    grad_2 = lambda y: c2 * beta * a * np.exp(beta * (y - 60)) / L1
    return grad_1, grad_2, (Phi_1, Phi_2), curvature(U_MAX) / L1, c2 * beta ** 2 * a.max() * np.exp(beta * (T_HI - 60)) / L1
