"""Largest |dM_alpha/dt| for H = one Pauli string with coefficient 1, over pure states of n qubits."""
import numpy as np
from scipy.optimize import minimize
from check_magic_lib import commute_table, strings, rng


def best_rate(n, alpha, starts):
    P = strings(n)
    T = commute_table(P)
    R = 3 * 4 ** (n - 1)  # Z on the first qubit
    d = 2 ** n
    RP = np.einsum("ij,ajk->aik", P[R], P, optimize=True)
    Q = 1j * RP * (T[R] < 0)[:, None, None]  # d<P>/dt = 2 <iRP> when R and P anticommute

    def f(x):
        psi = x[:d] + 1j * x[d:]
        norm = np.vdot(psi, psi).real
        Pp = P @ psi
        Qp = Q @ psi
        v = (Pp @ psi.conj()).real / norm
        w = 2 * (Qp @ psi.conj()).real / norm
        a = np.abs(v)
        num = np.sum(a ** (2 * alpha - 1) * np.sign(v) * w)
        den = np.sum(a ** (2 * alpha))
        rate = (2 * alpha / (1 - alpha)) * num / den
        dnum_v = (2 * alpha - 1) * a ** (2 * alpha - 2) * w
        dnum_w = a ** (2 * alpha - 1) * np.sign(v)
        dden_v = 2 * alpha * a ** (2 * alpha - 1) * np.sign(v)
        gv = (2 * alpha / (1 - alpha)) * (dnum_v / den - num * dden_v / den ** 2)
        gw = (2 * alpha / (1 - alpha)) * dnum_w / den
        g = (2 / norm) * (gv @ Pp - np.dot(gv, v) * psi + 2 * (gw @ Qp) - np.dot(gw, w) * psi)
        return -rate, -np.concatenate([g.real, g.imag])

    best = 0.0
    for _ in range(starts):
        x0 = rng.normal(size=2 * d)
        res = minimize(f, x0, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
        best = max(best, -res.fun)
    return best


if __name__ == "__main__":
    print("2/sqrt3 =", 2 / np.sqrt(3), " sqrt2 =", np.sqrt(2))
    for n, starts in ((1, 60), (2, 200), (3, 200), (4, 60)):
        print("alpha=2 n =", n, "best rate", best_rate(n, 2.0, starts), flush=True)
