"""Helpers shared by the checks (cut from check_magic.py)."""
import math
import numpy as np

rng = np.random.default_rng(1)
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def strings(n):
    out = [np.eye(1, dtype=complex)]
    for _ in range(n):
        out = [np.kron(a, b) for a in out for b in (I2, X, Y, Z)]
    return np.array(out)


def commute_table(P):
    d = P.shape[1]
    prod = np.einsum("aij,bjk->abik", P, P, optimize=True)
    diff = np.abs(prod - np.swapaxes(prod, 0, 1)).sum(axis=(2, 3))
    return np.where(diff < 1e-9, 1, -1)


def y_tanh():
    y = 1.0
    for _ in range(60):
        y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
    return y


LAM = y_tanh() / math.cosh(y_tanh())


def Lambda(z):
    z = abs(z)
    if z < 1e-12:
        return LAM
    ys = np.linspace(1e-6, 30, 300001)
    return float(np.max(np.sinh(z * ys) / (z * np.cosh(ys))))


def expect(P, psi):
    return np.real(np.einsum("i,aij,j->a", psi.conj(), P, psi, optimize=True))


def entropy(p, alpha):
    p = p[p > 1e-300]
    if alpha == 1:
        return float(-np.sum(p * np.log(p)))
    return float(math.log(np.sum(p ** alpha)) / (1 - alpha))


def evolve(H, psi, dt):
    w, V = np.linalg.eigh(H)
    return V @ (np.exp(-1j * w * dt) * (V.conj().T @ psi))


def random_state(d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


def rates(P, table, idx, h, psi, alpha, dt=1e-6):
    d = len(psi)
    H = np.tensordot(h, P[idx], 1)
    a = entropy(expect(P, evolve(H, psi, -dt)) ** 2 / d, alpha)
    b = entropy(expect(P, evolve(H, psi, dt)) ** 2 / d, alpha)
    return (b - a) / (2 * dt)


