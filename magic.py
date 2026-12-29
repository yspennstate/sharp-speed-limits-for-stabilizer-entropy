"""Exact stabilizer entropy and its time derivative for Pauli Hamiltonians on a few qubits (natural logarithms).

A Pauli string is a pair of bit masks (x, z): P = i^popcount(x & z) X^x Z^z.  A Hamiltonian is a list of
(h, x, z).  <X^x Z^z> for all z at fixed x is a Walsh-Hadamard transform, so the whole distribution of a state on
n qubits costs n 4^n operations.
"""
import math

import numpy as np

SQRT2 = math.sqrt(2)


def y_star():
    y = 1.0
    for _ in range(60):
        y -= (y * math.tanh(y) - 1) / (math.tanh(y) + y / math.cosh(y) ** 2)
    return y


LAMBDA = y_star() / math.cosh(y_star())
C2 = 2 / math.sqrt(3)


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    out = np.zeros_like(a)
    while np.any(a):
        out += a & 1
        a = a >> 1
    return out


def apply_string(x, z, psi):
    idx = np.arange(len(psi))
    out = np.empty_like(psi)
    out[idx ^ x] = psi * (1 - 2 * (popcount(idx & z) & 1)) * (1j) ** int(popcount(x & z))
    return out


def apply_h(terms, psi):
    out = np.zeros_like(psi)
    for h, x, z in terms:
        out += h * apply_string(x, z, psi)
    return out


def matrix(terms, n):
    d = 2 ** n
    H = np.zeros((d, d), complex)
    idx = np.arange(d)
    for h, x, z in terms:
        H[idx ^ x, idx] += h * (1 - 2 * (popcount(idx & z) & 1)) * (1j) ** int(popcount(x & z))
    return H


def hadamard(a):
    """Walsh-Hadamard transform along the last axis."""
    a = a.copy()
    d = a.shape[-1]
    step = 1
    while step < d:
        v = a.reshape(a.shape[:-1] + (-1, 2, step))
        p, m = v[..., 0, :] + v[..., 1, :], v[..., 0, :] - v[..., 1, :]
        v[..., 0, :], v[..., 1, :] = p, m
        step *= 2
    return a


def squares(psi, dpsi=None):
    """<P>^2 for all strings (rows: x, columns: z), and its time derivative when d psi/dt is given."""
    d = len(psi)
    idx = np.arange(d)
    flip = idx[None, :] ^ idx[:, None]
    w = hadamard(psi.conj()[flip] * psi[None, :])
    sq = np.abs(w) ** 2
    if dpsi is None:
        return sq
    dw = hadamard(dpsi.conj()[flip] * psi[None, :] + psi.conj()[flip] * dpsi[None, :])
    return sq, 2 * np.real(w.conj() * dw)


def magic(psi, alpha, terms=None):
    """M_alpha of a pure state and, with a Hamiltonian, dM_alpha/dt."""
    d = len(psi)
    n = d.bit_length() - 1
    if terms is None:
        sq = squares(psi)
    else:
        sq, dsq = squares(psi, -1j * apply_h(terms, psi))
    p = sq / d
    if alpha == 1:
        mask = p > 1e-30
        value = -np.sum(p[mask] * np.log(p[mask])) - n * math.log(2)
        if terms is None:
            return float(value)
        return float(value), float(-np.sum(dsq[mask] / d * np.log(p[mask])))
    total = np.sum(p ** alpha)
    value = math.log(total) / (1 - alpha) - n * math.log(2)
    if terms is None:
        return float(value)
    return float(value), float(alpha * np.sum(p ** (alpha - 1) * dsq / d) / total / (1 - alpha))


def one_norm(terms):
    return float(sum(abs(h) for h, _, _ in terms))


def variance_sum(terms, psi):
    return float(sum(abs(h) * (1 - np.vdot(psi, apply_string(x, z, psi)).real ** 2) for h, x, z in terms))


def evolution(terms, psi, times):
    """States exp(-iHt) psi at the given times."""
    n = len(psi).bit_length() - 1
    w, V = np.linalg.eigh(matrix(terms, n))
    c = V.conj().T @ psi
    for t in times:
        yield V @ (np.exp(-1j * w * t) * c)


def bit(n, q):
    return 1 << (n - 1 - q)


def product_state(angles):
    psi = np.ones(1, complex)
    for theta, phi in angles:
        psi = np.kron(psi, [math.cos(theta / 2), np.exp(1j * phi) * math.sin(theta / 2)])
    return psi


def ising(n, J=1.0, gx=0.9, gz=0.5):
    out = [(J, 0, bit(n, q) | bit(n, q + 1)) for q in range(n - 1)]
    out += [(gx, bit(n, q), 0) for q in range(n)]
    out += [(gz, 0, bit(n, q)) for q in range(n)]
    return out


def xxz(n, delta=0.5):
    out = []
    for q in range(n - 1):
        m = bit(n, q) | bit(n, q + 1)
        out += [(1.0, m, 0), (1.0, m, m), (delta, 0, m)]
    return out


def all_to_all(n, g=1.0):
    out = [(2.0 / n, 0, bit(n, a) | bit(n, b)) for a in range(n) for b in range(a + 1, n)]
    out += [(g, bit(n, q), 0) for q in range(n)]
    return out


def random_local(n, k, rng):
    out = []
    for _ in range(k):
        a, b = rng.choice(n, 2, replace=False)
        x = z = 0
        for q in (a, b):
            kind = rng.integers(1, 4)
            x |= bit(n, q) * int(kind in (1, 2))
            z |= bit(n, q) * int(kind in (2, 3))
        out.append((float(rng.normal()), x, z))
    return out


def random_state(n, rng):
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return v / np.linalg.norm(v)


def entanglement(psi):
    n = len(psi).bit_length() - 1
    s = np.linalg.svd(psi.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2
    s = s[s > 1e-14]
    return float(-np.sum(s * np.log(s)))
