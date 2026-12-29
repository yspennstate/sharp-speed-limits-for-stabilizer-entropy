"""Every integer order (pure Python): the sign lemma and the rate bound, on random states and Hamiltonians.

Lemma: sum_P chi_R(P) <P>^{2a} >= 0 for every integer a >= 1 (convolution theorem, since <P>^2 is up to 2^n its own
symplectic Fourier transform).  Bound: |dM_a/dt| <= c_a sum|h|, with c_a the largest one qubit rate.
"""
import math
import random

random.seed(7)


def apply(x, z, v):
    ph = (1, 1j, -1, -1j)[bin(x & z).count("1") % 4]
    out = [0j] * len(v)
    for b, a in enumerate(v):
        out[b ^ x] = ph * (-a if bin(z & b).count("1") % 2 else a)
    return out


def inner(u, v):
    return sum(a.conjugate() * b for a, b in zip(u, v))


def normed(v):
    r = math.sqrt(sum(abs(a) ** 2 for a in v))
    return [a / r for a in v]


def state(n, kind):
    d = 2 ** n
    if kind == 0:  # Haar-like
        return normed([complex(random.gauss(0, 1), random.gauss(0, 1)) for _ in range(d)])
    if kind == 1:  # product of equator qubits near the best angle
        v = [1 + 0j]
        for _ in range(n):
            t = 1.12 + random.uniform(-0.2, 0.2)
            v = [a * b for b in (2 ** -0.5, 2 ** -0.5 * complex(math.cos(2 * t), math.sin(2 * t))) for a in v]
        return v
    # sparse, many zero expectations
    v = [0j] * d
    for b in random.sample(range(d), random.randint(1, min(d, 4))):
        v[b] = complex(random.gauss(0, 1), random.gauss(0, 1))
    return normed(v)


def c_alpha(a):
    g = lambda x: math.cos(x) ** (2 * a) + math.sin(x) ** (2 * a)
    dg = lambda x: 2 * a * (math.sin(x) ** (2 * a - 2) - math.cos(x) ** (2 * a - 2)) * math.sin(x) * math.cos(x)
    f = lambda x: 2 * dg(x) / ((a - 1) * (1 + g(x)))
    return max(f(math.pi / 4 + math.pi / 4 * k / 20000) for k in range(20001))


C = {a: c_alpha(a) for a in (2, 3, 5, 7)}
low = {a: 1.0 for a in C}
ratio = {a: 0.0 for a in C}
for trial in range(1500):
    n = 1 + trial % 3
    v = state(n, trial % 3 if trial % 5 else 0)
    strings = [(x, z) for x in range(2 ** n) for z in range(2 ** n)]
    images = {s: apply(s[0], s[1], v) for s in strings}
    ev = {s: inner(v, images[s]).real for s in strings}
    terms = [(s, random.uniform(-1, 1)) for s in random.sample(strings[1:], min(len(strings) - 1, 1 + trial % 4))]
    hv = [0j] * len(v)
    for s, h in terms:
        hv = [p + h * q for p, q in zip(hv, images[s])]
    dv = [-1j * q for q in hv]
    dev = {s: 2 * inner(dv, images[s]).real for s in strings}
    R = random.choice(strings[1:])
    chi = {s: -1 if (bin(R[0] & s[1]).count("1") + bin(R[1] & s[0]).count("1")) % 2 else 1 for s in strings}
    for a in C:
        low[a] = min(low[a], sum(chi[s] * ev[s] ** (2 * a) for s in strings))
        total = sum(ev[s] ** (2 * a) for s in strings)
        rate = sum(2 * a * ev[s] ** (2 * a - 1) * dev[s] for s in strings) / total / (1 - a)
        ratio[a] = max(ratio[a], abs(rate) / (C[a] * sum(abs(h) for _, h in terms)))
for a in C:
    print("alpha", a, "c", round(C[a], 6), "smallest signed sum %.3e" % low[a], "largest rate/bound %.6f" % ratio[a])
