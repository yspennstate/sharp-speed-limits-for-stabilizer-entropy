"""Test the two facts behind the region bound (pure Python).

G_k = sum_P (tr rho P)^{2k-1} P is positive, and |d N_k/dt| <= 4k N_k with N_k = sum_P (tr rho P)^{2k}, when
rho' = -i [R, delta] with -rho <= delta <= rho.
"""
import random

from check_region import entries, rand, strings


def mul(M, N):
    d = len(M)
    return [[sum(M[i][k] * N[k][j] for k in range(d)) for j in range(d)] for i in range(d)]


def dag(M):
    return [[M[j][i].conjugate() for j in range(len(M))] for i in range(len(M))]


random.seed(5)
low, worst = 1.0, {2: 0.0, 3: 0.0, 5: 0.0}
for trial in range(1500):
    n = 1 + trial % 3
    d = 2 ** n
    A, B = rand(d), rand(d)
    if trial % 2:  # low rank
        for M in (A, B):
            for row in M:
                for j in range(1, d):
                    row[j] *= 0.02
    plus, minus = mul(A, dag(A)), mul(B, dag(B))
    tr = sum((plus[i][i] + minus[i][i]).real for i in range(d))
    rho = [[(plus[i][j] + minus[i][j]) / tr for j in range(d)] for i in range(d)]
    delta = [[(plus[i][j] - minus[i][j]) / tr for j in range(d)] for i in range(d)]
    P = [(s, entries(s[0], s[1], d)) for s in strings(n)]
    ev = [sum(val * rho[c][r] for r, c, val in ent).real for _, ent in P]
    R = random.choice(strings(n)[1:])
    Rm = [[0j] * d for _ in range(d)]
    for r, c, val in entries(R[0], R[1], d):
        Rm[r][c] = val
    a, b = mul(Rm, delta), mul(delta, Rm)
    dot = [[-1j * (a[i][j] - b[i][j]) for j in range(d)] for i in range(d)]
    dev = [sum(val * dot[c][r] for r, c, val in ent).real for _, ent in P]
    v = [complex(random.gauss(0, 1), random.gauss(0, 1)) for _ in range(d)]
    norm = sum(abs(x) ** 2 for x in v)
    for k in worst:
        total = sum(e ** (2 * k) for e in ev)
        worst[k] = max(worst[k], abs(sum(2 * k * e ** (2 * k - 1) * f for e, f in zip(ev, dev))) / (4 * k * total))
        form = sum(e ** (2 * k - 1) * sum(v[r].conjugate() * val * v[c] for r, c, val in ent).real
                   for e, (_, ent) in zip(ev, P))
        low = min(low, form / norm)
print("smallest <v|G_k|v>/<v|v> over 1500 cases, k = 2, 3, 5: %.3e" % low)
for k in worst:
    print("k", k, "largest |dN_k| / (4k N_k): %.6f" % worst[k])
