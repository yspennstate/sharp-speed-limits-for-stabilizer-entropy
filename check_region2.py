"""Independent check of the two-qubit region rate above 2/sqrt3: finite differences of the actual evolution."""
import math
import random

from check_region import BOUND, add, entries, rand, rate, strings


def mul(M, N):
    d = len(M)
    return [[sum(M[i][k] * N[k][j] for k in range(d)) for j in range(d)] for i in range(d)]


def dag(M):
    return [[M[j][i].conjugate() for j in range(len(M))] for i in range(len(M))]


def m2(rho, P):
    tr = sum(rho[i][i].real for i in range(len(rho)))
    vals = [sum(val * rho[c][r] for r, c, val in ent).real / tr for _, ent in P]
    return -math.log(sum(v ** 4 for v in vals) / sum(v ** 2 for v in vals))


def evolved(plus, minus, R, t):
    d = len(plus)
    Rm = [[0j] * d for _ in range(d)]
    for r, c, val in entries(R[0], R[1], d):
        Rm[r][c] = val
    U = [[math.cos(t) * (i == j) - 1j * math.sin(t) * Rm[i][j] for j in range(d)] for i in range(d)]
    return add(mul(mul(U, plus), dag(U)), mul(mul(dag(U), minus), U), 1)


def climb(n, starts, steps, seed):
    random.seed(seed)
    d = 2 ** n
    P = [(s, entries(s[0], s[1], d)) for s in strings(n)]
    top = None
    for k in range(starts):
        R = random.choice(strings(n)[1:])
        A, B = rand(d), rand(d)
        val, step = rate(A, B, R, P, d), 0.5
        for _ in range(steps):
            A2, B2 = add(A, rand(d), step), add(B, rand(d), step)
            v2 = rate(A2, B2, R, P, d)
            if v2 > val:
                A, B, val = A2, B2, v2
                step = min(1.0, step * 1.5)
            else:
                step = max(1e-4, step * 0.98)
        if top is None or val > top[0]:
            top = (val, A, B, R)
    return top, P


(val, A, B, R), P = climb(2, 4, 3000, 2)
plus, minus = mul(A, dag(A)), mul(B, dag(B))
eps = 1e-6
fd = abs(m2(evolved(plus, minus, R, eps), P) - m2(evolved(plus, minus, R, -eps), P)) / (2 * eps)
closed = rate(A, [[0j] * 4 for _ in range(4)], R, P, 4)
tr = sum((plus[i][i] + minus[i][i]).real for i in range(4))
print("formula %.8f finite difference %.8f bound %.8f" % (val, fd, BOUND))
print("same rho_plus alone (a closed mixed state, must obey the bound): %.8f" % closed)
print("term", R, "weights of the two parts %.3f %.3f" % (sum(plus[i][i].real for i in range(4)) / tr,
                                                          sum(minus[i][i].real for i in range(4)) / tr))
